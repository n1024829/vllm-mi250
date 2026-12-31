"""Reject unsafe FP32 contraction and inspect the compiled CDNA2 paths offline."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest


def test_range_guard():
    helper = Path(__file__).parents[1] / "helpers" / "nano_bounded_fma.py"
    subprocess.run(
        [sys.executable, str(helper)], env={**os.environ, "TRITON_INTERPRET": "1"}, check=True, timeout=120
    )


def test_ordered_products():
    import torch

    from scripts.nano_bounded_fma import project

    x = torch.zeros((17, 3072), dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        project(x, x, guarded=True)
    # All significands at both ends of the interval. Use FP64 as an exact
    # product oracle, including signed zeros and opposite-sign cancellation.
    words = torch.cat((torch.arange(0x2380, 0x2400), torch.arange(0x5B00, 0x5B81)))
    x = words.short().view(torch.bfloat16).float()
    x = torch.cat((x, -x, torch.tensor([0.0, -0.0])))
    product = x[:, None] * x[None, :]
    exact = x.double()[:, None] * x.double()[None, :]
    assert torch.equal(product.double().view(torch.int64), exact.view(torch.int64))
    assert torch.equal((product - product).view(torch.int32), (exact - exact).float().view(torch.int32))

    # Outside the range, rounding half an FP32 subnormal step before the
    # addition changes the result. Overflow can also hide cancellation.
    x = torch.tensor([2.0**-75, 2.0**64], dtype=torch.bfloat16).float()
    acc = torch.tensor([2.0**-149, -(2.0**127)])
    separate = x * x + acc
    once = (x.double() * x.double() + acc.double()).float()
    assert separate[0] == 2.0**-149 and once[0] == 2.0**-148
    assert separate[1].isinf() and once[1] == 2.0**127


def test_compile_guard_and_contraction():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from scripts.nano_bounded_fma import _reject
    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv_qkv

    target = GPUTarget("hip", "gfx90a", 64)
    guard = ASTSource(fn=_reject, signature=dict(Words="*u16", Flag="*i32"), constexprs=dict(BLOCK=1024))
    compiled = triton.compile(guard, target=target, options=dict(num_warps=4))
    assert compiled.asm["hsaco"]
    for enabled in (False, True):
        source = ASTSource(
            fn=ordered_mv_qkv,
            signature=dict(X="*u16", W="*u16", Y="*fp32", M="i32", T="i32"),
            constexprs=dict(K=3072, R=16),
            attrs={(i,): [["tt.divisibility", 16], ["tt.pointer_range", 32]] for i in range(3)},
        )
        kernel = triton.compile(
            source,
            target=target,
            options=dict(num_warps=4, num_stages=2, enable_fp_fusion=enabled),
        )
        isa = kernel.asm["amdgcn"]
        assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", isa)
        assert re.search(r"\.amdhsa_float_denorm_mode_32\s+3\b", isa)
        ops = re.findall(r"^\s*(v_\w+)", isa, re.MULTILINE)
        assert not any("mfma" in op or "dot" in op for op in ops)
        assert ops.count("v_add_f32_e32") == 7
        assert ("v_pk_fma_f32" in ops) == enabled
        assert ("v_pk_mul_f32" in ops) != enabled
