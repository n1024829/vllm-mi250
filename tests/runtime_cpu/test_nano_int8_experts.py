"""Device-free checks for the offline W1 arithmetic probe."""

import re

import pytest


@pytest.mark.parametrize("aligned", [False, True])
def test_isa(aligned):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from scripts.nano_int8_experts import OPTIONS, pack, project

    for fn, signature, constants in [
        (pack, dict(X="*bf16", Q="*i8", Step="*fp32"), {}),
        (
            project,
            dict(Q="*i32", Step="*fp32", W="*u16", S="*u8", Ids="*i32", Y="*bf16"),
            dict(N=4096, B=4, EMULATE=False),
        ),
    ]:
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(signature))} if aligned else {}
        built = triton.compile(
            ASTSource(fn=fn, signature=signature, constexprs=constants, attrs=attrs),
            target=GPUTarget("hip", "gfx90a", 64),
            options=OPTIONS,
        )
        asm = built.asm["amdgcn"]
        stats = dict(re.findall(r"\.(\w+_count):\s+(\d+)", asm))
        print(fn.__name__, aligned, stats, asm.count("v_dot4_i32_i8"))
        assert built.asm["hsaco"]
        assert ".amdhsa_private_segment_fixed_size 0" in asm
        assert stats["vgpr_spill_count"] == stats["sgpr_spill_count"] == "0"
        assert ("v_dot4_i32_i8" in asm) == (fn is project)


def test_interpreter():
    import os
    import subprocess
    import sys

    subprocess.run(
        [sys.executable, "-m", "tests.helpers.nano_int8_experts"],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        timeout=120,
        check=True,
    )


def test_capture_guards():
    import torch

    from scripts.nano_int8_experts import bind
    from tests.helpers.nano_int8_experts import fixture

    x, ids, w, s = fixture(1, 4)
    out = x.new_empty(10, 4)
    with pytest.raises(ValueError, match="Aliased"):
        bind(x, ids, (w, s), x[:, :40].view(10, 4))
    with pytest.raises(ValueError, match="Unsafe"):
        bind(x, ids + 4, (w, s), out)
    with pytest.raises(ValueError, match="Unsafe"):
        bind(x * torch.nan, ids, (w, s), out)
    with pytest.raises(ValueError, match="Unsafe"):
        bind(x, ids, (w, s.fill_(255)), out)


def test_local_mx_difference():
    """Synthetic sensitivity only. Isolate input rounding with exact dyadic sums."""
    import torch

    from scripts.nano_format import decode, group
    from tests.helpers.nano_int8_experts import fixture, reference

    x, ids, w, s = fixture(2, 4)
    q, step, y = reference(x, ids, w, s)
    mx = torch.tensor([decode(*group(row, local=True)) for row in x.reshape(-1, 32).tolist()])
    candidate = q.float().view(-1, 32) * step.reshape(-1, 1)
    changed = (candidate != mx).sum().item()
    # Double precision diagnostic, keeping all weight codes and scales.
    raw = w[ids.flatten().long()].int()
    codes = torch.stack((raw & 15, raw >> 4), -1).flatten(-2)
    values = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)
    scale = torch.exp2(s[ids.flatten().long()].double() - 127).repeat_interleave(32, -1)
    weights = torch.where(codes < 8, scale, -scale) * values[codes & 7]
    control = (weights * mx.view(2, 768).repeat_interleave(10, 0)[:, None]).sum(-1).bfloat16()
    assert torch.isfinite(control).all()
    words = (y.view(torch.int16) != control.view(torch.int16)).sum().item()
    print(
        "Different inputs, W1 words and peak absolute error",
        changed,
        words,
        (y.float() - control).abs().max().item(),
    )
    assert changed and words
