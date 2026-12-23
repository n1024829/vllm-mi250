"""Interpreter, gfx90a compilation and selector contracts for M2.28."""

import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest


def test_fp16_kernel_interpreter():
    path = Path(__file__).parents[1] / "helpers" / "nano_mxfp4_fp16.py"
    root = Path(__file__).resolve().parents[2]
    pythonpath = os.pathsep.join(filter(None, [str(root), os.environ.get("PYTHONPATH")]))
    subprocess.run(
        [sys.executable, str(path)],
        env={**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": pythonpath},
        timeout=150,
        check=True,
    )


@pytest.mark.parametrize("k,repeat", [(768, 10), (4096, 1)])
def test_compile_grouped_fp16(k, repeat):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.mxfp4_fp16 import OPTIONS, _grouped_fp16

    signature = dict(
        A="*bf16", W="*u8", S="*u8", Slots="*i32", Owners="*i32", End="*i32", Out="*bf16", R="i32"
    )
    constants = dict(E=2, K=k, N=64, REPEAT=repeat, BM=16, BN=32)
    pointers = sum(v.startswith("*") for v in signature.values())
    for count in sorted({0, pointers}):
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(count)}
        compiled = triton.compile(
            ASTSource(fn=_grouped_fp16, signature=signature, constexprs=constants, attrs=attrs),
            target=GPUTarget("hip", "gfx90a", 64),
            options=OPTIONS,
        )
        assert compiled.asm["hsaco"]
        fields = dict(re.findall(r"^\s+(?:-\s+)?\.(\w+):\s+(\d+)$", compiled.asm["amdgcn"], re.MULTILINE))
        assert fields["wavefront_size"] == "64"
        assert fields["private_segment_fixed_size"] == "0"
        assert fields["sgpr_spill_count"] == fields["vgpr_spill_count"] == "0"


def test_selector_dispatch_and_rollback(monkeypatch):
    import torch

    from tests.helpers import expert_arithmetic as shared
    from vllm_cdna2.models.mistral5_nano import arithmetic
    from vllm_cdna2.models.mistral5_nano import mxfp4_fp16_cpu as cpu

    for name in arithmetic.FLAGS.values():
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)

    calls = []

    def base(*args, **kwargs):
        calls.append("base")
        return "ordered"

    assert arithmetic.wrap_projector(base) is base
    monkeypatch.setenv(arithmetic.FLAGS["fp16"], "1")
    dispatch = Counter()
    wrapped = arithmetic.wrap_projector(base, dispatch=dispatch)
    assert wrapped is not base

    data = shared.fixture(tokens=1, experts=2, w1=(32, 32), w2=(32, 32), seed=23)
    ids = torch.tensor([[1, 0, 1, 0, 1, 0, 1, 0, 1, 0]], dtype=torch.int32)
    routing = shared.align(ids, 2)
    raw, scale = data["up"]
    x = data["x1"]
    out = torch.empty((10, 32), dtype=torch.bfloat16)
    wrapped(x, raw, scale, ids, out, "packed", repeat=10, routing=routing)
    expected = torch.empty_like(out)
    cpu.reference(x, raw, scale, expected, routing, 10)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
    assert dispatch == Counter({("fp16", 10): 1})

    dense = wrapped(
        torch.zeros(1, 32, dtype=torch.bfloat16),
        raw,
        scale,
        ids,
        torch.zeros(1, 32, dtype=torch.bfloat16),
        "bf16",
    )
    assert dense == "ordered" and calls == ["base"]

    monkeypatch.setenv(arithmetic.FLAGS["fp16"], "0")
    assert arithmetic.wrap_projector(base) is base
    monkeypatch.setenv(arithmetic.FLAGS["int8"], "1")
    with pytest.raises(ValueError, match="not implemented"):
        arithmetic.wrap_projector(base)
    monkeypatch.setenv(arithmetic.FLAGS["fp16"], "1")
    with pytest.raises(ValueError, match="exclusive"):
        arithmetic.selected()
