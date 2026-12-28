"""Offline gfx90a code generation and CPU execution of the candidate."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("width", [16, 32, 64, 128, 256, 512, 1024, 2048])
def test_compile_ordered_softmax(width):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import _HIGH, _LOW, _POLY
    from vllm_cdna2.models.mistral5_nano.ordered_softmax import OPTS, _softmax

    src = ASTSource(
        fn=_softmax,
        signature=dict(Score="*fp32", Live="*i1", Out="*fp32"),
        constexprs=dict(N=width, HIGH=_HIGH, LOW=_LOW, POLY=_POLY),
        attrs={(i,): [["tt.divisibility", 16], ["tt.pointer_range", 32]] for i in range(3)},
    )
    compiled = triton.compile(
        src, target=GPUTarget("hip", "gfx90a", 64), options=dict(**OPTS, allow_flush_denorm=False)
    )
    assert compiled.asm["hsaco"]
    # A packed reduction here changed 30 FP32 probabilities at width 16.
    assert "call float @llvm.vector.reduce.fadd" not in compiled.asm["llir"]
    asm = compiled.asm["amdgcn"]
    assert ".amdhsa_private_segment_fixed_size 0" in asm
    assert ".amdhsa_float_denorm_mode_32 3" in asm


def test_ordered_softmax_interpreter():
    path = Path(__file__).parents[1] / "helpers" / "nano_ordered_softmax.py"
    subprocess.run(
        [sys.executable, str(path)], env={**os.environ, "TRITON_INTERPRET": "1"}, timeout=180, check=True
    )


def test_reject_incompatible_softmax_rows():
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_softmax import _fused_softmax

    x = torch.zeros(2, 16, 64)
    mask = torch.ones(2, 64, dtype=torch.bool)
    for score, live in (
        (x[:, :1], mask),
        (x[:, :, :63].contiguous(), mask[:, :63].contiguous()),
        (x[:, :, ::2], mask[:, ::2]),
        (x, mask.float()),
        (x, mask[:1]),
        (x.bfloat16(), mask),
    ):
        with pytest.raises(ValueError, match="Invalid ordered softmax"):
            _fused_softmax(score, live)
