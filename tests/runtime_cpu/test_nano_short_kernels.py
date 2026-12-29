"""Offline gfx90a code generation and CPU execution of the candidate."""

import pytest


def test_compile_ordered_softmax():
    width = 128
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import _HIGH, _LOW, _POLY
    from vllm_cdna2.models.mistral5_nano.short_softmax import OPTS, _softmax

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


@pytest.mark.parametrize("width", [16, 128, 2048])
def test_softmax_rejects_host_input(width):
    import torch

    from vllm_cdna2.models.mistral5_nano.short_softmax import probabilities

    with pytest.raises(ValueError, match="Invalid Nano"):
        probabilities(torch.ones(1, 16, width), torch.ones(1, width, dtype=torch.bool))
