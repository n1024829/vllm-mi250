"""Offline gfx90a code generation and CPU execution of the candidate."""

import pytest


@pytest.mark.parametrize("width", [16, 128])
def test_compile_ordered_softmax(width):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from scripts.nano_short_prob import OPTS, _softmax
    from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import _HIGH, _LOW, _POLY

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


def test_phase_admission():
    from scripts.nano_short_prob import eligible

    cases = {
        ("cold", 6, 16, 16),
        ("cold", 7, 16, 16),
        ("graph", 1, 16, 128),
    }
    for phase in ("cold", "graph", "verify", None):
        for rows in range(10):
            for heads in (1, 16):
                for width in (16, 32, 128, 2048):
                    assert eligible(phase, (rows, heads, width)) == ((phase, rows, heads, width) in cases)


def test_cpu_fallback():
    import torch

    from scripts.nano_short_prob import probabilities

    for rows, width, phase in ((6, 16, "cold"), (7, 16, "cold"), (1, 128, "graph")):
        x = torch.zeros(rows, 16, width)
        mask = torch.ones(rows, width, dtype=torch.bool)
        y = probabilities(x, mask, phase=phase, reference=lambda score, live: (score, live))
        assert y[0] is x and y[1] is mask
