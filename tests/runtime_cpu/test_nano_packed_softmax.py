"""No device required for the one-row packed softmax contracts."""

import os
import subprocess
import sys
from pathlib import Path

import pytest


def test_packed_softmax_interpreter():
    path = Path(__file__).parents[1] / "helpers" / "nano_packed_softmax.py"
    subprocess.run(
        [sys.executable, str(path)], env={**os.environ, "TRITON_INTERPRET": "1"}, timeout=120, check=True
    )


def test_ordered_compile():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.short_softmax import _HIGH, _LOW, _POLY, OPTS, _softmax

    src = ASTSource(
        fn=_softmax,
        signature=dict(Score="*fp32", Live="*i1", Out="*fp32"),
        constexprs=dict(N=2048, HIGH=_HIGH, LOW=_LOW, POLY=_POLY),
        attrs={(i,): [["tt.divisibility", 16], ["tt.pointer_range", 32]] for i in range(3)},
    )
    obj = triton.compile(
        src, target=GPUTarget("hip", "gfx90a", 64), options=dict(**OPTS, allow_flush_denorm=False)
    )
    assert obj.asm["hsaco"] and "call float @llvm.vector.reduce.fadd" not in obj.asm["llir"]
    assert ".amdhsa_private_segment_fixed_size 0" in obj.asm["amdgcn"]
    assert ".amdhsa_float_denorm_mode_32 3" in obj.asm["amdgcn"]


def test_scope_and_rollback(monkeypatch):
    from scripts import nano_packed_softmax as study
    from vllm_cdna2.models.mistral5_nano import prefill_attention as att

    original = att.vector_softmax
    monkeypatch.setattr(study, "probabilities", lambda a, b, record: record((a, b)))
    calls = []
    with study.selected(calls.append):
        att.vector_softmax("scores", "mask")
    assert att.vector_softmax is original and calls == [("scores", "mask")]
    with pytest.raises(RuntimeError, match="Missing"), study.selected(calls.append):
        pass
    with pytest.raises(RuntimeError, match="second"), study.selected(calls.append):
        att.vector_softmax(1, 2)
        att.vector_softmax(1, 2)
    with (
        pytest.raises(RuntimeError, match="binding"),
        study.selected(calls.append),
        study.selected(calls.append),
    ):
        pass
    with pytest.raises(ValueError, match="abort"), study.selected(calls.append):
        raise ValueError("abort")
    assert att.vector_softmax is original


def test_no_short_or_cpu_launch():
    import torch

    from scripts.nano_packed_softmax import probabilities

    for n, width in [(1, 128), (2, 2048), (1, 2048)]:
        with pytest.raises(ValueError, match="one contiguous"):
            probabilities(torch.empty(n, 16, width), torch.empty(n, width, dtype=torch.bool), None)


def test_prefill_launch(monkeypatch):
    from types import SimpleNamespace as NS

    import torch

    from vllm_cdna2.models.mistral5_nano import short_softmax as module

    score = torch.empty(64, 16, 2048)
    live = torch.empty(64, 2048, dtype=torch.bool)
    with pytest.raises(ValueError, match="probability"):
        module.prefill_probabilities(score, live)
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))

    class Grid:
        def __getitem__(self, grid):
            def launch(x, mask, out, width, high, low, poly, **options):
                assert grid == (len(x) * 16,)
                assert width == 2048 and mask.shape == (len(x), width)
                assert out.shape == x.shape and out.data_ptr() != x.data_ptr()
                assert options == dict(
                    num_warps=1, num_stages=1, enable_fp_fusion=False, allow_flush_denorm=False
                )
                return NS(n_spills=spills)

            return launch

    monkeypatch.setattr(module, "_softmax", Grid())
    spills = 0
    for n in (1, 17, 56, 64):
        module.prefill_probabilities(score[:n], live[:n])
    for x, mask in (
        (score[:0], live[:0]),
        (score[:, :, :128], live[:, :128]),
        (score[::2], live[:32]),
        (score[:32], live[::2]),
        (score[:1].half(), live[:1]),
        (score, live.float()),
        (score, live[:1]),
    ):
        with pytest.raises(ValueError, match="probability"):
            module.prefill_probabilities(x, mask)
    spills = 1
    with pytest.raises(RuntimeError, match="spilled"):
        module.prefill_probabilities(score, live)
