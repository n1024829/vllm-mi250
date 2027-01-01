"""Offline compilation and interpretation of the opt-in GDP bookends."""

import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


def test_fusion_gfx90a():
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano import ordered_fusion as f

    for fn, signature, constants in [
        (
            f._conv_silu,
            dict(H="*bf16", W="*bf16", Y="*bf16"),
            dict(N=16896, B=128, HIGH=f._HIGH, LOW=f._LOW, POLY=f._POLY),
        ),
        (f._gated_rms, dict(X="*bf16", G="*u16", Table="*fp32", W="*bf16", Y="*bf16"), dict(H=24)),
    ]:
        compiled = triton.compile(
            ASTSource(fn=fn, signature=signature, constexprs=constants),
            target=GPUTarget("hip", "gfx90a", 64),
            options=f.OPTS,
        )
        assert compiled.asm["hsaco"]
        if fn is f._conv_silu:
            assert compiled.metadata.shared == 0
            assert re.search(r"\.amdhsa_private_segment_fixed_size\s+0\b", compiled.asm["amdgcn"])


def test_fusion_interpreter():
    path = Path(__file__).parents[1] / "helpers" / "nano_fusion.py"
    subprocess.run(
        [sys.executable, str(path)], env={**os.environ, "TRITON_INTERPRET": "1"}, timeout=300, check=True
    )


def test_readout_fallback_and_rejection(monkeypatch):
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_device, ordered_fp32
    from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables
    from vllm_cdna2.models.mistral5_nano.ordered_fusion import conv_silu, gated_rms

    monkeypatch.setattr(ordered_device, "rms", ordered_fp32.rms)
    weight = torch.randn(24, 64).bfloat16()
    tables = Tables({"weight": weight}, convolution="vector")
    assert not hasattr(tables, "fusion")
    assert not hasattr(tables, "conv_count") and not hasattr(tables, "rms_count")
    for rows in (1, 512, 504):
        x = torch.randn(rows, 24, 64).bfloat16()
        logits = torch.randn(rows, 1536).bfloat16()
        gate = tables.gate[logits.view(torch.int16).long() & 65535].view_as(x)
        expected = ordered_fp32.rms(x.float() * gate, weight)
        for outputs in (list(x), x):
            assert torch.equal(tables._readout(outputs, logits, weight), expected)
    with pytest.raises(ValueError, match="readout"):
        gated_rms(x, logits.float(), tables.gate, weight)
    with pytest.raises(ValueError, match="four taps"):
        conv_silu(x, weight)


@pytest.mark.parametrize(
    "flags,tiles,extra,error",
    [
        ({"VLLM_CDNA2_NANO_GRAPH_4K": "0"}, (0, 0), {}, "requires VLLM_CDNA2_NANO_GRAPH_4K=1"),
        ({"VLLM_CDNA2_NANO_PETIT_W1": "8"}, (8, 0), {}, "layout"),
        ({"VLLM_CDNA2_NANO_SINGLE": "16/16"}, (32, 32), {}, "layout"),
        ({"VLLM_CDNA2_NANO_EXPERT_TILE": "8"}, (0, 0), {}, "layout"),
        ({"VLLM_CDNA2_NANO_EXPERT_REUSE": "1"}, (0, 0), {}, "layout"),
    ],
)
def test_ordered_rejects_incompatible_fusion(monkeypatch, flags, tiles, extra, error):
    import torch

    from vllm_cdna2.models.mistral5_nano import candidate

    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_CONV_SILU", "1")
    monkeypatch.setenv("VLLM_CDNA2_NANO_GATED_RMS", "0")
    for name in (
        "VLLM_CDNA2_NANO_PETIT_W1",
        "VLLM_CDNA2_NANO_PETIT_W2",
        "VLLM_CDNA2_NANO_SINGLE",
        "VLLM_CDNA2_NANO_EXPERT_TILE",
        "VLLM_CDNA2_NANO_EXPERT_REUSE",
    ):
        monkeypatch.delenv(name, raising=False)
    for name, value in flags.items():
        monkeypatch.setenv(name, value)
    for name, value in extra.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(torch.backends.cpu, "get_cpu_capability", lambda: "AVX2")
    bank = NS(draft=False, tp=1, tiles=tiles, values={}, device="cpu")
    with pytest.raises(ValueError, match=error):
        candidate.Ordered(bank, prefill=False)
