"""Offline compilation and interpretation of the opt-in GDP bookends."""

import os
import subprocess
import sys
from pathlib import Path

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


def test_fusion_interpreter():
    path = Path(__file__).parents[1] / "helpers" / "nano_fusion.py"
    subprocess.run(
        [sys.executable, str(path)], env={**os.environ, "TRITON_INTERPRET": "1"}, timeout=180, check=True
    )


def test_readout_fallback_and_rejection(monkeypatch):
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_device, ordered_fp32
    from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables
    from vllm_cdna2.models.mistral5_nano.ordered_fusion import conv_silu, gated_rms

    monkeypatch.setattr(ordered_device, "rms", ordered_fp32.rms)
    weight = torch.randn(24, 64).bfloat16()
    tables = Tables({"weight": weight}, convolution="vector")
    for rows in (1, 512, 504):
        x = torch.randn(rows, 24, 64).bfloat16()
        logits = torch.randn(rows, 1536).bfloat16()
        gate = tables.gate[logits.view(torch.int16).long() & 65535].view_as(x)
        expected = ordered_fp32.rms(x.float() * gate, weight)
        for outputs in (list(x), x):
            assert torch.equal(tables._readout(outputs, logits, weight), expected)
    assert tables.rms_count == 0
    with pytest.raises(ValueError, match="readout"):
        gated_rms(x, logits.float(), tables.gate, weight)
    with pytest.raises(ValueError, match="four taps"):
        conv_silu(x, weight)
