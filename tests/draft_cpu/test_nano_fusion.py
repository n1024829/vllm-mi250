"""Ordered GDP flag and fallback contracts without importing Triton."""

import pytest
import torch

from vllm_cdna2.models.mistral5_nano.candidate import enabled
from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables
from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_silu


@pytest.mark.parametrize("suffix", ["CONV_SILU", "GATED_RMS", "WAVE64_DECODE", "ORDERED_SOFTMAX"])
def test_kernel_requires_target_opt_in(monkeypatch, suffix):
    name = "VLLM_CDNA2_NANO_" + suffix
    monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("VLLM_CDNA2_NANO_4K", raising=False)
    assert not enabled(name)
    monkeypatch.setenv(name, "yes")
    with pytest.raises(ValueError, match=name):
        enabled(name)
    monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match="requires"):
        enabled(name)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    assert enabled(name)
    monkeypatch.setenv(name, "0")
    assert not enabled(name)


def test_ordered_history_and_fallback():
    rng = torch.Generator().manual_seed(211)
    stream = torch.randn(1020, 128, generator=rng).bfloat16()
    taps = torch.randn(128, 4, generator=rng).bfloat16()
    tables = Tables({"taps": taps}, convolution="vector")
    assert not tables.fuse_conv and not tables.fuse_rms
    past = stream[:3]
    start = 3
    for rows in (512, 504, 1):
        raw = stream[start : start + rows]
        mixed, history = tables._mix(past, raw, taps)
        terms = [stream[start - 3 + i : start - 3 + i + rows].float() * taps[:, i].float() for i in range(4)]
        z = sum(terms)
        assert torch.equal(mixed, vector_silu(z).bfloat16())
        assert not torch.equal(mixed, vector_silu(z.bfloat16().float()).bfloat16())
        start += rows
        assert torch.equal(history, stream[start - rows - 2 : start])
        past = history[-3:]
        assert torch.equal(past, stream[start - 3 : start])
    assert tables.conv_count == tables.rms_count == 0
