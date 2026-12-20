"""Ordered softmax routing without importing Triton."""

from unittest.mock import PropertyMock, patch

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import ordered_sigmoid as ordered

FLAG = "VLLM_CDNA2_NANO_ORDERED_SOFTMAX"


def test_fallback(monkeypatch):
    score = torch.randn((2, 16, 16), generator=torch.Generator().manual_seed(24))
    live = torch.arange(16)[None, :] < torch.tensor([7, 16])[:, None]
    monkeypatch.delenv(FLAG, raising=False)
    before = ordered.softmax_dispatches
    control = ordered.vector_softmax(score, live)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.setenv(FLAG, "1")
    assert torch.equal(ordered.vector_softmax(score, live), control)
    assert ordered.softmax_dispatches == before
    with pytest.raises(ValueError, match="padded"):
        ordered.vector_softmax(score, live[:, :8])
    monkeypatch.setenv(FLAG, "true")
    with pytest.raises(ValueError, match=FLAG):
        ordered.vector_softmax(score, live)


def test_opt_in_geometry_and_capture(monkeypatch):
    score = torch.empty(64, 16, 32)
    live = torch.empty(64, 32, dtype=torch.bool)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    monkeypatch.delenv(FLAG, raising=False)
    eligible = ordered._use_fused_softmax
    with patch.object(torch.Tensor, "is_cuda", new_callable=PropertyMock, return_value=True):
        assert not eligible(score, live)
        monkeypatch.setenv(FLAG, "1")
        assert eligible(score, live)
        assert eligible(score[:1], live[:1])
        assert not eligible(score.half(), live)
        assert not eligible(score[:, :8].contiguous(), live)
        assert not eligible(score[..., :24].contiguous(), live[:, :24].contiguous())
        assert not eligible(score[..., ::2], live[:, ::2])
        assert not eligible(score, live.int())
        monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "0")
        assert not eligible(score, live)
        monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
        assert not eligible(score, live)
