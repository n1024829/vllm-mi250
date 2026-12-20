"""Failure handling for the one-load diagnostics, MTP and the profile review."""


import pytest
import torch

from vllm_cdna2.models.mistral5_nano import nano_full as full
from vllm_cdna2.models.mistral5_nano import nano_profile


@pytest.mark.parametrize("dtype", ["uint8", "bfloat16", "float32"])
def test_cache_check_bounds_strided_copies(monkeypatch, dtype):
    # Two full chunks and one tail row. Padding is dirty and outside the view.
    storage = torch.ones((9, 1024, 1026), dtype=getattr(torch, dtype))
    view = storage[:, :, 1:-1].transpose(1, 2)
    view.zero_()
    chunks = []

    def count(chunk):
        assert chunk.is_contiguous() and chunk.storage_offset() == 0
        assert chunk.numel() * chunk.element_size() <= 16 * 2**20
        chunks.append(len(chunk))
        return torch.count_nonzero(chunk)

    monkeypatch.setattr(torch.Tensor, "count_nonzero", count)
    assert full.cache_is_zero([view])
    assert chunks == [4, 4, 1]
    for row in (0, 3, 4, 8):
        view[row, -1, -1] = 1
        assert not full.cache_is_zero([view])
        view[row, -1, -1] = 0
    assert storage[:, :, 0].all() and storage[:, :, -1].all()
    if dtype == "float32":
        view[-1, -1, -1] = float("nan")
        assert not full.cache_is_zero([view])


def test_decode_attribution():
    def event(cat, name, t, d, c=None):
        return dict(cat=cat, name=name, tid=1, ts=t, dur=d, ph="X", args={"correlation": c})

    events = [
        event("user_annotation", "nano/decode", 0, 30),
        event("user_annotation", "nano/routed", 1, 12),
        event("user_annotation", "nano/partial", 3, 7),
        event("cuda_runtime", "launch", 5, 1, 11),
        event("hip_runtime", "launch", 12, 1, 13),
        event("kernel", "a", 14, 6, 11),
        event("kernel", "b", 16, 6, 13),
        event("kernel", "c", 25, 2, 17),
    ]
    result = nano_profile.analyse(events[::-1])
    assert result["groups"]["partial"]["busy_us"] == result["groups"]["routed"]["busy_us"] == 6
    assert result["busy_us"] == 10 and result["uncovered_us"] == 3
    assert result["groups"]["unattributed"]["launches"] == 1
    with pytest.raises(ValueError):
        nano_profile.analyse(events[:2])
