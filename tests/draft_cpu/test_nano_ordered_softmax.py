"""The fast path belongs to the selected target, including its graph capture."""

import sys
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import candidate


def test_softmax_geometry(monkeypatch):
    score = torch.empty(64, 16, 32)
    live = torch.empty(64, 32, dtype=torch.bool)
    target = candidate.Ordered.__new__(candidate.Ordered)
    with pytest.raises(ValueError, match="ROCm"):
        target._softmax(score, live)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    launch = Mock(return_value=score)
    name = candidate.__package__ + ".ordered_softmax"
    monkeypatch.setitem(sys.modules, name, NS(_fused_softmax=launch))
    for x, mask in (
        (score.half(), live),
        (score[:, :8].contiguous(), live),
        (score[..., :24].contiguous(), live[:, :24].contiguous()),
        (score[..., ::2], live[:, ::2]),
        (score, live.int()),
        (score, live[:, :8]),
    ):
        with pytest.raises(ValueError, match="ROCm"):
            target._softmax(x, mask)
    launch.assert_not_called()
    assert target._softmax(score, live) is score
    launch.side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        target._softmax(score, live)
    assert target.softmax_count == 1


def test_softmax_per_target(monkeypatch):
    pages = NS(draft=False, write=lambda *args: None, select=lambda m, *args: m.slots)
    package = candidate.__package__ + "."
    monkeypatch.setattr(candidate, "gather", lambda *args: (None, None))
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.Tensor, "is_cuda", True)
    monkeypatch.setitem(sys.modules, package + "ordered_softmax", NS(_fused_softmax=lambda s, m: s))

    def sparse(q, *args, softmax=None, mode="ordered"):
        if softmax:
            softmax(torch.ones(len(q), 16, 64), torch.ones(len(q), 64, dtype=torch.bool))
        return q

    def packed(pages, batch, q, *args, softmax=None):
        for part in q.split(64):
            sparse(part, softmax=softmax)
        return q

    monkeypatch.setitem(sys.modules, package + "ordered_attention", NS(attend_rows=sparse))
    monkeypatch.setitem(sys.modules, package + "prefill_attention", NS(attention_chunk=packed))
    target, control = (candidate.Ordered.__new__(candidate.Ordered) for _ in range(2))
    target.fuse_softmax = True
    for obj in (target, control):
        obj.prefill = True
        obj.prefill_count = 0
        obj.lut = None
    for n, capture in ((65, False), (1, False), (1, True)):
        monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capture)
        batch = NS(maximum=64 + n, slots=range(n))
        for obj in (target, control):
            q = torch.zeros(n, 16, 256)
            obj.attend(pages, batch, q, None, None, None, None)
    assert (target.prefill_count, control.prefill_count) == (1, 1)
    assert (target.softmax_count, control.softmax_count) == (4, 0)
