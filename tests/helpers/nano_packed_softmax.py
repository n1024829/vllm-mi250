"""Interpreter comparison of the unchanged Nano softmax with the ordered reduction."""

import torch

from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax
from vllm_cdna2.models.mistral5_nano.short_softmax import _HIGH, _LOW, _POLY, OPTS, _softmax

torch.set_num_threads(1)
gen = torch.Generator().manual_seed(320)
for length in (7, 8, 2047, 2048):
    live = torch.arange(2048)[None, :] < length
    score = torch.randn((1, 16, 2048), generator=gen) * 2
    score[:, 1] = 12.0
    score[:, 2, :8] = torch.tensor([0.0, -86.0, -88.0, -100.0, -103.0, -104.0, -105.0, -1e30])
    score[:, 2, 8:] = -1e30
    score[:, 3, :2] = torch.tensor([3e38, -3e38])
    score.masked_fill_(~live[:, None, :], torch.nan)
    expected = vector_softmax(score, live)
    actual = torch.full_like(score, torch.nan)
    _softmax[(16,)](score, live, actual, 2048, _HIGH, _LOW, _POLY, allow_flush_denorm=False, **OPTS)
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    assert not actual.masked_select(~live[:, None, :]).any()

# Distinct masks on adjacent rows check the row // 16 lookup at a slice tail.
live = torch.arange(2048)[None, :] < torch.tensor([2048, 7, 8, 1025])[:, None]
score = torch.randn((4, 16, 2048), generator=gen)
score[:, 0] = 0
score[:, 1, :6] = torch.tensor([0.0, -88.0, -100.0, -103.0, -104.0, -105.0])
score[:, 1, 6:] = -1e30
score.masked_fill_(~live[:, None, :], torch.nan)
expected = vector_softmax(score, live)
actual = torch.full_like(score, torch.nan)
_softmax[(64,)](score, live, actual, 2048, _HIGH, _LOW, _POLY, allow_flush_denorm=False, **OPTS)
assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
assert 0 < actual[0, 1, 2] < torch.finfo(torch.float32).tiny
