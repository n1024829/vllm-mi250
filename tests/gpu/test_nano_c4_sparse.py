"""Compare the installed four-slot attention paths before any timing."""

from unittest.mock import patch

import torch

from tests.helpers.nano_c4_sparse import mixed_steps
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano import candidate, ordered_sigmoid, prefill_attention
from vllm_cdna2.models.mistral5_nano.sparse import TOP, Paged


def observe(pages, batch, args, packed):
    op = object.__new__(candidate.Ordered)
    op.prefill = False
    op.prefill_kernel = candidate.C4_SPARSE if packed else candidate.C4_RECURRENT
    op.prefill_count = 0
    op.lut = torch.arange(256, dtype=torch.uint8).view(cpu.FP8).float().cuda()
    module = prefill_attention if packed else ordered_sigmoid
    softmax = module.vector_softmax
    seen = []
    selected = []
    select = pages.select

    def record(scores, live):
        prob = softmax(scores, live)
        seen.append((scores.clone(), live.clone(), prob.clone()))
        return prob

    def capture(*inputs):
        ids = select(*inputs)
        selected.append(ids.clone())
        return ids

    with patch.object(module, "vector_softmax", record), patch.object(pages, "select", capture):
        out = op.attend(pages, batch, *args)
    assert op.prefill_count == int(packed)
    width = 64 if packed else 8
    assert len(seen) == (len(out) + width - 1) // width
    (ids,) = selected
    scores, live, prob = (torch.cat(parts) for parts in zip(*seen, strict=True))
    assert torch.equal(live, torch.arange(TOP, device="cuda") < batch.ends.clamp_min(1)[:, None])
    assert not prob.masked_select(~live[:, None]).count_nonzero()
    return ids, live, scores.masked_fill(~live[:, None], 0), prob, out


def test_packed_mixed_prefill_and_reassignment():
    cache, steps = mixed_steps("cuda")
    control = Paged(cache, False)
    trial = Paged(cache.clone(), False)
    assert control.index_mode == trial.index_mode == "scalar"
    for batch, args in steps:
        expected = observe(control, batch, args, False)
        actual = observe(trial, batch, args, True)
        for ref, result in zip(expected, actual, strict=True):
            assert ref.shape == result.shape and ref.dtype == result.dtype
            assert torch.isfinite(ref).all()
            assert torch.equal(ref.view(torch.uint8), result.view(torch.uint8))
        assert torch.equal(control.cache, trial.cache)
        assert (trial.cache[0] == 255).all()
