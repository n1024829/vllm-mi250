"""Word comparisons for the installed 2048-key prefill substitution."""

from unittest.mock import patch

from scripts import nano_packed_decode as study


def test_masked_prefill_probabilities():
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax
    from vllm_cdna2.models.mistral5_nano.short_softmax import prefill_probabilities

    lengths = torch.tensor([1, 7, 8, 63, 64, 65, 1025, 2047, 2048], device="cuda")
    live = torch.arange(2048, device="cuda") < lengths[:, None]
    score = torch.zeros((len(live), 16, 2048), device="cuda")
    score[:, 0, :6] = torch.tensor([0.0, -88.0, -100.0, -103.0, -104.0, -105.0], device="cuda")
    score[:, 0, 6:] = -1e30
    score.masked_fill_(~live[:, None], torch.nan)
    expected = vector_softmax(score, live)
    actual = prefill_probabilities(score, live)
    assert torch.isfinite(actual).all() and not actual.masked_select(~live[:, None]).any()
    assert 0 < actual[-1, 0, 2] < torch.finfo(torch.float32).tiny
    assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))


def test_prefill_pages_and_tails():
    import torch

    from vllm_cdna2.models.mistral5_nano import prefill_attention, short_softmax
    from vllm_cdna2.models.mistral5_nano.sparse import Batch

    inputs = study.buffers(study.TOP, "cuda")
    pages, base, query, _, lut = inputs
    for reverse, n in [(False, 65), (True, 120), (False, 65)]:
        # All scalar index scores tie. Only the first 2048 positions have
        # valid KV, even in the suffix where the candidate set is larger.
        case = study.Case(study.TOP, study.TOP, reverse)
        study.populate(inputs, case)
        pages.keys.zero_()
        pages.scales.fill_(1)
        ends = torch.arange(2017, 2017 + n, dtype=torch.int32, device="cuda")
        pos = ends.long() - 1
        slots = base.table[0, pos // pages.p].long() * pages.p + pos % pages.p
        batch = Batch(base.table, slots, torch.zeros_like(ends), ends, 2016 + n)
        pages.check(batch)
        q = query.expand(n, -1, -1).contiguous()
        q[::3].zero_()
        ids = pages.select(batch, q.new_ones((n, 4, 128)), q.new_ones((n, 4)))
        order = torch.arange(study.TOP, device="cuda", dtype=torch.int32)
        assert torch.equal(ids, torch.where(order < ends[:, None], order, -1))
        saved = pages.cache.clone()
        args = pages, batch, q, ids, study.TOP, lut
        expected = prefill_attention.attention_chunk(*args)
        original = short_softmax.prefill_probabilities
        slices = []

        def observe(score, live):
            slices.append(len(score))
            prob = original(score, live)
            ref = prefill_attention.vector_softmax(score, live)
            assert torch.isfinite(prob).all()
            assert torch.equal(prob.view(torch.int32), ref.view(torch.int32))
            return prob

        with patch.object(short_softmax, "prefill_probabilities", observe):
            actual = prefill_attention.attention_chunk(*args, fused_softmax=True)
        assert slices == [64, n - 64]
        assert actual.dtype == expected.dtype == torch.bfloat16 and torch.isfinite(expected).all()
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        assert torch.equal(pages.cache, saved)
        rollback = prefill_attention.attention_chunk(*args)
        assert torch.equal(rollback.view(torch.int16), expected.view(torch.int16))
