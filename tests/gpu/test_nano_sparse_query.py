"""Check the packed query path across device page remaps and exact cutoff ties."""


def test_prepared_selection(monkeypatch):
    import torch

    from tests.helpers.nano_sparse_query import check_scores
    from vllm_cdna2.models.mistral5_nano.sparse import Paged

    monkeypatch.setenv("VLLM_CDNA2_NANO_INDEX", "scalar")
    control, batch, q, weights = check_scores("cuda")
    monkeypatch.setenv("VLLM_CDNA2_NANO_INDEX", "prepared")
    candidate = Paged(control.cache, False)
    saved = control.cache.clone()
    previous = None
    for _ in range(2):
        control.check(batch)
        expected = control.select(batch, q, weights)
        actual = candidate.select(batch, q, weights)
        assert torch.equal(actual, expected)
        assert (actual[-1] == -1).all()
        if previous is not None:
            assert not torch.equal(actual[2:4], previous[2:4])
        else:
            previous = actual
            batch.table.copy_(batch.table.flip(1))
            batch.slots[:-1] = batch.ends[:-1].long() - 1 + 256
            q.neg_()

    # With all scores tied, keep the first 2048 positions in chronological order.
    tied = candidate.select(batch, q, weights.zero_())
    assert (tied[:-1] == torch.arange(2048, device=q.device)).all()
    assert (tied[-1] == -1).all()
    assert torch.equal(control.cache, saved)
