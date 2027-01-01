"""Device selection and captured replay against fresh scalar stable argsort."""


def test_tiled_scores():
    from tests.helpers.nano_sparse_select import check_tiles

    check_tiles("cuda")


def test_tiled_replay(monkeypatch):
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5_nano import sparse

    rng = torch.Generator().manual_seed(470)
    cache = torch.zeros(35, 256, 660, device="cuda", dtype=torch.uint8)
    monkeypatch.setenv("VLLM_CDNA2_NANO_INDEX", "scalar")
    control = sparse.Paged(cache, False)
    control.keys.copy_(torch.randn(control.keys.shape, generator=rng).to(cpu.FP8).view(torch.uint8))
    control.scales.copy_(torch.rand(control.scales.shape, generator=rng))
    saved = cache.clone()
    monkeypatch.setenv("VLLM_CDNA2_NANO_INDEX", "tiled")
    tiled = sparse.Paged(cache, False)
    assert tiled.index_mode == "tiled"

    # Two disjoint histories, a padded row and a partial second query group.
    table = torch.randperm(34, generator=rng).int().add(1).reshape(2, 17).cuda()
    ends = torch.tensor(
        [2048, 2049, 4096, 4097, 2046, 2047, 4094, 4095] * 2 + [0], dtype=torch.int32, device="cuda"
    )
    requests = torch.tensor([0] * 8 + [1] * 8 + [-1], dtype=torch.int32, device="cuda")
    batch = sparse.Batch(table, torch.empty_like(ends, dtype=torch.int64), requests, ends, 4097)
    q = torch.randn(17, 4, 128, generator=rng).bfloat16().cuda()
    weights = torch.randn(17, 4, generator=rng).bfloat16().cuda()

    def reference(pool):
        pos = ends.long() - 1
        slots = table[requests.long(), pos // 256] * 256 + pos % 256
        batch.slots.copy_(slots.masked_fill(requests < 0, -1))
        pool.check(batch)
        return pool.select(batch, q, weights)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        expected = reference(control)
        assert torch.equal(tiled.select(batch, q, weights), expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            actual = tiled.select(batch, q, weights)
        graph.replay()
        assert torch.equal(actual, expected)
        # Cancel request zero, then refill with different pages and queries.
        requests[:8] = -1
        old = ends[:8].clone()
        ends[:8].zero_()
        expected = reference(control)
        graph.replay()
        assert torch.equal(actual, expected) and (actual[:8] == -1).all()
        requests[:8] = 0
        ends[:8].copy_(old)
        table[0].copy_(table[0].flip(0))
        q[:8].neg_()
        remapped = reference(control)
        graph.replay()
        assert torch.equal(actual, remapped)
        assert torch.equal(actual[8:], expected[8:])
        weights.zero_()
        graph.replay()
        assert torch.equal(actual, reference(control))
        assert torch.equal(cache, saved)
        monkeypatch.setenv("VLLM_CDNA2_NANO_INDEX", "scalar")
        assert torch.equal(actual, reference(sparse.Paged(saved, False)))
