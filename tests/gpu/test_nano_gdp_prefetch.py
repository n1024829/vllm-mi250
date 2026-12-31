"""One-row exactness across matrix boundaries, shifted inputs and lane-order witnesses."""

import pytest


@pytest.mark.parametrize("offset", [0, 1])
def test_one_row(offset):
    import torch

    from scripts.nano_gdp_prefetch import OPTIONS, ROWS, WIDTH, _project, launch, project
    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv

    rng = torch.Generator(device="cuda").manual_seed(304 + offset)

    def draw(n):
        values = torch.randn(n * WIDTH + offset, device="cuda", generator=rng)
        return values.bfloat16()[offset:].view(n, WIDTH)

    x = draw(1)
    weights = [draw(n) for n in ROWS]
    assert len({w.untyped_storage().data_ptr() for w in weights}) == 6
    assert all(t.data_ptr() % 16 == 2 * offset for t in (x, *weights))
    x[:, :32] = 1
    # FP32 loses the second term in a single lane, then keeps the fourth.
    terms = torch.tensor([2**24, 1, -(2**24), 1], device="cuda", dtype=x.dtype)
    for i, w in enumerate(weights):
        w[:4].zero_()
        w[0, :32:8] = terms
        w[1, :4] = terms
        w[2:4, 0] = 1
        w[2, 8] = 1 / 256
        w[3, 8] = 3 / 256
        # The last row distinguishes allocations on either side of each boundary.
        w[-1].zero_()
        w[-1, 0] = i + 2
    inputs = [t.view(torch.uint16) for t in (x, *weights)]
    snapshot = [t.clone() for t in inputs]
    refs = []
    for i, w in enumerate(weights):
        y = torch.empty(1, len(w), device=x.device, dtype=torch.float32)
        ordered_mv[(len(w) // 8, 1)](inputs[0], inputs[i + 1], y, len(w), WIDTH, **OPTIONS)
        assert y[0, :4].tolist() == [1, 1, 1 + 1 / 256, 1 + 3 / 256]
        assert y[0, 2:4].bfloat16().float().tolist() == [1, 1 + 1 / 64]
        assert y[0, -1].item() == i + 2
        refs.append(y)
    expected = torch.cat(refs, dim=1)
    for groups in (12, 16, 24, 32):
        raw, compiled = launch(x, weights, groups)
        assert compiled.n_spills == 0
        assert torch.equal(raw.view(torch.int32), expected.view(torch.int32))
        parts = project(x, weights, groups)
        assert [p.shape[1] for p in parts] == [sum(ROWS[:3]), *ROWS[3:]]
        assert torch.equal(torch.cat(parts, dim=1).view(torch.int16), expected.bfloat16().view(torch.int16))
        guard = torch.full((3, sum(ROWS)), -1, device=x.device, dtype=torch.int32)
        _project[(sum(ROWS) // 8,)](*inputs, guard[1].view(torch.float32), WIDTH, groups, **OPTIONS)
        assert (guard[[0, 2]] == -1).all()
        assert torch.equal(guard[1], expected[0].view(torch.int32))
        assert all(torch.equal(a, b) for a, b in zip(inputs, snapshot, strict=True))
    for bad in (8, 64, 16.0, False):
        with pytest.raises(ValueError, match="Expected one contiguous"):
            launch(x, weights, bad)
    with pytest.raises(ValueError, match="Expected one contiguous"):
        launch(x.repeat(2, 1), weights, 16)
    with pytest.raises(ValueError, match="Expected one contiguous"):
        launch(x, weights[::-1], 32)
