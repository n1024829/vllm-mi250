"""Two-row exactness across matrix boundaries, shifted inputs and lane-order witnesses."""

import pytest


@pytest.mark.parametrize("offset", [0, 1])
def test_both_rows(offset):
    import torch

    from scripts.nano_verify_loads import OPTIONS, ROWS, WIDTH, _project, launch, project
    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv

    rng = torch.Generator(device="cuda").manual_seed(323 + offset)

    def draw(n):
        values = torch.randn(n * WIDTH + offset, device="cuda", generator=rng)
        return values.bfloat16()[offset:].view(n, WIDTH)

    x = draw(2)
    weights = [draw(n) for n in ROWS]
    assert len({w.untyped_storage().data_ptr() for w in weights}) == 6
    assert all(t.data_ptr() % 16 == 2 * offset for t in (x, *weights))
    x[0, :32] = 1
    x[1, :32] = -2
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
        y = torch.empty(2, len(w), device=x.device, dtype=torch.float32)
        ordered_mv[(len(w) // 8, 2)](inputs[0], inputs[i + 1], y, len(w), WIDTH, **OPTIONS)
        assert y[0, :4].tolist() == [1, 1, 1 + 1 / 256, 1 + 3 / 256]
        assert y[0, 2:4].bfloat16().float().tolist() == [1, 1 + 1 / 64]
        assert y[0, -1].item() == i + 2
        assert torch.equal(y[1, :4], -2 * y[0, :4])
        assert y[1, -1].item() == -2 * (i + 2)
        refs.append(y)
    expected = torch.cat(refs, dim=1)
    for groups in (8, 16, 24, 32):
        raw, compiled = launch(x, weights, groups)
        assert compiled.n_spills == 0
        assert torch.equal(raw.view(torch.int32), expected.view(torch.int32))
        parts = project(x, weights, groups)
        assert all(p.shape[0] == 2 and p.is_contiguous() for p in parts)
        assert [p.shape[1] for p in parts] == [sum(ROWS[:3]), *ROWS[3:]]
        assert torch.equal(torch.cat(parts, dim=1).view(torch.int16), expected.bfloat16().view(torch.int16))
        guard = torch.full((4, sum(ROWS)), -1, device=x.device, dtype=torch.int32)
        _project[(sum(ROWS) // 8,)](
            *inputs, guard[1:3].view(torch.float32), WIDTH, sum(ROWS), groups, **OPTIONS
        )
        assert (guard[[0, 3]] == -1).all()
        assert torch.equal(guard[1:3], expected.view(torch.int32))
        assert all(torch.equal(a, b) for a, b in zip(inputs, snapshot, strict=True))
    for bad in (12, 64, 16.0, False):
        with pytest.raises(ValueError, match="Expected two contiguous"):
            launch(x, weights, bad)
    with pytest.raises(ValueError, match="Expected two contiguous"):
        launch(x[:1], weights, 16)
    with pytest.raises(ValueError, match="Expected two contiguous"):
        launch(x.repeat(2, 1), weights, 16)
    with pytest.raises(ValueError, match="Expected two contiguous"):
        launch(x, weights[::-1], 32)


def test_shared_gdp_window_replay():
    from tests.helpers.nano_verify_gdp import check_window

    check_window("cuda")
