"""Compare each active token to six independent ordered matrix launches."""

import pytest


@pytest.mark.parametrize("offset", [0, 1])
def test_short_gdp(offset):
    import torch

    from scripts.nano_short_gdp import OPTIONS, ROWS, WIDTH, _project, launch, project
    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv

    rng = torch.Generator(device="cuda").manual_seed(172 + offset)

    def draw(n):
        values = torch.randn(n * WIDTH + offset, device="cuda", generator=rng)
        return values.bfloat16()[offset:].view(n, WIDTH)

    inputs = draw(16)
    weights = [draw(n) for n in ROWS]
    assert len({w.untyped_storage().data_ptr() for w in weights}) == len(ROWS)
    refs = []
    for w in weights:
        y = torch.empty((len(inputs), len(w)), device=inputs.device, dtype=torch.float32)
        for x, row in zip(inputs, y, strict=True):
            ordered_mv[(len(w) // 8, 1)](
                x.view(torch.uint16), w.view(torch.uint16), row, len(w), WIDTH, **OPTIONS
            )
        refs.append(y)
    expected = torch.cat(refs, dim=1)
    args = [x.view(torch.uint16) for x in (inputs, *weights)]
    for n in range(1, 17):
        raw, kernel = launch(inputs[:n], weights)
        assert kernel.n_spills == 0
        assert torch.equal(raw.view(torch.int32), expected[:n].view(torch.int32))
        # Leave real nonzero activations after the tail and guard both
        # ends of the output. An inactive token must not write a row.
        guard = torch.full((18, sum(ROWS)), -1, device=inputs.device, dtype=torch.int32)
        tile = 1 << (n - 1).bit_length()
        _project[(sum(ROWS) // 8,)](
            *args, guard[1:].view(torch.float32), n, WIDTH, sum(ROWS), tile, **OPTIONS
        )
        assert (guard[0] == -1).all() and (guard[n + 1 :] == -1).all()
        assert torch.equal(guard[1 : n + 1], expected[:n].view(torch.int32))
        parts = project(inputs[:n], weights)
        assert [tuple(y.shape) for y in parts] == [(n, width) for width in (16896, 72, 24, 1536)]
        for actual, ref in zip((*parts[0].split(ROWS[:3], -1), *parts[1:]), refs, strict=True):
            assert torch.equal(actual.view(torch.int16), ref[:n].bfloat16().view(torch.int16))

    for invalid in (inputs[:0], draw(17), inputs[::2], inputs.float(), inputs[:, :-1], inputs[0]):
        with pytest.raises(ValueError):
            launch(invalid, weights)
    for bank in (weights[:-1], list(reversed(weights)), [*weights[:-1], weights[-1].float()]):
        with pytest.raises(ValueError):
            launch(inputs, bank)
