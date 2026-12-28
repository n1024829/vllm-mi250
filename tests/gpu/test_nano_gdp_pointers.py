"""Exact grouping checks against the ordered per-matrix GPU kernels."""

import pytest


@pytest.mark.parametrize("offset", [0, 1])
def test_six_original_weight_pointers(offset):
    import torch

    from scripts.nano_gdp_pointers import OPTIONS, ROWS, WIDTH, launch, project
    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv

    rng = torch.Generator(device="cuda").manual_seed(158 + offset)

    def draw(n):
        values = torch.randn(n * WIDTH + offset, device="cuda", generator=rng)
        return values.bfloat16()[offset:].view(n, WIDTH)

    x = draw(1)
    weights = [draw(n) for n in ROWS]
    assert len({w.untyped_storage().data_ptr() for w in weights}) == 6
    refs = []
    for w in weights:
        y = torch.empty((1, len(w)), device=x.device, dtype=torch.float32)
        ordered_mv[(len(w) // 8, 1)](x.view(torch.uint16), w.view(torch.uint16), y, len(w), WIDTH, **OPTIONS)
        refs.append(y)
    raw, kernel = launch(x, weights)
    assert kernel.n_spills == 0
    assert torch.equal(raw.view(torch.int32), torch.cat(refs, dim=1).view(torch.int32))
    parts = project(x, weights)
    assert [t.shape[1] for t in parts] == [16896, 72, 24, 1536]
    for result, ref in zip((*parts[0].split(ROWS[:3], -1), *parts[1:]), refs, strict=True):
        assert torch.equal(result.view(torch.int16), ref.bfloat16().view(torch.int16))
    with pytest.raises(ValueError):
        launch(x.expand(2, WIDTH), weights)
    with pytest.raises(ValueError):
        launch(x, list(reversed(weights)))
