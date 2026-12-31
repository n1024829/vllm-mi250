"""Reject padded slot swaps and broken grouped expert arithmetic."""

import pytest
import torch

from scripts.nano_grouped_screen import check_tiles, inspect_dots, routes


def test_route_patterns():
    ids = torch.arange(20, dtype=torch.int32).reshape(2, 10)
    assert torch.equal(routes(ids, "recorded"), ids)
    assert torch.equal(routes(ids, "skew")[1], ids[0])
    many = routes(ids.repeat(256, 1), "disjoint")
    assert len(many.unique()) == 512
    assert not (many[:-1, :, None] == many[1:, None, :]).any()
    with pytest.raises(ValueError):
        routes(ids * 0, "recorded")


@pytest.mark.parametrize("width", [16, 32])
def test_permutation(width):
    ids = torch.arange(10, dtype=torch.int32).repeat(2, 1)
    slots = torch.full((11, width), 20, dtype=torch.int32)
    slots[:10, :2] = ids.T + torch.tensor([0, 10])
    owners = torch.arange(11, dtype=torch.int32)
    end = torch.tensor([10 * width], dtype=torch.int32)
    tiles = (slots.flatten(), owners, end)
    assert check_tiles(ids, tiles, width)["padding"] == 10 * width - 20
    for wrong in [(tiles[0], owners.flip(0), end), (tiles[0], owners, end - 1)]:
        with pytest.raises(ValueError):
            check_tiles(ids, wrong, width)
    slots[2, 0] = 12
    with pytest.raises(ValueError, match="permutation"):
        check_tiles(ids, tiles, width)


@pytest.mark.parametrize("repeat", [1, 10])
def test_independent_packed_dot(repeat):
    ids = torch.arange(10, dtype=torch.int32)[None]
    x = torch.ones(10 // repeat, 32, dtype=torch.bfloat16)
    raw = torch.zeros(10, 1, 16, dtype=torch.uint8)
    scales = torch.full((10, 1, 1), 127, dtype=torch.uint8)
    out = torch.zeros(10, 1, dtype=torch.bfloat16)
    assert inspect_dots(x, (raw, scales), ids, repeat, out, out)["mismatch_words"] == 0
    with pytest.raises(ValueError, match="Unexplained"):
        inspect_dots(x, (raw, scales), ids, repeat, out, out + 1)
