"""Check the streaming permutation at full target N and K without allocating a bank."""

from unittest.mock import patch

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import layout, weights


@pytest.mark.parametrize("tiles", [(0, 0), (8, 0), (0, 32), (8, 16), (16, 32), (32, 8)])
def test_round_trip(tiles):
    prefix = "layers.5.experts."
    specs = {name: spec for name, spec in layout.schema() if name.startswith((prefix + "0.", prefix + "1."))}
    rng = torch.Generator().manual_seed(217)
    inputs = {}
    for name, (_, shape, _) in specs.items():
        limit = 255 if name.endswith("_scale") else 256
        values = torch.randint(limit, shape, dtype=torch.uint8, generator=rng)
        values[0, :4] = torch.tensor([0, 254, 1, 127] if limit == 255 else [0x08, 0x80, 0x88, 0xFF])
        inputs[name] = values
    originals = {k: v.clone() for k, v in inputs.items()}
    bank = weights.stream(reversed(inputs.items()), specs, "cpu", count=2, tiles=tiles)
    for name, value in inputs.items():
        key, expert = weights.unpack_key(name)
        tile = tiles[specs[name][2]]
        actual = bank[key][expert]
        assert actual.is_contiguous() and actual.numel() == value.numel()
        if tile:
            groups = value.shape[1] // (1 if name.endswith("_scale") else 16)
            assert actual.shape[:3] == (len(value) // tile, groups, tile)
            # Last output of the second tile at an interior K group.
            expected = value[2 * tile - 1].reshape(groups, -1)[3]
            assert torch.equal(actual[1, 3, -1].reshape(-1), expected)
            actual = actual.transpose(1, 2).reshape_as(value)
        assert torch.equal(actual, originals[name]) and torch.equal(value, originals[name])


def test_expert_load_guards():
    for kwargs in (dict(tp=2), dict(draft=True)):
        with pytest.raises(ValueError, match="TP1"):
            weights.stream([], {}, "cpu", tiles=(8, 16), **kwargs)
    for bad in ((4, 0), (0, 64), (16,)):
        with pytest.raises(ValueError, match="tile widths"):
            weights.stream([], {}, "cpu", tiles=bad)
    with pytest.raises(ValueError, match="complete"):
        weights.tile_expert(torch.empty((16, 16), dtype=torch.uint8), 32, scales=False)
    with pytest.raises(ValueError, match="complete"):
        weights.tile_expert(torch.empty((32, 15), dtype=torch.uint8), 8, scales=False)


def test_reserved_scale_does_not_publish_partial_bank():
    name = "layers.5.experts.0.w2.weight_scale"
    bank = weights.Bank("cpu", 0, 1, False, (0, 16))
    bad = torch.full((32, 2), 255, dtype=torch.uint8)
    with patch.object(weights, "schema", return_value={name: ("U8", (32, 2), 1)}):
        with pytest.raises(ValueError, match="Reserved"):
            bank.load([(name, bad)])
    assert not bank.values and set(bank._buffers) == {"clamp", "shared"}
