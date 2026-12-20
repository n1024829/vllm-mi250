"""Packed projection metadata and routing. Requires no torch or GPU stack."""

from collections import Counter
from random import Random

import pytest

from vllm_cdna2.catalog import MINI, model_shape, models
from vllm_cdna2.kernels.common.nvfp4.packed import Projection, align
from vllm_cdna2.layouts import ERGO, SMALL


@pytest.mark.parametrize(
    "name,tp,fmt",
    [
        (MINI, 1, "nvfp4"),
        (MINI, 1, "mxfp8"),
        (SMALL, 8, "nvfp4"),
        (SMALL, 8, "mxfp8"),
        (ERGO, 1, "mxfp4"),
    ],
)
def test_pinned_banks(name, tp, fmt):
    shape = model_shape(models()[name])
    h, inner = shape["hidden"], shape["intermediate"]
    local = shape["experts"] // tp
    for n, k, repeat in ((inner if name == ERGO else 2 * inner, h, 8), (h, inner, 1)):
        p = Projection(fmt, local, n, k, repeat)
        assert p.weight_shape == (local, n, k if fmt == "mxfp8" else k // 2)
        assert p.scale_shape == (local, n, k // (16 if fmt == "nvfp4" else 32))
        if name == ERGO:
            assert local * n * (k // 2) == 2**32
        assert p.schedule()["BK"] == (128 if fmt == "nvfp4" else 64)
        assert p.schedule()["VARIANT"] == "lookup"
        assert p.schedule(aligned=False)["VARIANT"] == "direct"
        assert p.schedule(aligned=False)["BK"] == (32 if fmt == "mxfp8" else 64)
        if fmt in ("nvfp4", "mxfp4"):
            assert p.schedule("packed")["VARIANT"] == "packed"
            assert p.schedule("packed", aligned=False)["VARIANT"] == "direct"
        else:
            with pytest.raises(ValueError):
                p.schedule("packed")


@pytest.mark.parametrize("fmt,k", [("nvfp4", 80), ("mxfp8", 96), ("mxfp4", 32)])
def test_partial_tiles(fmt, k):
    assert Projection(fmt, 3, 32, k, 3).schedule()["VARIANT"] == "direct"
    assert Projection(fmt, 3, 41, 128, 3).schedule()["VARIANT"] == "direct"
    assert Projection(fmt, 3, 32, 128, 3).schedule()["REPEAT"] == 3


@pytest.mark.parametrize(
    "change",
    [
        dict(fmt="fp8"),
        dict(k=129),
        dict(k=-128),
        dict(experts=0),
        dict(n=False),
        dict(repeat=0),
        dict(k=128.0),
        dict(n=2**31),
        dict(experts=2**29, n=2**29),
    ],
)
def test_invalid_layout(change):
    with pytest.raises(ValueError):
        Projection(**(dict(fmt="nvfp4", experts=2, n=32, k=128, repeat=1) | change))


@pytest.mark.parametrize("count", [1, 2, 8, 15, 16, 17, 31, 32, 33, 127, 128, 511, 512, 513])
@pytest.mark.parametrize("tp,experts", [(1, 128), (8, 384), (1, 256)])
def test_all_local_slots_once(count, tp, experts):
    rng = Random(825 + count)
    local = experts // tp
    for batch in (
        [[0] * 8] * count,
        [rng.sample(range(experts), 8) for _ in range(count)],
        [[-1] * 8 if i % 4 == 0 else [0, 1, 47, 48, 95, 96, 97, experts - 1] for i in range(count)],
    ):
        ids = sum(batch, [])
        seen = Counter()
        for rank in range(tp):
            slots, owners, padded = align(ids, rank * local, local)
            assert len(slots) == padded[0] == len(owners) * 16
            for i, owner in enumerate(owners):
                assert 0 <= owner < local
                tile = slots[i * 16 : i * 16 + 16]
                assert tile == sorted(tile) and tile[0] != len(ids)
                for slot in tile:
                    if slot != len(ids):
                        assert ids[slot] == rank * local + owner
                        seen[slot] += 1
        assert seen == Counter(i for i, expert in enumerate(ids) if expert >= 0)


def test_invalid_routes_and_schedule():
    for args in (([False], 0, 1), ([-2], 0, 1), ([0], -1, 1), ([1], 0, 0)):
        with pytest.raises(ValueError):
            align(*args)
    with pytest.raises(ValueError):
        Projection("mxfp4", 2, 32, 128, 3).schedule("unknown")
