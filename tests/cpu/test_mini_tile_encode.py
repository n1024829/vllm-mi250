"""Bound the untimed checks and the diagnostic comparison without importing ROCm."""

import pytest

from tests.helpers import mini_tile_encode as tiles


@pytest.mark.parametrize("case", tiles.CASES)
def test_dispatch(case):
    _, sizes, ends = tiles.plan(case)
    assert len(sizes) == 2 and sum(sizes) <= 512 and ends[-1] <= 2050
    for arm in ("packed", "serial"):
        calls = [
            dict(causal=False, q=bounds, k=bounds)
            for bounds in ([ends] if arm == "packed" else [[0, 4 * n + 1] for n in sizes])
            for _ in range(23)
        ]
        tiles.check_dispatch(case, arm, calls)
        for bad in (calls[:-1], calls + [calls[0]]):
            with pytest.raises(ValueError):
                tiles.check_dispatch(case, arm, bad)
        for key, value in (("causal", True), ("q", [0, 0]), ("k", ends[::-1])):
            with pytest.raises(ValueError):
                tiles.check_dispatch(case, arm, [*calls[:-1], calls[-1] | {key: value}])


def test_pair_order_and_limits():
    assert tiles.plan("AB")[2] == [0, 25, 42]
    assert tiles.plan("BA")[2] == [0, 17, 42]
    assert tiles.plan("DD")[2] == [0, 1025, 2050]
    assert tiles.plan("ED")[1] == [96, 256]
    for case in ("", "A", "AE", "DDD"):
        with pytest.raises(ValueError):
            tiles.plan(case)


def test_serial_ownership():
    class Split:
        def __init__(self, items, expected):
            self.items = items
            self.expected = expected

        def split(self, sizes):
            assert sizes == self.expected
            return self.items

    pixels = Split(("a", "b"), [6, 4])
    grid = Split(("wide", "tall"), 1)

    def embed(x, y):
        if x is pixels and y is grid:
            return ("a-wide", "b-tall")
        return (x + "-" + y,)

    for arm in ("serial", "packed"):
        assert tiles.encode(embed, arm, pixels, grid, [6, 4]) == ("a-wide", "b-tall")
    with pytest.raises(ValueError):
        tiles.encode(embed, "serial", pixels, Split(("wide",), 1), [6, 4])


def test_pair_latency_is_for_two_tiles():
    samples = list(range(1, 12))
    result = tiles.summary(samples)
    assert result["samples_ns"] == samples and result["tiles_per_second"] == 2e9 / 6
    for bad in (samples[:-1], samples + [1], samples[:-1] + [0], samples[:-1] + [True]):
        with pytest.raises(ValueError):
            tiles.summary(bad)


def test_requires_single_mi210_allocation(monkeypatch, tmp_path):
    monkeypatch.setenv("SLURM_JOB_ID", "123")
    for partition, gpus in (("MI250", "1"), ("MI210", "2"), ("MI210", "0")):
        monkeypatch.setenv("SLURM_JOB_PARTITION", partition)
        monkeypatch.setenv("SLURM_GPUS_ON_NODE", gpus)
        with pytest.raises(ValueError, match="one allocated MI210"):
            tiles.run(tmp_path, "serial")
