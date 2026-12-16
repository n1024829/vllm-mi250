"""The Mini controller experiment has no runtime imports in planning mode."""

import math
from types import SimpleNamespace

import pytest

from scripts.loop_down import K, N, SHORTLIST, STREAMS, VARIANTS, WIDTHS, spec
from scripts.loop_down_device import compare, main, timed


def test_launch_matrix():
    assert set(SHORTLIST) <= VARIANTS.keys()
    for width in WIDTHS:
        for streams in STREAMS:
            for arm in ("control", "tuned", *VARIANTS):
                grid, constants, opts = spec(arm, streams, width)
                if arm in VARIANTS:
                    assert grid == (4, streams)
                    assert constants["T"] == width
                    assert opts["num_warps"] == 1
                    assert opts["num_stages"] == (2 if arm.startswith("stage2_") else 1)
                    assert constants["LANES"] == arm.startswith(("lanes", "pipe"))
                    assert constants["AHEAD"] == arm.startswith(("ahead", "pipe"))
                    assert N == 16 * grid[0]
                else:
                    small = width == 1 or arm == "tuned"
                    assert grid == (streams, 1, 4 if small else 2)
                    assert constants == dict(K=4608, N=64, BM=16, BN=16 if small else 32, BK=64)
                    assert opts["num_warps"] == (1 if small else 4)
                assert K % constants["BK"] == 0 and constants["BK"] % 64 == 0
                assert opts["enable_fp_fusion"] is False


@pytest.mark.parametrize("shape", [(0, 1), (2, 1), (4, 8), (3, 0), (3, 4), (1, 15), (1, 17), (1, 512)])
def test_excludes_other_geometries(shape):
    with pytest.raises(ValueError):
        spec("pipe128", *shape)


def test_alternating_pairs():
    samples = dict(control=[5, 4]*10, candidate=[4, 5]*10)
    ratios = compare(samples, "control", "candidate")
    assert ratios == dict(speedup=1.025, forward=1.25, reverse=0.8, wins=10)
    for bad in ([1]*19, [0]*20, [math.inf]*20, [math.nan]*20):
        with pytest.raises(ValueError):
            compare(dict(samples, candidate=bad), "control", "candidate")


def test_record_all_pairs_before_waiting():
    order, waits = [], []

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing

        def record(self):
            self.at = len(order)

        def synchronize(self):
            waits.append(self.at)

        def elapsed_time(self, end):
            assert waits == [72] and end.at == self.at + 1
            return 0.012

    graphs = {k: SimpleNamespace(replay=lambda k=k: order.append(k)) for k in "abc"}
    result = timed(SimpleNamespace(cuda=SimpleNamespace(Event=Event)), graphs, 12)
    assert order == list("aaaabbbbcccc" + "abccba"*10)
    assert result == {k: [1.0]*20 for k in graphs}


def test_device_needs_explicit_execution(monkeypatch):
    monkeypatch.setattr("sys.argv", ["trial", "site", "model", "out"])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
