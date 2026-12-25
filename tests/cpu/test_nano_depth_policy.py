import pytest

from vllm_cdna2.models.mistral5_nano.depth_policy import Evidence, calibration, matched_order, select


def test_fallback_is_conservative_across_orders_and_near_stop():
    fast = {
        0: Evidence(100, 10, (), ()),
        1: Evidence(100, 12, (100,), (80,)),
        2: Evidence(100, 13, (100, 80), (80, 72)),
    }
    slow = {**fast, 1: Evidence(100, 22, (100,), (80,)), 2: Evidence(100, 15, (100, 10), (10, 1))}
    assert select([fast, fast], remaining=64) == 2
    assert select([fast, fast], remaining=2) == 1
    assert select([fast, fast], remaining=1) == 0
    assert select([fast, slow], remaining=64) == 0
    assert select([fast], remaining=64) == 0


def test_policy_rejects_censored_and_nonfinite_data():
    with pytest.raises(ValueError):
        Evidence(5, 1, (5, 4), (1, 0))
    with pytest.raises(ValueError):
        Evidence(5, float("inf"), (), ())
    progress = dict(steps=20, reached=[20, 10], accepted=[10, 4], committed=34)
    assert calibration(progress, 17).seconds == 2
    with pytest.raises(ValueError):
        calibration(progress | dict(committed=35), 17)


def test_matched_order_ignores_holdout_and_pools_time():
    trials = {
        name: [dict(length=12, decode_tps=rate) for rate in (1, speed, 100)]
        for name, speed in (("english", 5), ("code", 10), ("library", 0))
    }
    traces = {
        name: dict(progress=dict(accepted=[], reached=[], steps=10, committed=10))
        for name in ("english", "code")
    }
    arms = {0: (trials, traces)}
    assert matched_order(arms) == {0: Evidence(20, 3, (), ())}
    trials["code"][0]["length"] = 13
    with pytest.raises(ValueError, match="lengths"):
        matched_order(arms)
