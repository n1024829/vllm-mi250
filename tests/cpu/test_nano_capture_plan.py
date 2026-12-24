from random import Random

import pytest

from scripts.nano_capture_plan import replay, shortlist


def test_head_survives_width_change_only():
    result = replay([(1, 128), (0, 0), (1, 128), (1, 129), (1, 2048), (1, 2049), (4, 2049), (4, 4096)])
    assert result["evictions"] == 3
    assert result["warmups"] == 4
    assert result["replays"] == result["body_captures"] == 3
    assert result["head_captures"] == 2
    assert result["peak_expanded_kv_bytes"] == 16 * 1024**2


def test_hold_only_within_dense_regime():
    trace = [(1, 129), (1, 128)] * 1000
    assert replay(trace)["replays"] == 0
    assert replay(trace, hold=True)["replays"] == 1999
    assert replay([(4, 2049), (4, 128)], hold=True)["replays"] == 0


def test_shortlist_reduces_waste_and_rejects_churn():
    trace = [(4, end) for end in range(129, 193)]
    result = shortlist(trace)
    assert result["candidate"]["key_positions"] * 8 == result["control"]["key_positions"]
    assert result["candidate"]["widths"][0] == 256
    # A tempting new boundary would constantly drain the only resident body.
    result = shortlist([(1, 256), (1, 257)] * 500)
    assert result["candidate"]["widths"][0] == 512
    assert result["candidate"]["evictions"] == 0


def test_no_new_captures_under_mixed_widths():
    rng = Random(2026)
    trace = [(rng.randint(1, 4), rng.choice([64, 129, 257, 512, 2049])) for _ in range(2000)]
    result = shortlist(iter(trace))
    a, b = result["control"], result["candidate"]
    assert a["expanded_steps"] == b["expanded_steps"] == 0
    assert a["replays"] <= b["replays"] and a["head_captures"] == b["head_captures"]
    for key in ("warmups", "body_captures", "evictions", "peak_expanded_kv_bytes", "key_positions"):
        assert b[key] <= a[key]


@pytest.mark.parametrize("event", [(0, 0), (0, 2), (1, 1), (1, 4097), (5, 64), (True, 15)])
def test_invalid_trace(event):
    with pytest.raises(ValueError):
        shortlist([event])


def test_aggregate_gain_cannot_hide_short_history_regression():
    trace = [(1, 128), (1, 256), (1, 512)]
    result = shortlist(trace)
    tempting = replay(trace, (256, 512, 2048, 4096))
    assert (
        tempting["key_positions"] < result["candidate"]["key_positions"] < result["control"]["key_positions"]
    )
    assert tempting["expanded_steps"] == 1
    assert result["candidate"]["expanded_steps"] == 0
    assert replay(list(reversed(trace)), hold=True)["expanded_steps"] == 1


@pytest.mark.parametrize(
    "widths", [(128, 4096), (256, 128, 2048, 4096), (257, 2048, 4096), (128.0, 2048, 4096)]
)
def test_invalid_widths(widths):
    with pytest.raises(ValueError):
        replay([(1, 2)], widths)
