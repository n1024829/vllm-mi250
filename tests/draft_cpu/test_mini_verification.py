import random
from dataclasses import replace

import pytest

from scripts.mini_verification import (
    Trace,
    choose,
    commit,
    compare,
    fixture,
    sample_step,
    sampling_control,
    verify,
    walk,
)


@pytest.mark.parametrize("k", [4, 7])
def test_all_rejections_bonus_and_natural_stop(k):
    ids = tuple(range(1, 10))
    for n in range(k + 1):
        t = Trace(1, ids, (ids[:n] + (42,) * (7 - n),), "length")
        assert verify(t, 0, k) == (ids[: n + 1], n, None if n == k else n + 1)
    eos = Trace(1, (3, 0), ((3, 0, 4, 5, 6, 7, 8),), "eos")
    assert verify(eos, 0, k) == ((3, 0), 2, None)
    with pytest.raises(ValueError):
        verify(replace(eos, chains=((3, 0),)), 0, k)


def test_cohorts_match_ids_and_stops_charge_all_draft_work():
    traces = [fixture(i, i % 2 == 0) for i in range(8)]
    for clients in (1, 2, 4):
        control = walk(traces, clients, "seven", 3584)
        trim = walk(traces, clients, "trim4", 3584)
        recent = walk(traces, clients, "recent", 262144)
        for arm in (control, trim, recent):
            assert arm["emitted"] == sum(len(t.target) for t in traces)
            assert arm["eos"] == arm["length"] == 4
            assert arm["waste"] == arm["rows"] - arm["emitted"]
            assert arm["draft"] == arm["rounds"] * 7
            assert sum(arm["rejection_positions"].values()) == arm["recoveries"]
        assert trim["rows"] == trim["rounds"] * 5
        assert recent["kv_read_bytes"] > control["kv_read_bytes"]
        assert compare(control, trim, clients, 0.25, pad=True) > 0
        if clients == 1:
            assert recent["rows"] == control["rows"]
        else:
            assert recent["trimmed"] > 0
    with pytest.raises(ValueError):
        walk([replace(traces[0], stop="length")], 1, "seven", 3584)
    with pytest.raises(ValueError):
        walk([traces[0]] * 2, 2, "seven", 3584)
    assert choose("recent", 2, 1) == 7 and choose("recent", 2, 2) == 4
    with pytest.raises(ValueError):
        choose("direct4", 1, 0)


def test_probabilistic_residual_and_seed():
    stats = sampling_control()
    assert stats == sampling_control()
    assert stats["frequency"] == pytest.approx([0.1, 0.2, 0.7], abs=0.01)
    assert stats["acceptance"] == pytest.approx(0.4, abs=0.01)
    with pytest.raises(ValueError):
        sample_step([1, 0], [0.1, -0.1], random.Random(0))


def test_seeded_rejection_restores_prefix_before_correction_and_reuse():
    state = [1, [5, 6]]
    rng = random.Random(181218)
    token, ok = sample_step([0, 1], [1, 0], rng)
    assert not ok
    commit(state, 1, [5, 6], [0] * 7, 0, token)
    assert state == [1, [5, 6, 1]]
    proposals = [sample_step([1, 0], [1, 0], rng) for _ in range(7)]
    assert all(ok for _, ok in proposals)
    commit(state, 1, [5, 6, 1], [t for t, _ in proposals], 7, 2)
    expected = [5, 6, 1] + [0] * 7 + [2]
    assert state == [1, expected]
    commit(state, 1, expected, [3] * 7, 2, None)
    assert state == [None, []]
    state[:] = [2, [4]]
    with pytest.raises(ValueError, match="stale"):
        commit(state, 1, [4], [9] * 7, 1, 2)
    commit(state, 2, [4], [5] * 7, 1, 6)
    assert state == [2, [4, 5, 6]]
