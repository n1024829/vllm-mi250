from types import SimpleNamespace as NS

import pytest

from vllm_cdna2.models.mistral5_nano import workloads as w


def test_workloads_are_bounded_and_distinct():
    cases = w.workloads(NS(encode=lambda text: [1, *text.encode()]))
    assert len(cases) == 8
    for name, n, k in [("boundary", 4088, 8), ("sustained", 3968, 128)]:
        ids, cap = cases[name]
        assert (len(ids), cap) == (n, k)
    assert len({tuple(ids) for ids, _ in cases.values()}) == 8


def test_first_token_excluded_from_decode():
    row = dict(tokens=[5, 6, 7], ttft=1, elapsed=1.5)
    sample = w.metrics([1, 4], row, 800, 1024)
    assert sample["decode_tps"] == 4 and sample["output_tps"] == 2
    with pytest.raises(ValueError):
        w.metrics([1], row, 0, 1024)


def test_device_timer_stops_before_decode_and_restores_forward():
    events = []
    cuda = NS(Event=lambda **kw: NS(record=lambda: events.append(1)))
    model = NS(forward=lambda **kw: 7)
    original = model.forward
    with w.prefill_events(model, NS(cuda=cuda), 6) as chunks:
        for n in (4, 2, 1):
            assert model.forward(positions=NS(numel=lambda: n)) == 7
    assert len(chunks) == 2 and len(events) == 4 and model.forward is original
    with pytest.raises(ValueError, match="Incomplete"):
        with w.prefill_events(model, NS(cuda=cuda), 4):
            pass


def test_immediate_eos_has_no_decode_interval():
    row = dict(tokens=[2], finish="stop", ttft=0.25, elapsed=0.25)
    sample = w.metrics([1, 4], row, 120, 2048)
    assert sample["decode_tps"] is None and sample["output_tps"] == 4
    with pytest.raises(ValueError):
        w.metrics([1, 4], row | dict(tokens=[42]), 120, 2048)


def test_immediate_stop_checks_one_pipelined_replay_without_crediting_it():
    row = dict(tokens=[2], finish="stop")
    w.warm_dispatch("route", row, (4, 0), (5, 0))
    for after in [(4, 0), (6, 0), (5, 1)]:
        with pytest.raises(ValueError):
            w.warm_dispatch("route", row, (4, 0), after)
    with pytest.raises(ValueError):
        w.warm_dispatch("route", row | dict(tokens=[5]), (4, 0), (5, 0))
    with pytest.raises(ValueError):
        w.warm_dispatch("code", dict(tokens=[7, 8]), (4, 0), (6, 0))
