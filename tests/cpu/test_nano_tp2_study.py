from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from scripts.nano_tp2_study import Study, count, verify


def test_single_rows_and_short_prefill_calls():
    assert count("overlap", 6, 8) == 28 * 7
    assert count("post", 6, 8) == 28 * 13
    for mode in ("overlap", "post"):
        assert count(mode, 1, 8) == 28 * 8
        assert count(mode, 26, 64) == 28 * 63
        assert count(mode, 63, 1) == 0
        valid = [(i, mode, 28 * 63) for i in (0, 1)]
        verify(valid[::-1], mode, 28 * 63)
        for invalid in [valid[:1], valid[:1] * 2, valid[:1] + [(1, mode, 28 * 62)]]:
            with pytest.raises(ValueError):
                verify(invalid, mode, 28 * 63)


def test_one_fork_per_layer_and_stream_lifetimes():
    history = []
    bank = SimpleNamespace(tp=2, row_w2=True, ordered=object(), serial_projections=True)

    def stream(name):
        return SimpleNamespace(name=name, wait_stream=lambda src: history.append((name, src.name)))

    def tensor(name):
        return SimpleNamespace(record_stream=lambda dst: history.append((name, dst.name)))

    main = stream("main")

    @contextmanager
    def switch(s):
        history.append(s.name)
        yield
        history.append(main.name)

    cuda = SimpleNamespace(
        Stream=lambda: stream("side"),
        current_stream=lambda: main,
        stream=switch,
        is_current_stream_capturing=lambda: False,
        synchronize=lambda: history.append("sync"),
    )
    study = Study(bank, "overlap", cuda)
    shortcut = tensor("shortcut")
    expert, ids = tensor("expert"), tensor("ids")

    def route(w, p, x, reduce):
        assert (w, p, x) == (bank, "p", shortcut)
        history.append("route")
        return expert, ids

    with pytest.raises(ValueError):
        study.join("p")
    study.fork(route, bank, "p", shortcut, None)
    with pytest.raises(ValueError):
        study.fork(route, bank, "q", shortcut, None)
    with pytest.raises(ValueError):
        study.join("q")
    history.append("shared")
    assert study.join("p") == (expert, ids)
    assert study.finish() == ("overlap", 1)
    assert history == [
        ("side", "main"),
        "side",
        ("shortcut", "side"),
        "route",
        "main",
        "shared",
        ("main", "side"),
        ("expert", "main"),
        ("ids", "main"),
        "sync",
    ]
    cuda.is_current_stream_capturing = lambda: True
    with pytest.raises(ValueError):
        study.fork(route, bank, "p", shortcut, None)
    for k, value in dict(tp=1, row_w2=False, ordered=None, serial_projections=False, tp2_study=study).items():
        with pytest.raises(ValueError):
            Study(SimpleNamespace(**{**vars(bank), k: value}), "overlap", cuda)


def test_study_cli_rejects_untraced_or_speculative_runs(monkeypatch):
    import sys

    from scripts import nano_tp2_eager

    for other in (
        [],
        ["--control", "output"],
        ["--holdout", "held"],
        ["--control", "output", "--holdout", "held", "--depth", "1"],
        ["--control", "output", "--holdout", "held", "--phases"],
    ):
        monkeypatch.setattr(sys, "argv", ["probe", "input", "digest", "--study", "post", *other])
        with pytest.raises(ValueError, match="Study requires"):
            nano_tp2_eager.main()


@pytest.mark.parametrize("consumed", [0, 1])
@pytest.mark.parametrize("mode", ["overlap", "post"])
def test_stop_counts_only_proven_eos(mode, consumed):
    from scripts.nano_tp2_study import verify_stop

    class Row(list):
        def detach(self):
            return self

        def clone(self):
            return Row(self)

        def tolist(self):
            return list(self)

    prompt = list(range(10, 35))
    pos = list(range(len(prompt)))
    target = SimpleNamespace(forward=lambda input_ids, positions: len(input_ids))
    original = target.forward
    bank = SimpleNamespace(tp=2, row_w2=True, ordered=object(), serial_projections=True, rank=1)

    def run(rows, calls):
        study = Study(bank, mode, SimpleNamespace(Stream=object))
        study.begin_stop(target)
        with pytest.raises(ValueError):
            study.begin_stop(target)
        for ids, positions in rows:
            assert target.forward(input_ids=Row(ids), positions=Row(positions)) == len(ids)
        study.count = calls
        try:
            result = study.end_stop(prompt)
        finally:
            assert target.forward is original
        assert study.count == 0
        return result

    base = [(prompt, pos)]
    eos = [([2], [len(pos)])]
    row = run(base + eos * consumed, 28 * consumed)
    assert verify_stop([row, (0, consumed)]) == consumed
    for invalid in [[row], [row, row], [row, (0, 1 - consumed)]]:
        with pytest.raises(ValueError):
            verify_stop(invalid)
    for history, calls in [
        ([], 0),
        (base, 28),
        (base + eos, 0),
        (base + eos * 2, 56),
        (base + [([3], [len(pos)])], 28),
        (base + [([2], [0])], 28),
        ([(prompt[1:], pos[1:])], 0),
        ([(prompt[::-1], pos)], 0),
    ]:
        with pytest.raises(ValueError):
            run(history, calls)
