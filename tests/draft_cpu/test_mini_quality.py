import json
import sys
from dataclasses import replace

import numpy as np
import pytest

from scripts.mini_quality import SLICES, compare, evaluate, main, seed_range
from scripts.mini_quality_controls import make_pair, run


@pytest.mark.parametrize("fault,index", [("split", 1), ("tile", 16), ("history", 5), ("stale", 0)])
def test_detect_and_restore(fault, index):
    failed = run(fault)
    restored = run()
    for name in SLICES:
        assert failed[name]["diagnostic"] == "fail"
        assert "strict teacher" in failed[name]["failures"]
        if fault == "tile":
            assert "bad_mask" in failed[name]["failures"]
        if fault == "stale":
            assert {"stale", "recovery"} <= set(failed[name]["failures"])
        assert failed[name]["first"]["first_logit"] == index
        assert restored[name]["diagnostic"] == "pass"
        assert restored[name]["positions"] == 1024
        assert restored[name]["max_gap"] == 0
        assert restored[name]["first"] is None
    if fault == "stale":
        assert failed["retrieval"]["first"]["first_token"] == 0
        assert failed["warm"]["recovery"] == 32


def test_reject_incomplete_reused_or_unstable_controls():
    name = "edit"
    c = [make_pair(name, i) for i in seed_range(name, True)]
    h = [make_pair(name, i) for i in seed_range(name, False)]
    for a, b in (
        (None, h),
        (c, h[:-1]),
        (c, h + h),
        (c, c + h),
        (c[1:], h),
        ([replace(c[0], stale=True), *c[1:]], h),
    ):
        assert evaluate(name, a, b)["diagnostic"] == "inconclusive"


def test_full_distribution_tie_breaking_and_stops():
    pair = make_pair("code", 21000)
    p = np.array([[5, 1, 1, 1, 1, 1], [0, 0, 0, 0, 0, 0]], dtype=float)
    q = p.copy()
    q[:, 5] += [6, 0.01]
    result = compare(replace(pair, teacher=p, candidate=q, chosen=np.array([1, 1]), generated=(1,)))
    assert result["flips"] == 2 and result["high"] == 1
    assert result["stop"] and result["answer"] and result["recovery"]
    assert np.allclose(result["top5_loss"], 0.2)
    assert (result["kl"] > 0).all()
    assert np.isclose(result["delta"][1], np.log((5 + np.exp(0.01)) / 6))


def test_reject_nonfinite_and_invalid_indices():
    pair = make_pair("warm", 61000)
    with pytest.raises(ValueError):
        compare(replace(pair, chosen=pair.chosen - 30))
    pair.candidate[0, 0] = np.nan
    with pytest.raises(ValueError):
        compare(pair)


def test_metrics_are_independent_of_strict_gap_and_stage():
    c = [make_pair("prose", i) for i in seed_range("prose", True)]
    h = [make_pair("prose", i) for i in seed_range("prose", False)]

    def evaluate_shift(p, q, n=32):
        a = np.tile(np.array(p, dtype=float), (32, 1))
        b = a.copy()
        b[:n] = q
        hold = [replace(t, teacher=a, candidate=b, chosen=np.full(32, 1)) for t in h]
        return evaluate("prose", c, hold)["failures"]

    p = [3, 2, 1, 0, -1, -2]
    assert evaluate_shift(p, [3, 2, 0, 1, -1, -2]) == ["kl"]
    assert evaluate_shift(p, [3, 1.997, 1, 0, -1, -2]) == ["ppl_increase"]
    assert evaluate_shift(p, [3, 1.99, 1, 0, -1, -2], 1) == ["p99"]
    assert evaluate_shift([3, 2, 1, 0, -1, -1.0001], [3, 2, 1, 0, -1.0001, -1]) == ["top5_loss"]
    assert evaluate_shift([2.0001, 2, 1, 0, -1, -2], [2, 2.0001, 1, 0, -1, -2]) == ["strict teacher"]
    assert evaluate("prose", c, [replace(h[0], first_stage="lag"), *h[1:]])["failures"] == [
        "unexplained stage"
    ]


def test_cli_trace_exit_status(monkeypatch, tmp_path, capsys):
    prompt = list(range(2, 130))
    record = dict(
        generated=dict(token_ids=[7] * 16, logprobs=[0] * 16, prompt_token_ids=prompt),
        stream=dict(status="pass", output_token_ids=[7] * 16, prompt_token_ids=prompt),
        checks=[
            dict(position=i, token=7, teacher_top=7, decode_logprob=0, teacher_logprob=0, difference=0)
            for i in range(1, 17)
        ],
    )
    path = tmp_path / "trace.json"
    path.write_text(json.dumps(record))
    monkeypatch.setattr(sys, "argv", ["mini_quality", "--trace", str(path)])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["qualification"] == "inconclusive" and not report["failed_trace_decisions"]
    record["checks"][1].update(teacher_logprob=-0.02, difference=0.02)
    path.write_text(json.dumps(record))
    with pytest.raises(SystemExit, match="1"):
        main()
    assert json.loads(capsys.readouterr().out)["failed_trace_decisions"] == [2]
    record["checks"].pop()
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Incomplete"):
        main()
    monkeypatch.setattr(sys, "argv", ["mini_quality", "--fault", "history"])
    with pytest.raises(SystemExit, match="1"):
        main()
    assert json.loads(capsys.readouterr().out)["fault"] == "history"
