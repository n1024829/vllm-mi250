import pytest

from scripts import mini_fusion as study


def results():
    return [
        dict(
            clients=n,
            phase=f"{n}-{i}",
            seed=7,
            aggregate_tps=20,
            history={"a": [7, 3]},
            requests=[
                dict(prompt=j, output="ok", tokens=32, finish="length", ttft=0.25, elapsed=1.5, decode_tps=25)
                for j in range(n)
            ],
        )
        for n in (1, 2, 4)
        for i in range(24 // n)
    ]


def test_c4_history_variation_is_recorded_without_withholding_timing():
    a, b = results(), results()
    b[-1]["history"] = {"a": [7, 4]}
    report = study.compare(a, b)
    assert report["1"]["fusion"]["ttft_s"]["n"] == 24
    assert report["2"]["control"]["aggregate_tps"]["n"] == 12
    assert report["4"]["unmatched"] == ["4-5"]
    assert report["4"]["matched_groups"] == 5
    assert report["4"]["control"]["aggregate_tps"]["n"] == 6
    assert report["4"]["fusion"]["aggregate_tps"]["n"] == 6
    assert study.assess(report)["blocking"] == []
    assert study.assess(report)["history_variation"] == {"4": ["4-5"]}


def test_c1_history_mismatch_withholds_and_blocks():
    a, b = results(), results()
    b[0]["history"] = {"a": [7, 4]}
    report = study.compare(a, b)
    assert report["1"]["unmatched"] == ["1-0"]
    assert report["1"]["withheld"] is True
    assert "control" not in report["1"] and "fusion" not in report["1"]
    assessed = study.assess(report)
    assert not assessed["candidate"]
    assert "C1: unmatched verifier work" in assessed["blocking"]


def test_wrong_stop_or_missing_group_fails():
    a, b = results(), results()
    with pytest.raises(ValueError):
        study.compare(a, b[:-1])
    b[0]["requests"][0]["finish"] = "stop"
    with pytest.raises(ValueError, match="drift"):
        study.compare(a, b)


def test_requires_actual_prepare_kernel(tmp_path, monkeypatch):
    monkeypatch.setattr(study.live, "cohort", lambda *a, **kw: (None, {"requests": []}))
    monkeypatch.setattr(study.serve, "call", lambda *a, **kw: None)
    study.save(
        tmp_path / "traces/fusion_0.pt.trace.json", {"traceEvents": [dict(cat="kernel", dur=1, name="other")]}
    )
    with pytest.raises(ValueError, match="kernel"):
        study.trace(tmp_path, "start", "A")


def test_assessment_requires_improvement_without_regressions():
    report = {
        "1": {
            "unmatched": [],
            "control": {"ttft_s": {"median": 1.0}, "decode_tps": {"median": 20}},
            "fusion": {"ttft_s": {"median": 1.0}, "decode_tps": {"median": 21}},
        },
        "2": {
            "unmatched": [],
            "control": {"ttft_s": {"median": 1.0}, "aggregate_tps": {"median": 30}},
            "fusion": {"ttft_s": {"median": 1.0}, "aggregate_tps": {"median": 30}},
        },
        "4": {
            "unmatched": [],
            "control": {"ttft_s": {"median": 1.0}, "aggregate_tps": {"median": 40}},
            "fusion": {"ttft_s": {"median": 1.0}, "aggregate_tps": {"median": 40}},
        },
    }
    assert study.assess(report)["candidate"]
    report["4"]["fusion"]["aggregate_tps"]["median"] = 39
    assert study.assess(report)["blocking"]
    report["4"]["fusion"]["aggregate_tps"]["median"] = 40
    report["1"]["fusion"]["decode_tps"]["median"] = 20
    assert not study.assess(report)["candidate"]
