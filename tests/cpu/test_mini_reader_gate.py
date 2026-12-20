import subprocess

import pytest

from tests.helpers import mini_reader_gate as gate
from vllm_cdna2.io import read, save

SITES = dict(original="base", q8local="new")


def evidence():
    return dict(
        sites=SITES,
        device="gfx90a",
        complete=True,
        replays=gate.REPLAYS,
        cases={k: list(map(list, v)) for k, v in gate.CHECKS.items()},
        exact={k: True for k in gate.CHECKS},
        timings={k: [dict(original=10.0, q8local=9.0) for _ in range(12)] for k in gate.TIMED},
    )


@pytest.mark.parametrize("key", gate.TIMED)
def test_balanced_timings(key):
    report = evidence()
    pairs = report["timings"][key]
    for p in pairs:
        p["q8local"] = 9.51
    assert gate.decide(report, SITES)["reason"] == "speed"
    for i, p in enumerate(pairs):
        p["q8local"] = 9.5 if i < 9 else 10.1
    assert gate.decide(report, SITES)["selected"] == "q8local"
    pairs[0]["q8local"] = 10.0
    assert gate.decide(report, SITES)["reason"] == "speed"
    for bad in (0, -1, float("nan"), float("inf"), True):
        pairs[0]["original"] = bad
        with pytest.raises(ValueError):
            gate.decide(report, SITES)


@pytest.mark.parametrize(
    "fault,reason",
    [
        (None, "passed"),
        ("mismatch", "accuracy"),
        ("slow", "speed"),
        ("timeout", "probe_error"),
        ("partial", "probe_error"),
        ("hash", "probe_error"),
        ("wrong_case", "probe_error"),
    ],
)
def test_preflight(tmp_path, monkeypatch, fault, reason):
    report = evidence()
    if fault == "mismatch":
        report["exact"]["late"] = False
    elif fault == "slow":
        report["timings"]["burst"] = [dict(original=8.0, q8local=10.0)] * 12
    elif fault == "partial":
        report["timings"]["solo"].pop()
    elif fault == "wrong_case":
        report["cases"]["burst"] = [[32, 8], [32, 8]]

    def child(cmd, **kw):
        assert cmd[-2:] == ["scripts.mini_reader_gate", "--device"] and kw["check"] and kw["timeout"] == 300
        if fault == "timeout":
            raise subprocess.TimeoutExpired(cmd, 300)
        save(tmp_path / "reader.json", report)

    monkeypatch.setattr(gate.subprocess, "run", child)
    monkeypatch.setattr(gate, "site_hash", lambda p: "base" if p.name == "site" or fault == "hash" else "new")
    assert gate.select(tmp_path, tmp_path, {})["reason"] == "disabled"
    result = gate.select(tmp_path, tmp_path, dict(reader_sites=SITES, site="base"))
    assert result == read(tmp_path / "selection.json")
    assert result["reason"] == reason
    assert result["selected"] == ("q8local" if fault is None else "original")
