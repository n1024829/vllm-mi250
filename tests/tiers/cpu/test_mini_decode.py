"""CPU-only tests for the DSpark comparison contract."""
import inspect
import json
from unittest.mock import patch

import pytest

from cdna2.io import save
from scripts import mini_decode as study, mini_decode_dry as dry, mini_decode_fixed as fixed



@pytest.mark.parametrize("candidate", study.PAIRS)
@pytest.mark.parametrize("repeats", (3, 5))
def test_closed_comparison(candidate, repeats):
    records, sites = dry.example(candidate, repeats)
    result = study.compare(records, sites, candidate, repeats, synthetic=True)
    assert result["qualified"] is result["execution_authorized"] is False
    assert result["verified_jobs"] == 18 and not set(study.TIMINGS).intersection(result)
    assert len(dry.failures(records, sites, candidate, repeats)) == 16
    for kind in study.TIMINGS:
        a, b = study.PAIRS[candidate]
        assert [(r["arm"], r["index"]) for r in records if r["kind"] == kind] == [(a, 0), (b, 0), (b, 1), (a, 1)]


@pytest.mark.parametrize("fault", ("dispatch", "truncated", "overlap", "recovery", "target", "fallback", "steps"))
def test_synthetic_raw_failure(tmp_path, fault):
    with patch("subprocess.Popen", side_effect=AssertionError), patch("socket.socket", side_effect=AssertionError):
        with pytest.raises(ValueError):
            dry.simulate(tmp_path / "bad", "c2", "AB", 0, 1, fault)


def test_raw_proofs(tmp_path):
    r = dry.simulate(tmp_path / "only", "c2", "AB", 1, 1)
    assert r["synthetic"] and r["full_counts"]["16"] > 0
    assert len(r["batches"]) == 6 and len(r["outputs"]) == 12
    assert {v for b in r["batches"] for v in b["finish"]} == {"length", "stop"}


@pytest.mark.parametrize("arm", ("control", "A", "B", "AB"))
def test_exact_kernel_counts(arm):
    counts = fixed.expected_counts(arm, 2)
    events = [dict(cat="kernel", name=name+".kd", dur=1) for name, n in counts.items() for _ in range(n)]
    assert fixed.kernel_counts(events, arm, 2)[0] == counts
    with pytest.raises(ValueError, match="dispatch"):
        fixed.kernel_counts(events[1:], arm, 2)
    with pytest.raises(ValueError, match="dispatch"):
        fixed.kernel_counts(events + [dict(cat="kernel", name="_mini_activate", dur=1)], arm, 2)


def test_two_client_trace(tmp_path):
    events = [dict(cat="kernel", name=name, dur=1) for name, n in fixed.expected_counts("AB", 2).items()
              for _ in range(n)]
    events.extend([dict(cat="user_annotation", name="execute_context_0(0)_generation_2(16)", ph="X", ts=1, dur=10),
                   dict(cat="hip_runtime", name="hipGraphLaunch", ph="X", ts=2, dur=1)])
    calls = [dict(phase="measured-0", scheduled=[100, 100], draft_tokens=0),
             dict(phase="measured-0", scheduled=[8, 8], draft_tokens=14)]
    trace = tmp_path / "traces/decode_0.pt.trace.json"
    save(trace, dict(traceEvents=events))
    (tmp_path / study.dspark_proof.CALLS).write_text("".join(json.dumps(c)+"\n" for c in calls))
    assert study.application_trace(tmp_path, "AB")["width16"] == 1
    save(trace, dict(traceEvents=events[:-1]))
    with pytest.raises(ValueError, match="fallback"):
        study.application_trace(tmp_path, "AB")


def test_launch_guard(tmp_path):
    # The offline executable has no run/execute switch, shell or device driver.
    assert "mini_decode_device" not in inspect.getsource(dry)
    assert "subprocess.run" not in inspect.getsource(study)
    with patch("subprocess.run", side_effect=AssertionError):
        with pytest.raises(ValueError, match="hash"):
            save(tmp_path / "x", {})
            study.native_plan(tmp_path / "x", "site", "c1", 3)


def test_host_statistics_and_fixed_gate():
    records, _ = dry.example("A")
    stats = study.measurements(records)
    assert [stats[k]["pairs"] for k in study.TIMINGS] == [72, 36, 10]
    assert not stats["fixed"]["numeric_screen_only"]
    assert stats["c1"]["total"]["ci95"] == [1., 1.]
    assert stats["fixed"]["peak_ratio"] == 1
    assert stats["fixed"]["control"]["counters"]["steps"] == 400
    assert len(stats["c1"]["by_workload"]) == 12
    assert len(stats["c2"]["by_workload"]) == 6
    for start in records:
        if start["kind"] == "fixed" and start["arm"] == "A":
            for row in start["batches"]:
                row["metrics"]["decode_tps"] = 100.
    assert study.measurements(records)["fixed"]["numeric_screen_only"]
