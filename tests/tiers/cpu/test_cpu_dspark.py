"""Synthetic lifecycle and corruption checks. No vLLM, NumPy or model dependencies."""

from unittest.mock import patch

import pytest

from cdna2 import draft_evidence, serve
from cdna2.io import read, rows, save, save_rows
from scripts import cpu_dspark as cpu, dspark_pair as pair


def measured(out):
    return [r for r in cpu.audit(out) if r["phase"] == "measured-0"]


@pytest.mark.parametrize("mode", pair.MODES)
def test_control_and_chunked_on_the_same_target_outcomes(tmp_path, mode):
    control, chunked = tmp_path / "control", tmp_path / "chunked"
    with (patch("socket.socket", side_effect=AssertionError("Network")),
          patch("subprocess.Popen", side_effect=AssertionError("Subprocess")),
          patch.object(serve, "serving", side_effect=AssertionError("Server"))):
        cpu.observe(control, mode, "control")
        cpu.observe(chunked, mode, "chunked")
    passing = cpu.compare(control)
    assert passing["original_calls"] == passing["diagnostic_calls"] == "pass"
    assert all(e["requested"] == 7 and e["original"] == e["diagnostic"] for e in cpu.audit(control))

    checks = cpu.compare(chunked)
    assert "missing execution" in checks["original_calls"]["refused"]
    assert checks["diagnostic_calls"] == "pass"
    c = checks["original_delta"]
    assert c == checks["diagnostic_delta"] == passing["original_delta"]
    assert (c["steps"], c["proposed"], c["verified"], c["accepted"]) == (18, 126, 126, 109)
    assert [c[f"pos{i}"] for i in range(7)] == [16]*4 + [15]*3
    first = next(e for e in cpu.audit(chunked) if "refused" in e["original"])
    assert (first["phase"], first["width"], first["requested"]) == ("recovery", 512, 0)
    chunk, final, rejection, full, *rest, terminal = measured(chunked)
    assert [e["width"] for e in (chunk, final, rejection)] == [512, 512, 8]
    assert len({tuple(e["owners"]) for e in measured(chunked)}) == 1
    assert chunk["diagnostic"] == "context" and terminal["diagnostic"] == "terminal"
    for event in (chunk, terminal):
        assert "refused" in event["original"] and event["execution"] is None
        assert event["requested"] == 0 and event["callbacks"] == []
        assert event["context"] == [[0, event["width"]]]
    assert chunk["accepted"] == final["accepted"] == []
    assert terminal["incoming"] == 7 and terminal["accepted"] == [0]
    assert final["diagnostic"] == "prefill" and final["requested"] == 7
    assert rejection["accepted"] == [0] and full["accepted"] == [7]
    for event in (rejection, full, *rest):
        assert event["diagnostic"] == "serial" and event["execution"] == mode
        assert event["requested"] == 7 and event["callbacks"] == (
            ["generate"] if mode == "eager" else ["prepare", "replay"])


def test_zero_accepted_stays_distinct_from_zero_requested(tmp_path):
    out = tmp_path / "rejected"
    cpu.observe(out, "decode-graph", "rejected")
    checks = cpu.compare(out)
    assert "zero" in checks["original_delta"]["refused"]
    c = checks["diagnostic_delta"]
    assert (c["steps"], c["proposed"], c["verified"], c["accepted"]) == (2, 14, 14, 0)
    assert all(c[f"pos{i}"] == 0 for i in range(7))
    assert all(e["requested"] == 7 and e["execution"] == "decode-graph" for e in measured(out))


def test_staggered_eos_and_known_cap(tmp_path):
    out = tmp_path / "tails"
    cpu.observe(out, "eager", "tails")
    assert cpu.compare(out)["diagnostic_calls"] == "pass"
    prefill, both, eos, tail, last = measured(out)
    a, b = prefill["owners"]
    assert both["owners"] == eos["owners"] == [a, b]
    assert both["diagnostic"] == "batched" and both["accepted"] == [0, 7]
    assert eos["requested"] == 7 and eos["width"] == 16
    assert tail["owners"] == last["owners"] == [b]
    assert tail["requested"] == 7 and last["requested"] == 0
    requests = read(out / "synthetic.json")["requests"]
    assert (requests[a]["finish"], requests[a]["output"]) == ("stop", 4)
    assert (requests[b]["finish"], requests[b]["output"]) == ("length", 12)


def test_mixed_live_call_cannot_replace_full_width_verification(tmp_path):
    out = tmp_path / "mixed"
    cpu.observe(out, "decode-graph", "mixed")
    event = measured(out)[1]
    assert event["diagnostic"] == event["original"] == "mixed"
    assert event["requested"] == 7 and event["accepted"] == [0]
    assert cpu.compare(out)["diagnostic_calls"] == {"refused": "Missing live verification"}
    call = rows(out / "draft-calls.jsonl")[event["seq"]]
    with pytest.raises(ValueError, match="mixed"):
        pair.kind_of(dict(call, requested_steps=0, execution=None), "decode-graph")
    with pytest.raises(ValueError, match="execution"):
        pair.kind_of(dict(call, execution="eager"), "decode-graph")


@pytest.mark.parametrize("k", ["missing", None, True, False, 0.0, "0", 3, -1, 7])
def test_never_guess_zero_from_null(tmp_path, k):
    out = tmp_path / "chunked"
    cpu.observe(out, "eager", "chunked")
    calls = rows(out / "draft-calls.jsonl")
    row = next(c for c in calls if c["requested_steps"] == 0)
    if k == "missing":
        del row["requested_steps"]
    else:
        row["requested_steps"] = k
    save_rows(out / "draft-calls.jsonl", calls)
    with pytest.raises(ValueError):
        cpu.audit(out)
    assert "refused" in cpu.compare(out)["diagnostic_calls"]
    with pytest.raises(ValueError, match="missing execution"):
        draft_evidence.classify(cpu.original(row), "eager", 8)


@pytest.mark.parametrize("fault", [
    "fallback", "null", "order", "start", "worker", "query", "target", "phase", "recovery",
    "unexpected-callback", "marker", "missing-count",
])
def test_break_passing_stream(tmp_path, fault):
    out = tmp_path / "control"
    cpu.observe(out, "decode-graph", "control")
    calls = rows(out / "draft-calls.jsonl")
    if fault == "order":
        calls[-2], calls[-1] = calls[-1], calls[-2]
    elif fault == "missing-count":
        del calls[-1]["requested_steps"]
    elif fault == "recovery":
        calls = [dict(c, seq=i) for i, c in enumerate(c for c in calls if c["phase"] != "recovery")]
    else:
        calls[-1].update({
            "fallback": dict(execution="eager"), "null": dict(execution=None),
            "start": dict(start_id="previous"), "worker": dict(speculator="OtherSpeculator"),
            "query": dict(query_width=7), "target": dict(width=7, scheduled=[7], padded=7),
            "phase": dict(phase="warmup-1"), "unexpected-callback": dict(requested_steps=0),
            "marker": dict(observe_requested_steps=False),
        }[fault])
    save_rows(out / "draft-calls.jsonl", calls)
    checks = cpu.compare(out)
    assert "refused" in checks["diagnostic_calls"]
    if fault in ("unexpected-callback", "marker", "missing-count"):
        assert checks["original_calls"] == "pass"  # No requested K in the original.
    else:
        assert "refused" in checks["original_calls"]
    with pytest.raises(ValueError):
        cpu.audit(out)


@pytest.mark.parametrize("fault", ["owner", "order", "context", "gap", "replay", "counter", "position", "suffix"])
def test_supplementary_observations_are_required(tmp_path, fault):
    out = tmp_path / "tails"
    cpu.observe(out, "decode-graph", "tails")
    trace = read(out / "synthetic.json")
    event = trace["events"][-2]
    if fault == "owner":
        event["owners"] = trace["events"][-3]["owners"][:1]
    elif fault == "order":
        trace["events"][-3]["owners"].reverse()
    elif fault == "context":
        trace["events"][-1]["context"] = []
    elif fault == "gap":
        event["context"] = [[0, 3], [4, 8]]
    elif fault == "replay":
        event["callbacks"] = ["prepare"]
    elif fault == "counter":
        trace["snapshots"]["measured-0"]["verified"] -= 1
    elif fault == "position":
        del trace["snapshots"]["measured-0"]["pos6"]
    else:
        isolation = read(out / "isolation.json")
        isolation["suffix"]["token_ids"][0] += 1
        save(out / "isolation.json", isolation)
    save(out / "synthetic.json", trace)
    assert cpu.compare(out)["diagnostic_calls"] == "pass"
    with pytest.raises(ValueError):
        cpu.audit(out)


def test_false_terminal_borrows_another_owners_cap(tmp_path):
    out = tmp_path / "cap-first"
    cpu.observe(out, "eager", "cap-first")
    calls = rows(out / "draft-calls.jsonl")
    trace = read(out / "synthetic.json")
    last = trace["events"][-1]
    owner, = last["owners"]
    assert trace["requests"][owner]["finish"] == "stop"
    assert measured(out)[-1]["requested"] == 7
    # Another request reached its cap earlier. The existing phase total cannot bind it to this row.
    calls[-1].update(requested_steps=0, execution=None)
    last["callbacks"] = []
    save_rows(out / "draft-calls.jsonl", calls)
    save(out / "synthetic.json", trace)
    assert pair.kind_of(calls[-1], "eager") == "terminal"
    assert cpu.compare(out)["diagnostic_calls"] == "pass"
    with pytest.raises(ValueError, match="scheduler"):
        cpu.audit(out)


def test_two_chunks_look_identical_if_the_final_callback_goes_missing(tmp_path):
    out = tmp_path / "chunked"
    cpu.observe(out, "eager", "chunked")
    calls = rows(out / "draft-calls.jsonl")
    trace = read(out / "synthetic.json")
    first, final, *_ = [c for c in calls if c["phase"] == "measured-0"]
    assert first["requested_steps"] == 0 and final["requested_steps"] == 7
    final["execution"] = None
    assert cpu.original(first) == dict(cpu.original(final), seq=first["seq"])
    with pytest.raises(ValueError, match="missing execution"):
        pair.kind_of(final, "eager")
    # Even a successful context-only return would contradict this request's known progress.
    final["requested_steps"] = 0
    trace["events"][final["seq"]]["callbacks"] = []
    save_rows(out / "draft-calls.jsonl", calls)
    save(out / "synthetic.json", trace)
    assert cpu.compare(out)["diagnostic_calls"] == "pass"
    with pytest.raises(ValueError, match="scheduler"):
        cpu.audit(out)


def test_original_marker_smoke_can_fail_before_the_measured_request(tmp_path):
    passing = cpu.smoke_calls(tmp_path / "control", "control")
    assert list(passing["by_phase"]) == ["recovery", "measured-0"]
    assert passing["measured_serial"] == passing["steps"] == 18
    out = tmp_path / "chunked"
    assert "missing execution" in cpu.smoke_calls(out, "chunked")["refused"]
    calls = rows(out / "draft-calls.jsonl")
    assert all("requested_steps" not in c and "observe_requested_steps" not in c for c in calls)
    first = next(c for c in calls if c["execution"] is None)
    assert first["phase"] == "recovery" and first["scheduled"] == [512]
    assert [c["execution"] for c in calls if c["phase"] == "measured-0"][:3] == [None, "eager", "eager"]
