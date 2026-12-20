"""Synthetic fixtures only. These never produce device evidence."""

from copy import deepcopy

import pytest

from tests.helpers.simulation import simulate
from vllm_cdna2.io import digest, read, rows, save, save_rows
from vllm_cdna2.models.inkling2_mini import draft_evidence
from vllm_cdna2.models.inkling2_mini import dspark_proof as proof


def fixture(d, asynchronous=True, late=False, mode="eager", timed=False):
    start = simulate(d, asynchronous=asynchronous, late_return=late)
    calls, workers, events = [rows(d / f) for f in (proof.CALLS, proof.WORKER, proof.SCHEDULE)]
    save(d / proof.MARKER, dict(version=2, start_id=start, smoke=not timed))
    for event in events:
        if event["returned"] and not calls[event["seq"] + 1]["draft_tokens"]:
            for slot in event["slots"]:
                slot.update(proposed=None, verified=None)
    for call, worker in zip(calls, workers, strict=True):
        worker.update(replays=0, graph_reqs=0)
        if mode == "decode-graph" and worker["requested_steps"] and call["phase"] != "startup":
            total, n = call["width"], call["num_reqs"]
            worker.update(
                execution=mode,
                generations=0,
                replays=1,
                graph_reqs=n,
                storage=[[8 * n, total]] if total > 8 * n else [],
            )
            call.update(execution=mode)
    if timed:
        phases = [f"warmup-{i}" for i in range(3, 0, -1)] + [f"measured-{i}" for i in range(5)]
        save(d / proof.PHASE, dict(start_id=start, phase=phases[-1]))
        save(d / proof.LIFETIME, dict(speculator=proof.SPECULATOR, modes=[mode], width=8))
        save(d / proof.COUNTERS, {k: v * 5 for k, v in read(d / proof.COUNTERS).items()})
        width = sum(x["phase"] == "measured-0" for x in calls)
        for records in (calls, workers, events):
            group = records[-width * (2 if records is events else 1) :]
            del records[-len(group) :]
            for index, phase in enumerate(phases):
                for row in deepcopy(group):
                    row.update(seq=row["seq"] + index * width, phase=phase)
                    for slot in row.get("slots", ()):
                        slot.update(owner_sha256=digest([phase, slot["owner_sha256"]]))
                    records.append(row)
    save_rows(d / proof.CALLS, calls)
    save_rows(d / proof.WORKER, workers)
    save_rows(d / proof.SCHEDULE, events)
    blocks, warmups = (5, 3) if timed else (1, 0)
    return d, start, mode, blocks, warmups, read(d / proof.COUNTERS)["steps"], 8


@pytest.mark.parametrize("asynchronous,late", [(False, False), (True, False), (True, True)])
def test_proves_context_and_terminal_without_mutating_legacy_verifier(tmp_path, asynchronous, late):
    d = tmp_path / "raw"
    args = fixture(d, asynchronous, late)
    with pytest.raises(ValueError, match="missing execution"):
        draft_evidence.verify_calls(*args)
    result = proof.verify_calls(*args)
    assert result["version"] == 2
    assert result["legacy_refusals"] == [c["seq"] for c in rows(d / proof.CALLS) if not c["execution"]]
    assert result["by_phase"]["measured-0"]["context"] == 1
    assert result["measured_serial"] == 18
    assert result["measured_terminal"] == int(not late)
    assert result["retired_slots"] == int(late)
    assert proof.verify_calls(*args) == result
    save(d / proof.COUNTERS, dict(read(d / proof.COUNTERS), decode_sum=2))
    assert proof.verify_calls(*args)["proof_sha256"] != result["proof_sha256"]


@pytest.mark.parametrize("mode", ["eager", "decode-graph"])
def test_timed_phases(tmp_path, mode):
    args = fixture(tmp_path / "raw", mode=mode, timed=True)
    result = proof.verify_calls(*args)
    assert result["lifetime_modes"] == [mode]
    assert result["measured_serial"] == 90 and result["steps"] == 95
    assert result["by_phase"]["recovery"]["mixed/" + mode] > 0


def test_forged_context_on_final_prefill(tmp_path):
    d = tmp_path / "raw"
    args = fixture(d)
    calls, workers, events = [rows(d / file) for file in (proof.CALLS, proof.WORKER, proof.SCHEDULE)]
    worker = [w for w in workers if w["phase"] == "measured-0"][1]
    worker.update(execution=None, generations=0, requested_steps=0)
    calls[worker["seq"]].update(execution=None)
    issue = [s for s in events if not s["returned"] and s["phase"] == "measured-0"][1]
    issue.update(skip_drafts=True)
    issue["slots"][0].update(unused=True, intermediate=True)
    save_rows(d / proof.CALLS, calls)
    save_rows(d / proof.WORKER, workers)
    save_rows(d / proof.SCHEDULE, events)
    with pytest.raises(ValueError, match="eligibility"):
        proof.verify_calls(*args)


def test_late_worker_cannot_cross_phase_boundary(tmp_path):
    d = tmp_path / "raw"
    args = fixture(d)
    for file in (proof.CALLS, proof.WORKER):
        records = rows(d / file)
        last = [r for r in records if r["phase"] == "recovery"][-1]
        last.update(phase="measured-0")
        save_rows(d / file, records)
    with pytest.raises(ValueError, match="phase"):
        proof.verify_calls(*args)


def test_mixed_prefill_proposal_is_unverified(tmp_path):
    d = tmp_path / "raw"
    args = fixture(d)
    events = rows(d / proof.SCHEDULE)
    mixed = next(
        e
        for e in events
        if e["returned"] and len(e["slots"]) == 2 and [s["verified"] for s in e["slots"]] == [7, 0]
    )
    mixed["slots"][1].update(proposed=7)
    save_rows(d / proof.SCHEDULE, events)
    proof.verify_calls(*args)
    mixed["slots"][1].update(verified=7)
    save_rows(d / proof.SCHEDULE, events)
    with pytest.raises(ValueError, match="mixed verification"):
        proof.verify_calls(*args)


def test_no_synthetic_startup_or_missing_retired_callback(tmp_path):
    d = tmp_path / "raw"
    args = fixture(d, late=True)
    for file in (proof.CALLS, proof.WORKER):
        records = rows(d / file)
        assert records.pop(0)["phase"] == "startup"
        save_rows(d / file, [dict(row, seq=i) for i, row in enumerate(records)])
    assert proof.verify_calls(*args)["by_phase"]["measured-0"]["retired/context"] == 1
    # A scheduler submission and prior length exit cannot replace missing
    # worker and return evidence, even if measured counters are unchanged.
    for file in (proof.CALLS, proof.WORKER, proof.SCHEDULE):
        save_rows(d / file, rows(d / file)[:-1])
    with pytest.raises(ValueError, match="orphan"):
        proof.verify_calls(*args)


def test_legacy_and_stale_markers_refused(tmp_path):
    d = tmp_path / "raw"
    args = fixture(d)
    for override in (dict(version=1), dict(start_id="old"), dict(smoke=False), dict(extra=True)):
        save(d / proof.MARKER, dict(dict(version=2, start_id=args[1], smoke=True), **override))
        with pytest.raises(ValueError, match="marker"):
            proof.verify_calls(*args)


@pytest.mark.parametrize(
    "file,change",
    [
        (proof.WORKER, lambda w: w[4].update(requested_steps=False)),
        (proof.WORKER, lambda w: w[4].pop("requested_steps")),
        (proof.WORKER, lambda w: w[4].update(storage=[])),
        (proof.WORKER, lambda w: w[4].update(generations=1)),
        (proof.WORKER, lambda w: w[-2].update(generations=0)),
        (proof.WORKER, lambda w: w[-2].update(execution=None)),
        (proof.WORKER, lambda w: w[-2].pop("replays")),
        (proof.WORKER, lambda w: w[-1]["slots"][0].update(owner_sha256="0" * 64)),
        (proof.WORKER, lambda w: w[-1]["slots"][0].update(slot=13)),
        (proof.WORKER, lambda w: next(r for r in w if len(r["slots"]) == 2)["slots"].reverse()),
        (proof.WORKER, lambda w: w.pop()),
        (proof.WORKER, lambda w: w.insert(2, w[2])),
        (proof.SCHEDULE, lambda s: s.pop()),
        (proof.SCHEDULE, lambda s: s.insert(2, s.pop(3))),
        (proof.SCHEDULE, lambda s: s[0].update(preempted=True)),
        (proof.SCHEDULE, lambda s: s[1].update(start_sha256="0" * 64)),
        (proof.SCHEDULE, lambda s: s[-3]["slots"][0].update(minimum=0)),
        (proof.SCHEDULE, lambda s: s[-3]["slots"][0].update(placeholders=1)),
        (proof.SCHEDULE, lambda s: s[-3]["slots"][0].update(cap_guaranteed=False)),
        (proof.SCHEDULE, lambda s: s[-2]["slots"][0].update(computed=0)),
        (proof.SCHEDULE, lambda s: s[-1]["slots"][0].update(output_tokens=129)),
        (proof.SCHEDULE, lambda s: s[-1]["slots"][0].update(sampled=0)),
        (proof.SCHEDULE, lambda s: s[-1]["slots"][0].update(verified=0)),
        (proof.SCHEDULE, lambda s: s[-1]["slots"][0].update(finish=None)),
        (proof.SCHEDULE, lambda s: s[-1]["slots"][0].update(retired=True)),
        (proof.CALLS, lambda c: c[0].update(start_id="stale")),
        (proof.CALLS, lambda c: c[4].update(execution="eager")),
        (proof.CALLS, lambda c: c[4].update(observe_requested_steps=True)),
        (proof.CALLS, lambda c: c[-2].update(decode_graph_eligible=False)),
        (proof.CALLS, lambda c: c[-1].update(draft_tokens=0)),
        (proof.CALLS, lambda c: c.pop(1)),
    ],
)
def test_corrupt_proof(tmp_path, file, change):
    d = tmp_path / "raw"
    args = fixture(d)
    records = rows(d / file)
    change(records)
    save_rows(d / file, records)
    with pytest.raises(ValueError):
        proof.verify_calls(*args)


@pytest.mark.parametrize(
    "field", ["steps", "accepted", "proposed", "verified", "pos1", "pos6", "decode_count"]
)
def test_unmatched_counters(tmp_path, field):
    d = tmp_path / "raw"
    args = fixture(d)
    data = read(d / proof.COUNTERS)
    data[field] += 1
    save(d / proof.COUNTERS, data)
    with pytest.raises(ValueError, match="counter"):
        proof.verify_calls(*args)


@pytest.mark.parametrize("change", ["lost", "fallback", "wrong-size", "wrong-span"])
def test_mixed_graph_needs_successful_live_replay(tmp_path, change):
    d = tmp_path / "raw"
    args = fixture(d, mode="decode-graph", timed=True)
    workers, calls = rows(d / proof.WORKER), rows(d / proof.CALLS)
    c = next(c for c in calls if c["has_prefill"] and c["draft_tokens"])
    w = workers[c["seq"]]
    if change == "lost":
        w.update(replays=0)
    if change == "wrong-size":
        w.update(graph_reqs=1)
    if change == "wrong-span":
        w.update(storage=[])
    if change == "fallback":
        w.update(replays=0, graph_reqs=0, generations=1, execution="eager", storage=[[0, c["width"]]])
        c.update(execution="eager")
    save_rows(d / proof.CALLS, calls)
    save_rows(d / proof.WORKER, workers)
    with pytest.raises(ValueError):
        proof.verify_calls(*args)
