"""Host-only DSpark observations, including scheduling ahead of completion."""

import os
from pathlib import Path
import runpy
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from cdna2 import draft_evidence, dspark_observe as obs
from cdna2.io import rows, save, save_rows
from scripts import cpu_dspark as cpu


def simulate(out, asynchronous=False, backend=None, late_return=False):
    """Stock recorder, smoke observer, scripted scheduler and model returns."""
    factory, predicate, array = backend or (cpu.MiniDSparkSpeculator, cpu.unused, list)
    worker = factory("eager")
    worker.context, worker.callbacks = [], []
    start = "private-start"
    out.mkdir(parents=True)
    obs.arm(out, start)
    obs.observe_worker(worker, out)
    save(out / "dispatch.json", dict(start_id=start))

    class Scheduler:
        requests = {}

        def _min_in_flight_output_tokens(self, req):
            return max(1, req.num_output_placeholder_steps)

        def _drafts_unused(self, req, computed, width):
            return predicate(req, computed, width) or (
                req.num_output_tokens + req.num_output_placeholder_steps + 1 >= req.max_tokens
            )

        def _update_after_schedule(self, step):
            for name, width in step.num_scheduled_tokens.items():
                r = self.requests[name]
                r.num_computed_tokens += width
                if asynchronous and r.num_computed_tokens >= r.num_tokens + r.num_output_placeholders:
                    r.num_output_placeholder_steps += 1
                    r.num_output_placeholders += len(step.scheduled_spec_decode_tokens.get(name, ())) + 1

        def update_from_output(self, step, output):
            for name, ids in zip(output.req_ids, output.sampled_token_ids, strict=True):
                if not ids or self.requests[name].is_finished():
                    continue
                r = self.requests[name]
                capacity = 1 + len(step.scheduled_spec_decode_tokens.get(name, ()))
                if asynchronous:
                    r.num_output_placeholder_steps -= 1
                    r.num_output_placeholders -= capacity
                del ids[r.max_tokens - r.num_output_tokens:]
                r.num_computed_tokens -= capacity - len(ids)
                r.num_output_tokens += len(ids)
                r.num_tokens += len(ids)
            return "unchanged"

    scheduler = Scheduler()
    obs._instrument_scheduler(Scheduler, out, start)
    specs = {}
    pending = []

    def admit(name):
        r = NS(num_tokens=specs[name]["prompt"], num_prompt_tokens=specs[name]["prompt"],
               max_tokens=specs[name]["cap"], num_output_tokens=0, num_computed_tokens=0,
               num_output_placeholders=0, num_output_placeholder_steps=0)
        r.is_finished = lambda: r.num_output_tokens == r.max_tokens
        r.get_finished_reason = lambda: "length" if r.is_finished() else None
        scheduler.requests[name] = r

    def finish():
        assert scheduler.update_from_output(*pending.pop(0)) == "unchanged"

    def visit(group, phase):
        draft_evidence.mark(out, start, phase)
        for slots in cpu.schedule(group, phase, specs, cpu.unused):
            names = [s["owner"] for s in slots]
            new = [n for n in names if n not in scheduler.requests]
            for name in new:
                admit(name)
            sizes = [s["width"] for s in slots]
            reqs = [scheduler.requests[n] for n in names]
            prefill = [s["accepted"] is None for s in slots]
            incoming = [0 if flag else 7 for flag in prefill]
            computed = [r.num_computed_tokens for r in reqs]
            skip = all(scheduler._drafts_unused(r, r.num_computed_tokens, s["width"])
                       for r, s in zip(reqs, slots, strict=True))
            step = NS(num_scheduled_tokens=dict(zip(names, sizes, strict=True)), preempted_req_ids=set(),
                      scheduled_spec_decode_tokens={n: [0]*7 for n, k in zip(names, incoming, strict=True) if k},
                      scheduled_new_reqs=[NS(req_id=n) for n in new], skip_drafts=skip,
                      num_spec_tokens_to_schedule=7)
            batch = NS(req_ids=names, num_reqs=len(names), idx_mapping_np=[int(n[1:]) for n in names],
                       num_scheduled_tokens=sizes, num_tokens=sum(sizes), num_tokens_after_padding=sum(sizes),
                       num_computed_tokens_np=computed, prefill_len_np=[r.num_prompt_tokens for r in reqs],
                       num_draft_tokens=sum(incoming), num_draft_tokens_per_req=incoming if any(incoming) else None,
                       is_prefilling_np=prefill, has_prefill=any(prefill), query_start_loc=None,
                       decode_graph_eligible=cpu.graph_eligible(prefill, slots),
                       seq_lens_cpu_upper_bound=array([n + size for n, size in zip(computed, sizes, strict=True)]))
            if phase != "startup":
                scheduler._update_after_schedule(step)
            worker.propose(batch, *([None]*10), num_speculative_tokens=0 if skip else 7)
            if phase == "startup":
                break  # Worker-generated boot warmup, no scheduler callback.
            output = NS(req_ids=names, sampled_token_ids=[[42]*s["emitted"] for s in slots],
                        num_drafted_tokens_per_req=incoming, num_verified_tokens_per_req=incoming)
            if late_return and phase == "measured-0" and skip and any(incoming):
                # The outstanding verification accepts all seven. Only two fit,
                # so even the already-issued final verification returns too late.
                pending[0][1].sampled_token_ids = [[42]*8]
            pending.append((step, output))
            if len(pending) > int(asynchronous):
                finish()
        while pending:
            finish()

    with patch.dict(os.environ, CDNA2_EVIDENCE_DIR=str(out)):
        a, b = (cpu.Request(length, 16, (7, 6)) for length in (65, 1025))
        visit([a], "startup")
        for group in ([a], [b], [a, b], [b, a], [a], [cpu.Request(72, 9, (7,))]):
            visit(group, "recovery")
        measured = cpu.Request(1024, 128, (0,) + (7,)*15 + (3, 0, 0))
        visit([measured], "measured-0")
        if late_return:
            measured = cpu.Request(1024, 128, measured.accepts[:-2] + (7,))
        save(out / "counters.json", cpu.counters([measured]))
    return start


@pytest.mark.parametrize("asynchronous", [False, True])
def test_observations_cannot_admit_smoke(tmp_path, asynchronous):
    raw, safe = tmp_path / "raw", tmp_path / "safe"
    start = simulate(raw, asynchronous)
    actual = cpu.inspect_smoke(raw)
    assert actual["diagnostic"] and actual["startup_calls"] == 1
    assert actual["fixed_null_refusals"][0] == 4
    assert [s["requested_steps"] for s in actual["recovery_b_witness"]] == [0, 0, 7]
    assert [s["requested_steps"] for s in actual["serial_witness"]] == [0, 7, 7]
    assert actual["steps"] == 19 and actual["accepted"] == 108
    calls = rows(raw / "draft-calls.jsonl")
    assert all("requested_steps" not in row for row in calls)
    assert calls[-1]["draft_tokens"] == 7 and calls[-1]["execution"] is None
    assert rows(raw / obs.SCHEDULE)[-2]["returned"] is asynchronous
    with pytest.raises(ValueError, match="missing execution"):
        draft_evidence.verify_calls(raw, start, "eager", 1, 0, 19, 8)
    with patch.dict("sys.modules", gates=NS(PLAN={"jobs": []}, S=tmp_path, need=None)):
        exporter = runpy.run_path(str(Path(cpu.__file__).parent / "mi210/exporter.py"))
    safe.mkdir()
    for file in (obs.SCHEDULE, obs.WORKER, "draft-calls.jsonl", "counters.json"):
        assert file in exporter["FILES"]
        if file in (obs.SCHEDULE, obs.WORKER):
            records = rows(raw / file)
            records[0]["private"] = "private-prompt"
            records[0]["slots"][0]["output_token_ids"] = [987654321]
            save_rows(raw / file, records)
        payload = exporter["summarize"](raw / file)
        assert b"private" not in payload and b"987654321" not in payload
        (safe / file).write_bytes(payload)
    assert cpu.inspect_smoke(safe, redacted=True) == dict(actual, redacted=True)


def test_late_return_has_worker_record_but_no_step_credit(tmp_path):
    raw = tmp_path / "raw"
    simulate(raw, asynchronous=True, late_return=True)
    actual = cpu.inspect_smoke(raw)
    assert actual["steps"] == 18 and actual["accepted"] == 115
    returns = rows(raw / obs.SCHEDULE)
    assert returns[-1]["slots"][0]["retired"]
    assert returns[-2]["slots"][0]["sampled"] == 8
    assert returns[-2]["slots"][0]["output_tokens"] == 128
    returns[-1]["slots"][0]["retired"] = False
    save_rows(raw / obs.SCHEDULE, returns)
    with pytest.raises(ValueError, match="retired"):
        cpu.inspect_smoke(raw)


def test_coordinated_false_context_only_claim_on_final_prefill(tmp_path):
    raw = tmp_path / "raw"
    simulate(raw)
    workers = rows(raw / obs.WORKER)
    calls = rows(raw / "draft-calls.jsonl")
    schedule = rows(raw / obs.SCHEDULE)
    target = [w for w in workers if w["phase"] == "measured-0"][1]
    target.update(requested_steps=0, execution=None, generations=0)
    calls[target["seq"]].update(execution=None)
    step = [s for s in schedule if not s["returned"] and s["phase"] == "measured-0"][1]
    step.update(skip_drafts=True)
    step["slots"][0].update(unused=True, intermediate=True)
    save_rows(raw / obs.WORKER, workers)
    save_rows(raw / "draft-calls.jsonl", calls)
    save_rows(raw / obs.SCHEDULE, schedule)
    with pytest.raises(ValueError, match="Unproven skip"):
        cpu.inspect_smoke(raw)


@pytest.mark.parametrize("field,value", [("phase", "private"), ("execution", "private"),
                                          ("storage", [[0, "private"]]), ("requested_steps", [42])])
def test_unexpected_observation_payload_is_never_exported(tmp_path, field, value):
    raw = tmp_path / "raw"
    simulate(raw)
    row = rows(raw / obs.WORKER)[0]
    row[field] = value
    with pytest.raises(ValueError):
        obs.summary(row)


@pytest.mark.parametrize("file,change", [
    (obs.WORKER, lambda w: w[-1].update(requested_steps=False)),
    (obs.WORKER, lambda w: w[4].pop("requested_steps")),
    (obs.WORKER, lambda w: w[4].update(storage=[])),
    (obs.WORKER, lambda w: w[4].update(generations=1)),
    (obs.WORKER, lambda w: w[-2].update(generations=0)),
    (obs.WORKER, lambda w: w[-2].update(requested_steps=0, generations=0, execution=None)),
    (obs.WORKER, lambda w: w[2]["slots"][0].update(slot=13)),
    (obs.WORKER, lambda w: next(x for x in w if len(x["slots"]) > 1)["slots"].reverse()),
    (obs.WORKER, lambda w: w[0].update(start_sha256="0"*64)),
    (obs.WORKER, lambda w: w.pop(1)),
    (obs.SCHEDULE, lambda s: s.insert(2, s.pop(3))),
    (obs.SCHEDULE, lambda s: s.pop()),
    (obs.SCHEDULE, lambda s: s[-1]["slots"][0].update(finish=None)),
    (obs.SCHEDULE, lambda s: s[-1]["slots"][0].update(verified=0)),
    (obs.SCHEDULE, lambda s: s[-2]["slots"][0].update(minimum=99)),
    (obs.SCHEDULE, lambda s: s[-3]["slots"][0].update(computed=0)),
    (obs.SCHEDULE, lambda s: s[2].update(skip_drafts=True)),
    (obs.SCHEDULE, lambda s: s[0].update(preempted=True)),
    ("draft-calls.jsonl", lambda c: c[4].update(execution="eager")),
    ("draft-calls.jsonl", lambda c: c[3].update(phase="startup")),
    ("draft-calls.jsonl", lambda c: c[-2].update(execution=None)),
])
def test_corrupt_smoke(tmp_path, file, change):
    raw = tmp_path / "raw"
    simulate(raw)
    data = rows(raw / file)
    change(data)
    save_rows(raw / file, data)
    with pytest.raises(ValueError):
        cpu.inspect_smoke(raw)


def test_no_marker_or_failed_storage(tmp_path):
    # No observer or imports in a timed engine.
    worker = cpu.MiniDSparkSpeculator("eager")
    original = worker.propose
    obs.observe_worker(worker, tmp_path)
    obs.observe_scheduler(tmp_path)
    assert worker.propose == original
    obs.arm(tmp_path, "start")
    draft_evidence.mark(tmp_path, "start", "recovery")
    batch = NS(req_ids=[], num_draft_tokens_per_req=None, num_tokens=512)
    with (patch.object(worker, "_precompute_context_kv", side_effect=RuntimeError("storage")),
          patch.dict(os.environ, CDNA2_EVIDENCE_DIR=str(tmp_path))):
        obs.observe_worker(worker, tmp_path)
        with pytest.raises(RuntimeError, match="storage"):
            worker.propose(batch, num_speculative_tokens=0)
    assert not rows(tmp_path / obs.WORKER) and not rows(tmp_path / "draft-calls.jsonl")


def test_phase_waits_for_final_retired_return(tmp_path):
    out = tmp_path / "late"
    simulate(out, asynchronous=True, late_return=True)
    schedule = rows(out / obs.SCHEDULE)
    assert schedule[-1]["slots"][0]["retired"]
    save_rows(out / obs.SCHEDULE, schedule[:-1])
    with pytest.raises(ValueError, match="Incomplete DSpark returns"):
        obs.wait_for_returns(out, "measured-0", timeout=0)
    with patch.object(obs.time, "sleep", side_effect=lambda _: save_rows(out / obs.SCHEDULE, schedule)) as wait:
        obs.wait_for_returns(out, "measured-0")
    wait.assert_called_once()
    # No success if the last pre-measurement worker callback crossed the marker.
    workers = rows(out / obs.WORKER)
    last = [w for w in workers if w["phase"] == "recovery"][-1]
    last["phase"] = "measured-0"
    save_rows(out / obs.WORKER, workers)
    with pytest.raises(ValueError, match="Incomplete DSpark returns"):
        obs.wait_for_returns(out, "measured-0", timeout=0)


@pytest.mark.parametrize("mutation", ["return", "worker", "call", "finish", "phase"])
def test_drain_needs_all_eight_recovery_owners(tmp_path, mutation):
    out = tmp_path / "probe"
    simulate(out, asynchronous=True)
    for file in (obs.SCHEDULE, obs.WORKER, "draft-calls.jsonl"):
        save_rows(out / file, [s for s in rows(out / file) if s["phase"] != "measured-0"])
    obs.wait_for_returns(out, "recovery", timeout=0)
    file = {"worker": obs.WORKER, "call": "draft-calls.jsonl"}.get(mutation, obs.SCHEDULE)
    events = rows(out / file)
    if mutation == "finish":
        next(s for e in events for s in e["slots"] if s.get("finish"))["finish"] = None
    elif mutation == "phase":
        events[0]["phase"] = "startup"
    else:
        events.pop()
    save_rows(out / file, events)
    with pytest.raises(ValueError, match="Incomplete DSpark returns"):
        obs.wait_for_returns(out, "recovery", timeout=0)


@pytest.mark.parametrize("failed", [True, False])
def test_v2_replay_bound_to_returning_manager(tmp_path, failed):
    class Manager:
        runs = 0

        def run_fullgraph(self, descriptor):
            self.runs += 1
            if failed:
                raise RuntimeError("replay failed")
            return "unchanged"

    class Worker:
        _call_seq = 0
        num_query_per_req = 8

        def _precompute_context_kv(self, *args):
            pass

        def _generate_draft(self):
            raise AssertionError("eager")

        def propose(self, batch, **kwargs):
            self._execution = "decode-graph"
            desc = NS(cg_mode=NS(name="FULL"), num_reqs=1, num_tokens=8)
            self._precompute_context_kv(8, 512)
            self._call_seq += 1
            return self.query_cudagraph_manager.run_fullgraph(desc)

    worker = Worker()
    obs.arm_v2(tmp_path, "start", False)
    obs.observe_worker(worker, tmp_path)
    worker.query_cudagraph_manager = Manager()  # Installed by vLLM after MTP load.
    batch = NS(req_ids=["private"], idx_mapping_np=[1], num_computed_tokens_np=[512],
               prefill_len_np=[1024], num_scheduled_tokens=[512], num_draft_tokens_per_req=None)
    for phase in ("warmup-3", "measured-4"):
        draft_evidence.mark(tmp_path, "start", phase)
        if failed:
            with pytest.raises(RuntimeError, match="replay failed"):
                worker.propose(batch, num_speculative_tokens=7)
            assert not rows(tmp_path / obs.WORKER)
        else:
            assert worker.propose(batch, num_speculative_tokens=7) == "unchanged"
            record = obs.summary(rows(tmp_path / obs.WORKER)[-1])
            assert (record["phase"], record["replays"], record["graph_reqs"]) == (phase, 1, 1)
            assert record["storage"] == [[8, 512]] and record["generations"] == 0
    assert worker.query_cudagraph_manager.runs == 2


@pytest.mark.parametrize("version", [1, True, 2.0, 3, None])
def test_versioned_marker_never_downgrades(tmp_path, version):
    obs.arm_v2(tmp_path, "id", True)
    with pytest.raises(ValueError, match="version|marker"):
        draft_evidence.verify_versioned(tmp_path, "id", "eager", 1, 0, 21, 8, version=version)
    with pytest.raises(ValueError, match="marker"):
        draft_evidence.verify_versioned(tmp_path, "other", "eager", 1, 0, 21, 8, version=2)
