"""Opt-in DSpark receipts from the scheduler and successful worker returns."""

import json
import re
import time
from pathlib import Path

from vllm_cdna2.io import canonical, digest, read, rows, save
from vllm_cdna2.models.inkling2_mini.draft_evidence import worker_directories, worker_evidence

MARKER = "draft-observe.json"
SCHEDULE = "draft-schedule.jsonl"
WORKER = "draft-worker.jsonl"


def summary(row, *, native=False):
    """Dedicated allowlist for observation files, independent of generic summary fields."""

    def scalar_fields(data, fields):
        result = {}
        for key in fields.split():
            if key in data:
                value = data[key]
                if value is not None and type(value) not in (int, bool):
                    raise ValueError("Invalid observation scalar")
                result[key] = value
        return result

    def fingerprint(value):
        if not re.fullmatch("[0-9a-f]{64}", value):
            raise ValueError("Invalid observation digest")
        return value

    # Native screens have up to 12 cases x 5 repeats. Fixed v2 has five timings.
    measured = r"(?:[0-9]|[1-5][0-9])" if native else "[0-4]"
    if not re.fullmatch("startup|recovery|warmup-[1-3]|measured-" + measured, row["phase"]):
        raise ValueError("Unexpected draft phase")
    record = scalar_fields(
        row,
        "seq returned preempted skip_drafts configured_steps requested_steps generations replays graph_reqs",
    )
    record.update(start_sha256=fingerprint(row["start_sha256"]), phase=row["phase"], slots=[])
    if "execution" in row:
        if row["execution"] not in (None, "eager", "decode-graph"):
            raise ValueError("Unknown execution")
        spans = [[lo, hi] for lo, hi in row["storage"]]
        if any(type(x) is not int or not 0 <= x <= 512 for pair in spans for x in pair):
            raise ValueError("Invalid context span")
        record.update(execution=row["execution"], storage=spans)
    for slot in row["slots"]:
        safe = scalar_fields(
            slot,
            """
            slot admitted prompt_tokens max_tokens output_tokens computed width incoming placeholders
            pending_steps minimum unused intermediate cap_guaranteed retired sampled proposed verified
        """,
        )
        safe["owner_sha256"] = fingerprint(slot["owner_sha256"])
        # A single-token output digest is enumerable. Leave all emitted
        # slices private, including their hashes, even after replay succeeds.
        if native and "prompt_sha256" in slot:
            safe["prompt_sha256"] = fingerprint(slot["prompt_sha256"])
        if "finish" in slot:
            if slot["finish"] not in (None, "length", "stop", "abort", "error", "repetition"):
                raise ValueError("Invalid finish reason")
            safe["finish"] = slot["finish"]
        record["slots"].append(safe)
    return record


def arm(directory, start_id):
    """Legacy smoke diagnostic."""
    save(directory / MARKER, dict(version=1, start_id=start_id, smoke=True))


def arm_v2(directory, start_id, smoke):
    save(directory / MARKER, dict(version=2, start_id=start_id, smoke=smoke))


def arm_native(directory, start_id):
    """Separate from the fixed smoke and timed comparisons."""
    save(directory / MARKER, dict(version=3, start_id=start_id, smoke=False))


def _start(directory):
    path = directory / MARKER
    if not path.is_file():
        return None
    marker = read(path)
    start = marker["start_id"]
    if (
        not start
        or type(marker["version"]) is not int
        or type(marker["smoke"]) is not bool
        or set(marker) != {"version", "start_id", "smoke"}
        or marker["version"] not in ((1, 2) if marker["smoke"] else (2, 3))
    ):
        raise ValueError("Invalid DSpark observation marker")
    return start


def _drained(directory, phase, native_size=None):
    # A response can finish while an already-issued lookahead is still in
    # flight. Its update is written even if every owner has since retired.
    schedule = rows(directory / SCHEDULE)
    issued = [s for s in schedule if not s["returned"]]
    returned = [s for s in schedule if s["returned"]]
    if not issued or issued[-1]["phase"] != phase or len(issued) != len(returned):
        return False
    for stream in (issued, returned):
        if [s["seq"] for s in stream] != list(range(len(stream))):
            raise ValueError("Missing or reordered DSpark schedule")
    admitted = {x["owner_sha256"] for s in issued if s["phase"] == phase for x in s["slots"] if x["admitted"]}
    finishes = ("length", "stop") if native_size is not None else ("length",)
    ended = {
        x["owner_sha256"]
        for s in returned
        if s["phase"] == phase
        for x in s["slots"]
        if not x["retired"] and x.get("finish") in finishes
    }
    if admitted != ended or len(ended) != (8 if phase == "recovery" else native_size or 1):
        return False
    workers, calls = rows(directory / WORKER), rows(directory / "draft-calls.jsonl")
    phases = [s["phase"] for s in issued]
    directories = worker_directories(directory)
    counts = None
    for stream_dir in directories:
        stream_workers = workers if stream_dir == directory else rows(stream_dir / WORKER)
        stream_calls = calls if stream_dir == directory else rows(stream_dir / "draft-calls.jsonl")
        for stream in (stream_workers, stream_calls):
            if [s["seq"] for s in stream] != list(range(len(stream))):
                raise ValueError("Missing or reordered DSpark call")
            if [s["phase"] for s in stream if s["phase"] != "startup"] != phases:
                return False
        if len(stream_workers) != len(stream_calls):
            return False
        if counts is None:
            counts = len(stream_workers)
        elif len(stream_workers) != counts:
            return False
    return True


def wait_for_returns(directory, phase, timeout=15, *, native_size=None):
    """Outside stream timings, before moving the phase marker or stopping."""
    if native_size is not None and (
        type(native_size) is not int
        or native_size not in (1, 2, 4, 16)
        or read(directory / MARKER)["version"] != 3
    ):
        raise ValueError("Invalid native DSpark cohort")
    deadline = time.monotonic() + timeout
    while True:
        try:
            if _drained(directory, phase, native_size):
                return
        except json.JSONDecodeError:
            pass  # Writer may still be appending the final line.
        if time.monotonic() >= deadline:
            raise ValueError(f"Incomplete DSpark returns in {phase}")
        time.sleep(0.01)


def _write(path, record):
    # Each stream has one writer per rank. No raw request IDs or device reads.
    with path.open("a", encoding="utf-8") as f:
        f.write(canonical(record) + "\n")


def _identity(directory, start, seq):
    marker = read(directory / "draft-phase.json")
    if marker["start_id"] != start:
        raise ValueError("Stale DSpark observer")
    return dict(start_sha256=digest(start), seq=seq, phase=marker["phase"])


def observe_scheduler(directory):
    directory = Path(directory)
    if start := _start(directory):
        from vllm.v1.core.sched.scheduler import Scheduler

        _instrument_scheduler(Scheduler, directory, start)


def _instrument_scheduler(cls, directory, start):
    """Observe before AsyncScheduler adds placeholders and after output trimming."""
    schedule, update = cls._update_after_schedule, cls.update_from_output
    native = read(directory / MARKER)["version"] == 3
    pending = {}
    seq = 0

    def scheduled(self, scheduler_output):
        nonlocal seq
        step = scheduler_output
        if step.num_scheduled_tokens:
            identity = _identity(directory, start, seq)
            pending[id(step)] = identity
            seq += 1
            new = {r.req_id for r in step.scheduled_new_reqs}
            slots = []
            for name, width in step.num_scheduled_tokens.items():
                req = self.requests[name]
                computed = req.num_computed_tokens
                minimum = self._min_in_flight_output_tokens(req) if req.num_output_placeholders else 0
                # The stock loop short-circuits after the first owner needs drafts.
                # Evaluate its pure predicate for every owner before state advances.
                unused = self._drafts_unused(req, computed, width)
                slots.append(
                    dict(
                        owner_sha256=digest([start, name]),
                        admitted=name in new,
                        prompt_tokens=req.num_prompt_tokens,
                        max_tokens=req.max_tokens,
                        output_tokens=req.num_output_tokens,
                        computed=computed,
                        width=width,
                        incoming=len(step.scheduled_spec_decode_tokens.get(name, ())),
                        placeholders=req.num_output_placeholders,
                        pending_steps=req.num_output_placeholder_steps,
                        minimum=minimum,
                        unused=unused,
                        intermediate=computed + width < req.num_tokens,
                        cap_guaranteed=req.num_output_tokens + minimum + 1 >= req.max_tokens,
                    )
                )
                if native and name in new:
                    slots[-1]["prompt_sha256"] = digest(list(req.prompt_token_ids))
            _write(
                directory / SCHEDULE,
                dict(
                    **identity,
                    returned=False,
                    slots=slots,
                    preempted=bool(step.preempted_req_ids),
                    skip_drafts=step.skip_drafts,
                    configured_steps=step.num_spec_tokens_to_schedule,
                ),
            )
        return schedule(self, scheduler_output)

    def completed(self, scheduler_output, model_runner_output):
        if not scheduler_output.num_scheduled_tokens:
            return update(self, scheduler_output, model_runner_output)
        out = model_runner_output
        identity = pending.pop(id(scheduler_output))
        # A later async step can arrive after an earlier one finished the owner.
        # Keep that return, without attributing it to a new request or counting it.
        requests = [self.requests.get(name) for name in out.req_ids]
        offsets = [r.num_output_tokens if r is not None else 0 for r in requests] if native else None
        slots = []
        for i, (name, req) in enumerate(zip(out.req_ids, requests, strict=True)):
            slots.append(
                dict(
                    owner_sha256=digest([start, name]),
                    retired=req is None or req.is_finished(),
                    sampled=len(out.sampled_token_ids[i]),
                    proposed=None
                    if out.num_drafted_tokens_per_req is None
                    else out.num_drafted_tokens_per_req[i],
                    verified=None
                    if out.num_verified_tokens_per_req is None
                    else out.num_verified_tokens_per_req[i],
                )
            )
        result = update(self, scheduler_output, out)
        for i, (slot, req) in enumerate(zip(slots, requests, strict=True)):
            if req is not None:
                if native and not slot["retired"]:
                    # Hash only the committed slice after EOS/cap trimming. The
                    # scheduler can return a retired lookahead with no new IDs.
                    slot["emitted_sha256"] = digest(list(req.output_token_ids[offsets[i] :]))
                reason = req.get_finished_reason()
                slot.update(
                    output_tokens=req.num_output_tokens,
                    computed=req.num_computed_tokens,
                    finish=None if reason is None else str(reason),
                )
        _write(directory / SCHEDULE, dict(**identity, returned=True, slots=slots))
        return result

    cls._update_after_schedule, cls.update_from_output = scheduled, completed


def observe_worker(worker, directory, *, output=None):
    """Wrap one instance. Preserve the fixed call stream byte for byte."""
    directory = Path(directory)
    if output is None:
        output = worker_evidence(worker, directory)[0]
    else:
        output = Path(output)
    start = _start(directory)
    if not start:
        return
    propose = worker.propose
    store = worker._precompute_context_kv
    generate = worker._generate_draft
    active = None
    record_replay = read(directory / MARKER)["version"] in (2, 3)
    wrapped = None

    def instrument_replay(manager):
        original = manager.run_fullgraph

        def replay(batch_desc):
            result = original(batch_desc)
            if active is not None:
                n = int(batch_desc.num_reqs)
                if (
                    batch_desc.cg_mode.name != "FULL"
                    or n < 1
                    or int(batch_desc.num_tokens) != n * worker.num_query_per_req
                ):
                    raise ValueError("Unexpected live draft graph descriptor")
                active["replays"] += 1
                active["graph_reqs"] = n
            return result

        manager.run_fullgraph = replay

    def storage(start, end, dummy_run=False):
        result = store(start, end, dummy_run)
        if active is not None and not dummy_run:
            active["storage"].append([int(start), int(end)])
        return result

    def generated(*args, **kwargs):
        result = generate(*args, **kwargs)
        if active is not None:
            active["generations"] += 1
        return result

    def observed(*args, **kwargs):
        nonlocal active, wrapped
        if kwargs.get("dummy_run") or kwargs.get("is_profile"):
            return propose(*args, **kwargs)
        row = _identity(directory, start, worker._call_seq)
        batch = args[0] if args else kwargs["input_batch"]
        drafts = batch.num_draft_tokens_per_req
        slots = [
            dict(
                owner_sha256=digest([start, name]),
                slot=int(batch.idx_mapping_np[i]),
                computed=int(batch.num_computed_tokens_np[i]),
                prompt_tokens=int(batch.prefill_len_np[i]),
                width=int(batch.num_scheduled_tokens[i]),
                incoming=0 if drafts is None else int(drafts[i]),
            )
            for i, name in enumerate(batch.req_ids)
        ]
        row.update(
            slots=slots, requested_steps=kwargs.get("num_speculative_tokens"), storage=[], generations=0
        )
        if record_replay:
            # vLLM creates the query manager after loading the MTP. Instrument
            # it lazily, counting only successful replay during real proposals.
            manager = getattr(worker, "query_cudagraph_manager", None)
            if manager is not None and manager is not wrapped:
                instrument_replay(manager)
                wrapped = manager
            row.update(replays=0, graph_reqs=0)
        active = row
        try:
            result = propose(*args, **kwargs)
        finally:
            active = None
        row.update(execution=worker._execution)
        recorder = getattr(worker, "_route_recorder", None)
        if recorder is not None:
            recorder.record(row, batch)
        launches = getattr(worker, "_verifier_launches", None)
        if launches is not None:
            launches.flush()
        _write(output / WORKER, row)
        return result

    worker.propose, worker._precompute_context_kv, worker._generate_draft = observed, storage, generated
