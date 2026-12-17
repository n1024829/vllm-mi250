"""Private observation of DSpark smoke. No model, scheduling or gate changes."""

from pathlib import Path
import re

from .io import canonical, digest, read, save

MARKER = "draft-observe.json"
SCHEDULE = "draft-schedule.jsonl"
WORKER = "draft-worker.jsonl"


def summary(row):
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

    if row["phase"] not in ("startup", "recovery", "measured-0"):
        raise ValueError("Unexpected smoke phase")
    record = scalar_fields(row, "seq returned preempted skip_drafts configured_steps requested_steps generations")
    record.update(start_sha256=fingerprint(row["start_sha256"]), phase=row["phase"], slots=[])
    if "execution" in row:
        if row["execution"] not in (None, "eager", "decode-graph"):
            raise ValueError("Unknown execution")
        spans = [[lo, hi] for lo, hi in row["storage"]]
        if any(type(x) is not int or not 0 <= x <= 512 for pair in spans for x in pair):
            raise ValueError("Invalid context span")
        record.update(execution=row["execution"], storage=spans)
    for slot in row["slots"]:
        safe = scalar_fields(slot, """
            slot admitted prompt_tokens max_tokens output_tokens computed width incoming placeholders
            pending_steps minimum unused intermediate cap_guaranteed retired sampled proposed verified
        """)
        safe["owner_sha256"] = fingerprint(slot["owner_sha256"])
        if "finish" in slot:
            if slot["finish"] not in (None, "length", "stop", "abort", "error", "repetition"):
                raise ValueError("Invalid finish reason")
            safe["finish"] = slot["finish"]
        record["slots"].append(safe)
    return record


def arm(directory, start_id):
    """Independent of the fixed recorder's phase marker. Only arm on smoke."""
    save(directory / MARKER, dict(version=1, start_id=start_id, smoke=True))


def _start(directory):
    path = directory / MARKER
    if not path.is_file():
        return None
    marker = read(path)
    start = marker["start_id"]
    if not start or marker != dict(version=1, start_id=start, smoke=True):
        raise ValueError("Invalid DSpark observation marker")
    return start


def _write(path, record):
    # Each stream has exactly one writer in TP1. No raw request IDs or device reads.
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
                slots.append(dict(
                    owner_sha256=digest([start, name]), admitted=name in new,
                    prompt_tokens=req.num_prompt_tokens, max_tokens=req.max_tokens,
                    output_tokens=req.num_output_tokens, computed=computed, width=width,
                    incoming=len(step.scheduled_spec_decode_tokens.get(name, ())),
                    placeholders=req.num_output_placeholders,
                    pending_steps=req.num_output_placeholder_steps, minimum=minimum,
                    unused=unused, intermediate=computed + width < req.num_tokens,
                    cap_guaranteed=req.num_output_tokens + minimum + 1 >= req.max_tokens,
                ))
            _write(directory / SCHEDULE, dict(
                **identity, returned=False, slots=slots,
                preempted=bool(step.preempted_req_ids), skip_drafts=step.skip_drafts,
                configured_steps=step.num_spec_tokens_to_schedule,
            ))
        return schedule(self, scheduler_output)

    def completed(self, scheduler_output, model_runner_output):
        if not scheduler_output.num_scheduled_tokens:
            return update(self, scheduler_output, model_runner_output)
        out = model_runner_output
        identity = pending.pop(id(scheduler_output))
        # A later async step can arrive after an earlier one finished the owner.
        # Keep that return, without attributing it to a new request or counting it.
        requests = [self.requests.get(name) for name in out.req_ids]
        slots = []
        for i, (name, req) in enumerate(zip(out.req_ids, requests, strict=True)):
            slots.append(dict(
                owner_sha256=digest([start, name]),
                retired=req is None or req.is_finished(),
                sampled=len(out.sampled_token_ids[i]),
                proposed=None if out.num_drafted_tokens_per_req is None else out.num_drafted_tokens_per_req[i],
                verified=None if out.num_verified_tokens_per_req is None else out.num_verified_tokens_per_req[i],
            ))
        result = update(self, scheduler_output, out)
        for slot, req in zip(slots, requests, strict=True):
            if req is not None:
                reason = req.get_finished_reason()
                slot.update(output_tokens=req.num_output_tokens, computed=req.num_computed_tokens,
                            finish=None if reason is None else str(reason))
        _write(directory / SCHEDULE, dict(**identity, returned=True, slots=slots))
        return result

    cls._update_after_schedule, cls.update_from_output = scheduled, completed


def observe_worker(worker, directory):
    """Wrap just this smoke instance. Preserve the fixed call stream byte for byte."""
    directory = Path(directory)
    start = _start(directory)
    if not start:
        return
    propose = worker.propose
    store = worker._precompute_context_kv
    generate = worker._generate_draft
    active = None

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
        nonlocal active
        if kwargs.get("dummy_run") or kwargs.get("is_profile"):
            return propose(*args, **kwargs)
        row = _identity(directory, start, worker._call_seq)
        batch = args[0] if args else kwargs["input_batch"]
        drafts = batch.num_draft_tokens_per_req
        slots = [
            dict(owner_sha256=digest([start, name]), slot=int(batch.idx_mapping_np[i]),
                 computed=int(batch.num_computed_tokens_np[i]), prompt_tokens=int(batch.prefill_len_np[i]),
                 width=int(batch.num_scheduled_tokens[i]), incoming=0 if drafts is None else int(drafts[i]))
            for i, name in enumerate(batch.req_ids)
        ]
        row.update(slots=slots, requested_steps=kwargs.get("num_speculative_tokens"),
                   storage=[], generations=0)
        active = row
        try:
            result = propose(*args, **kwargs)
        finally:
            active = None
        row.update(execution=worker._execution)
        _write(directory / WORKER, row)
        return result

    worker.propose, worker._precompute_context_kv, worker._generate_draft = observed, storage, generated
