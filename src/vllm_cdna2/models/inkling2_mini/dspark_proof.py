"""Version 2 DSpark evidence for the fixed, cache-off Mini comparison.

Keep the original verifier intact. Reconcile every successful worker call with
both scheduler events. Incoming draft verification and new proposals are
different operations, including on the last decode step.
"""

import math
import re
from collections import Counter
from dataclasses import dataclass, field

from vllm_cdna2.io import canonical, digest, read, rows, sha
from vllm_cdna2.models.inkling2_mini import draft_evidence
from vllm_cdna2.models.inkling2_mini.dspark_observe import MARKER, SCHEDULE, WORKER

SPECULATOR = "MiniDSparkSpeculator"
CALLS = "draft-calls.jsonl"
PHASE = "draft-phase.json"
LIFETIME = "draft-execution.json"
COUNTERS = "counters.json"


def _need(ok, reason):
    if not ok:
        raise ValueError("DSpark v2: " + reason)


def _match(record, reason, **expected):
    # Distinguish missing from null, false from 0, and integer from float.
    _need(all(k in record and canonical(record[k]) == canonical(v) for k, v in expected.items()), reason)


def _int(x, lo, hi):
    return type(x) is int and lo <= x <= hi


def _worker(call, worker, seq, start_id, mode, *, max_live_reqs=2, draft=7, verify=7):
    phase, slots = call["phase"], worker["slots"]
    n = len(slots)
    _need(1 <= n <= (16 if phase == "startup" else max_live_reqs), f"batch size at {seq}")
    _need(
        len({s["owner_sha256"] for s in slots}) == len({s["slot"] for s in slots}) == n,
        f"duplicate slot or owner at {seq}",
    )
    for s in slots:
        _need(
            re.fullmatch("[a-f0-9]{64}", s["owner_sha256"])
            and _int(s["slot"], 0, 15)
            and _int(s["width"], 1, 512)
            and _int(s["incoming"], 0, verify)
            and _int(s["computed"], 0, 4095)
            and _int(s["prompt_tokens"], 1, 4096),
            f"invalid worker slot at {seq}",
        )
    sizes = [s["width"] for s in slots]
    total = sum(sizes)
    _need(
        _int(call["padded"], total, 512)
        and "observe_requested_steps" not in call
        and "requested_steps" not in call,
        f"unexpected padding or diagnostic marker at {seq}",
    )
    _match(
        call,
        f"worker identity or geometry at {seq}",
        start_id=start_id,
        seq=seq,
        speculator=SPECULATOR,
        query_width=draft + 1,
        num_reqs=n,
        scheduled=sizes,
        width=total,
        draft_tokens=sum(s["incoming"] for s in slots),
    )
    k = worker.get("requested_steps")
    _need(
        type(k) is int and (k in (0, verify) or (phase == "startup" and k == draft)),
        f"missing or invalid requested K at {seq}",
    )
    execution = call["execution"]
    _match(
        worker,
        f"worker phase or execution at {seq}",
        start_sha256=digest(start_id),
        phase=phase,
        seq=seq,
        execution=execution,
    )
    if k == 0:
        _need(phase != "startup" and execution is None, f"unexplained K=0 at {seq}")
    else:
        _need(
            execution in ("eager", "decode-graph") and (phase == "startup" or execution == mode),
            f"missing execution or fallback at {seq}",
        )
    # The stock graph stores the first draft+1 context rows per captured request.
    # Only overflow has a Python storage callback. A preparation callback alone
    # never establishes that the graph manager successfully returned.
    graph = execution == "decode-graph"
    graph_reqs = n if graph else 0
    _need(not graph or n <= 2, f"uncaptured graph batch at {seq}")
    offset = (draft + 1) * graph_reqs
    _match(
        worker,
        f"storage or execution callback at {seq}",
        generations=int(execution == "eager"),
        replays=int(graph),
        graph_reqs=graph_reqs,
        storage=[[offset, total]] if total > offset else [],
    )
    try:
        kind = draft_evidence.classify(call, mode, verify + 1 if phase != "startup" else draft + 1)
    except ValueError as exc:
        if k != 0 or "missing execution" not in str(exc):
            raise
        return None
    _need(k == verify or (phase == "startup" and k == draft), f"legacy classifier changed at {seq}")
    return kind


@dataclass
class _Owner:
    slot: int
    prompt: int
    cap: int
    phase: str
    group: int
    output: int = 0
    computed: int = 0
    finished: bool = False
    previous_k: int = 0
    # seq -> number of speculative and sampled placeholders for this owner.
    holds: dict = field(default_factory=dict)
    verify: int = 7

    def issue(self, seq, s, w, phase, k, *, concurrent=False):
        _need(
            not self.finished and self.phase == phase and self.slot == w["slot"],
            f"stale owner or slot at {seq}",
        )
        size, incoming = w["width"], w["incoming"]
        _match(w, f"worker progress at {seq}", prompt_tokens=self.prompt, computed=self.computed)
        remaining = self.prompt - self.computed
        prefill = remaining > 0
        if prefill:
            _need(size <= remaining and incoming == 0, f"invalid prefill at {seq}")
            if self.group == 1 or (phase != "recovery" and not concurrent):
                _need(size == min(remaining, 512), f"changed serial chunk at {seq}")
        else:
            _need(
                size == self.verify + 1 and incoming == self.previous_k == self.verify,
                f"wrong verification width or missing prior proposal at {seq}",
            )
        # Intermediate prefill emits nothing. Otherwise every sampling step
        # emits at least one token, even if all incoming drafts are rejected.
        intermediate = size < remaining
        minimum = len(self.holds)
        terminal = self.output + minimum + 1 >= self.cap
        _need(self.output + minimum < self.cap, f"scheduled past guaranteed cap at {seq}")
        unused = intermediate or terminal
        _match(
            s,
            f"unproven eligibility or pre-step progress at {seq}",
            owner_sha256=w["owner_sha256"],
            prompt_tokens=self.prompt,
            max_tokens=self.cap,
            computed=self.computed,
            width=size,
            incoming=incoming,
            output_tokens=self.output,
            minimum=minimum,
            pending_steps=minimum,
            placeholders=sum(self.holds.values()),
            unused=unused,
            intermediate=intermediate,
            cap_guaranteed=terminal,
        )
        self.computed += size
        if not intermediate:
            self.holds[seq] = incoming + 1
        self.previous_k = k
        return prefill, unused

    def complete(self, seq, s, w, has_incoming, *, stop_at=None):
        # The fixed comparison ignores EOS and always terminates at its cap.
        # Native replay can supply the first EOS position from the client
        # stream. It affects output trimming only, never pre-step eligibility.
        limit = self.cap if stop_at is None else stop_at
        reason = "length" if stop_at is None else "stop"
        _need(_int(limit, 1, self.cap), f"invalid stream boundary at {seq}")
        capacity = self.holds.pop(seq, 0)
        _match(
            s, f"owner, order or retirement at {seq}", owner_sha256=w["owner_sha256"], retired=self.finished
        )
        sampled = s["sampled"]
        _need(_int(sampled, int(capacity > 0), capacity), f"pre-trim sample count at {seq}")
        if w["incoming"]:
            _match(s, f"unverified incoming block at {seq}", proposed=self.verify, verified=self.verify)
        elif has_incoming:
            # The runner counts the contents of each slot, even for the
            # prefill owner of a mixed batch. None of its drafts were verified.
            _need(
                _int(s["proposed"], 0, self.verify) and s["proposed"] in (0, self.verify),
                f"mixed draft count at {seq}",
            )
            _match(s, f"mixed verification at {seq}", verified=0)
        else:
            _match(s, f"unexpected prefill drafts at {seq}", proposed=None, verified=None)
        if self.finished:
            # This work was already in flight when a previous return reached
            # the end. Its callback was required. It earns no counter credit.
            _need(w["incoming"] == self.verify and self.output == limit, f"unexplained late return at {seq}")
            if any(key in s for key in ("computed", "output_tokens", "finish")):
                _match(
                    s,
                    f"late output at {seq}",
                    computed=self.computed,
                    output_tokens=self.output,
                    finish=reason,
                )
            return None
        emitted = min(sampled, limit - self.output)
        self.output += emitted
        # Rejection rolls back target positions. Trimming a successful
        # verification at the length cap or EOS rolls back further sampled IDs.
        self.computed -= capacity - emitted
        self.finished = self.output == limit
        _match(
            s,
            f"rollback or finish at {seq}",
            computed=self.computed,
            output_tokens=self.output,
            finish=reason if self.finished else None,
        )
        return sampled - 1 if w["incoming"] else None


# Recovery order from spec_bench.probes: A, B, AB, BA, A, suffix of A.
RECOVERY = [
    (65, 16, 0),
    (1025, 16, 1),
    (65, 16, 2),
    (1025, 16, 2),
    (1025, 16, 3),
    (65, 16, 3),
    (65, 16, 4),
    (72, 9, 5),
]


def _issue(seq, event, worker, call, owners, expected, *, concurrent=False, verify=7, draft=7):
    phase, scheduled, k = event["phase"], event["slots"], worker["requested_steps"]
    _match(
        event, f"invalid scheduling at {seq}", preempted=False, configured_steps=verify, skip_drafts=k == 0
    )
    # Admission follows scheduler order, independently of vLLM's stable
    # verification-first worker order. Preserve AB and BA despite reordering.
    for s in scheduled:
        name = s["owner_sha256"]
        _need(
            type(s["admitted"]) is bool and s["admitted"] == (name not in owners),
            f"missing or duplicate admission at {seq}",
        )
        if s["admitted"]:
            _need(len(owners) < len(expected), f"extra request at {seq}")
            required, prompt, cap, group = expected[len(owners)]
            _need(
                phase == required and all(r.finished or group == r.group for r in owners.values()),
                f"request order or phase overlap at {seq}",
            )
            (slot,) = [w["slot"] for w in worker["slots"] if w["owner_sha256"] == name]
            _need(all(r.finished or r.slot != slot for r in owners.values()), f"stale slot reuse at {seq}")
            owners[name] = _Owner(slot, prompt, cap, phase, group, verify=verify)
    ordered = sorted(scheduled, key=lambda s: (not s["incoming"], s["width"] != draft + 1, s["width"]))
    prefill, unused, eligible = [], [], True
    for s, w in zip(ordered, worker["slots"], strict=True):
        _need(s["owner_sha256"] == w["owner_sha256"], f"scheduler/worker order at {seq}")
        flag, drop = owners[s["owner_sha256"]].issue(seq, s, w, phase, k, concurrent=concurrent)
        prefill.append(flag)
        unused.append(drop)
        eligible &= not flag or (w["width"] == 1 and w["computed"] > 0)
    _need(all(unused) == (k == 0), f"requested K disagrees with owners at {seq}")
    _match(
        call,
        f"prefill flags or eligibility at {seq}",
        is_prefilling=prefill,
        has_prefill=any(prefill),
        decode_graph_eligible=eligible,
    )


def _counters(data, accepted, blocks, steps, *, allow_zero=False, verify=7, draft=7):
    _need(
        len(accepted) == steps > 0 and (allow_zero or sum(accepted) > 0),
        "missing measured verification or acceptance",
    )
    _match(
        data,
        "counter or per-position mismatch",
        steps=steps,
        proposed=verify * steps,
        verified=verify * steps,
        accepted=sum(accepted),
        prefill_count=blocks,
        decode_count=blocks,
        **{f"pos{i}": sum(x > i for x in accepted) for i in range(draft)},
    )
    _need(
        {k for k in data if k.startswith("pos")} == {f"pos{i}" for i in range(draft)}
        and all(
            type(data[k]) in (float, int) and 0 < data[k] < math.inf for k in ("prefill_sum", "decode_sum")
        ),
        "invalid timing or positions",
    )


def verify_calls(directory, start_id, mode, blocks, warmups, steps, width):
    """Rebuild a v2 receipt. No diagnostic or legacy fallback is accepted here."""
    try:
        return _verify(directory, start_id, mode, blocks, warmups, steps, width)
    except (KeyError, IndexError, TypeError, AttributeError, FileNotFoundError) as exc:
        raise ValueError("DSpark v2: missing or malformed evidence") from exc


def _verify(directory, start_id, mode, blocks, warmups, steps, width):
    _need(
        isinstance(start_id, str)
        and start_id
        and mode in ("eager", "decode-graph")
        and _int(width, 8, 8)
        and _int(blocks, 1, 5)
        and _int(warmups, 0, 3)
        and ((blocks, warmups) == (5, 3) or (blocks, warmups, mode) == (1, 0, "eager"))
        and _int(steps, blocks, 127 * blocks),
        "unexpected comparison geometry",
    )
    phases = ["recovery"] + [f"warmup-{i}" for i in range(warmups, 0, -1)]
    phases += [f"measured-{i}" for i in range(blocks)]
    _need(
        canonical(read(directory / MARKER))
        == canonical(dict(version=2, start_id=start_id, smoke=not warmups))
        and read(directory / PHASE) == dict(start_id=start_id, phase=phases[-1]),
        "stale proof marker",
    )
    calls, workers, schedule = [rows(directory / name) for name in (CALLS, WORKER, SCHEDULE)]
    seen, kinds, lifetime, refusals = [], [], set(), []
    counts = {}
    for seq, (call, worker) in enumerate(zip(calls, workers, strict=True)):
        phase = call["phase"]
        if not seen or phase != seen[-1]:
            seen.append(phase)
        counts.setdefault(phase, Counter())
        kind = _worker(call, worker, seq, start_id, mode)
        kinds.append(kind)
        if kind is None:
            refusals.append(seq)
        elif call["num_reqs"] == 1 and call["width"] == width:
            lifetime.add(call["execution"])
        if phase == "startup":
            counts[phase]["startup/" + call["execution"]] += 1
    _need(seen in (phases, ["startup", *phases]), "missing or reordered phases")
    startup = sum(c["phase"] == "startup" for c in calls)
    expected = [("recovery", *r) for r in RECOVERY]
    expected += [(p, 1024, 128, i + 6) for i, p in enumerate(phases[1:])]
    owners, accepted, paired = {}, [], set()
    issued = completed = retired = 0
    for event in schedule:
        returned = event["returned"]
        _need(type(returned) is bool, "invalid event type")
        seq = completed if returned else issued
        index = startup + seq
        _need(index < len(workers) and (not returned or completed < issued), "orphan scheduler event")
        worker, call = workers[index], calls[index]
        phase, kind = call["phase"], kinds[index]
        _match(
            event,
            f"scheduler order, phase or start at {seq}",
            seq=seq,
            phase=phase,
            start_sha256=digest(start_id),
        )
        if not returned:
            if index > startup and calls[index - 1]["phase"] != phase:
                _need(issued == completed, "undrained phase boundary")
            _issue(seq, event, worker, call, owners, expected)
            if len(worker["slots"]) == 2:
                groups = {owners[w["owner_sha256"]].group for w in worker["slots"]}
                _need(len(groups) == 1 and groups <= {2, 3}, "invalid recovery pair")
                paired.update(groups)
            issued += 1
            continue
        finished = 0
        for s, w in zip(event["slots"], worker["slots"], strict=True):
            owner = owners[w["owner_sha256"]]
            value = owner.complete(seq, s, w, bool(call["draft_tokens"]))
            if s["retired"]:
                retired += 1
                finished += 1
            if value is not None and phase.startswith("measured-"):
                accepted.append(value)
        if finished == call["num_reqs"]:
            key = "retired/" + (call["execution"] or "context")
        elif kind is None:
            key = "terminal" if call["draft_tokens"] else "context"
        else:
            key = kind + "/" + call["execution"]
        counts[phase][key] += 1
        completed += 1
    _need(paired == {2, 3}, "missing AB or BA recovery pair")
    _need(
        issued == completed == len(workers) - startup
        and len(owners) == len(expected)
        and all(o.finished and not o.holds for o in owners.values()),
        "missing call, return, owner or finish",
    )
    _need(all(counts[p]["serial/" + mode] > 0 for p in phases), "missing live serial verification")
    serial = sum(counts[p]["serial/" + mode] for p in phases[-blocks:])
    terminal = sum(counts[p]["terminal"] for p in phases[-blocks:])
    _need(serial + terminal == steps, "unaccounted measured verification")
    _counters(read(directory / COUNTERS), accepted, blocks, steps)
    _need(
        read(directory / LIFETIME) == dict(speculator=SPECULATOR, modes=sorted(lifetime), width=width),
        "lifetime execution mismatch",
    )
    hashes = {
        name: sha(directory / name) for name in (CALLS, WORKER, SCHEDULE, MARKER, PHASE, LIFETIME, COUNTERS)
    }
    return dict(
        version=2,
        start_id=start_id,
        mode=mode,
        by_phase={p: dict(c) for p, c in counts.items()},
        steps=steps,
        measured_serial=serial,
        measured_terminal=terminal,
        legacy_refusals=refusals,
        retired_slots=retired,
        lifetime_modes=sorted(lifetime),
        calls_sha256=hashes[CALLS],
        worker_sha256=hashes[WORKER],
        schedule_sha256=hashes[SCHEDULE],
        proof_sha256=digest(hashes),
    )
