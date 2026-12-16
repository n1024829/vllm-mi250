"""CPU-only DSpark lifecycle witness. All sampling, storage and graph work is simulated."""

import argparse
import os
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

from cdna2 import draft_evidence, dspark_observe, serve, spec_bench
from cdna2.io import canonical, digest, read, rows, save, save_rows
from scripts import dspark_pair as pair
from scripts.dspark_pair import require


@dataclass(frozen=True)
class Request:
    prompt: int
    cap: int
    # Synthetic target outcomes, one per verification of the preceding proposal.
    accepts: tuple[int, ...]
    eos: bool = False


# The control forces K=7 even when unused, solely to exercise both passing verifiers.
CAP = Request(1024, 128, (0,) + (7,) * 15 + (4, 0))
EOS = Request(512, 128, (0, 7, 2), True)
CASES = {
    "control": [CAP],
    "chunked": [CAP],
    "eos": [EOS],
    "rejected": [Request(512, 128, (0, 0), True)],
    "tails": [Request(128, 32, (0, 1), True), Request(256, 12, (7, 0, 0, 0))],
    "cap-first": [Request(128, 4, (0, 1)), Request(256, 32, (7, 0, 0), True)],
    "mixed": [Request(128, 32, (0, 1), True), Request(640, 11, (7, 0, 0))],
}


# check_calls expects three warmups. Keep one measured group for phase-aligned counter deltas.
PHASES = pair.phases(range(4))


class Stub:
    """Stand in for the model below the unchanged DraftExecution logger."""

    num_query_per_req = 8

    def __init__(self, mode):
        self.mode = mode

    def _precompute_context_kv(self, start, end, dummy_run=False):
        require(not dummy_run, "Unexpected dummy storage")
        self.context.append([start, end])

    def _generate_draft(self, *args, **kwargs):
        self.callbacks.append("generate")

    def _prepare_graph_replay(self, batch):
        if batch.num_tokens > batch.num_reqs * self.num_query_per_req:
            self._precompute_context_kv(batch.num_reqs * self.num_query_per_req, batch.num_tokens)

    def run_fullgraph(self, desc):
        self.callbacks.append("replay")
        self._prepare_graph_forward(desc.num_reqs, None)

    def _prepare_graph_forward(self, n, metadata):
        self._precompute_context_kv(0, n * 8)

    def propose(self, batch, *args, num_speculative_tokens):
        if num_speculative_tokens == 0 or self.mode == "eager":
            self._precompute_context_kv(0, batch.num_tokens)
            if num_speculative_tokens:
                self._generate_draft()
        else:
            self._prepare_graph_replay(batch)
            self.run_fullgraph(batch)


class Recorder(draft_evidence.DraftExecution):
    def _prepare_graph_replay(self, *args):
        super()._prepare_graph_replay(*args)
        self.callbacks.append("prepare")


class MiniDSparkSpeculator(Recorder, Stub):
    pass


def unused(request, computed, width):
    return computed + width < request.num_tokens or request.num_output_tokens + 1 >= request.max_tokens


def pinned(source):
    """Swap in the hash-checked scheduler predicate and shared proposer, never importing vLLM."""
    import numpy as np

    from cdna2.compat import check_release
    from scripts.dspark_skip import method

    check_release(source)
    v1 = source / "vllm/v1"
    predicate = method(v1 / "core/sched/scheduler.py", "Scheduler", "_drafts_unused")
    path = v1 / "worker/gpu/spec_decode/dflash/speculator.py"

    def dispatch(manager, n, tokens, **kwargs):
        return NS(cg_mode=manager.mode, num_reqs=n, num_tokens=tokens), None

    def stock(name, **kwargs):
        return method(path, "DFlashSpeculator", name, **kwargs)

    def noop(*args, **kwargs):
        pass

    class Slots(np.ndarray):
        fill_ = np.ndarray.fill  # Adapt the in-place padding operation to NumPy.

    class Pinned(Stub):
        propose = stock("propose", prepare_dflash_inputs=noop,
                        build_slot_mappings_by_layer=noop, dispatch_cg_and_sync_dp=dispatch,
                        CUDAGraphMode=NS(FULL="decode-graph"))
        _prepare_graph_replay = stock("_prepare_graph_replay", PAD_SLOT_ID=-1)
        _prepare_graph_forward = stock("_prepare_graph_forward")
        _num_graph_context_tokens = stock("_num_graph_context_tokens")
        context_kv_only = supports_decode_metadata_update = sample_from_anchor = False
        pcp_manager = _aux_staging = _num_rejected = _group_causal = kv_cache_config = None
        num_speculative_steps, max_model_len, max_num_reqs, max_num_tokens = 7, 4096, 16, 512
        parallel_drafting_token_id = dp_rank = draft_kv_cache_group_id = 0
        dcp_size = dp_size = 1
        draft_kv_cache_group_ids = [0]
        attn_groups = [[NS(kernel_block_stride=None)]]
        vllm_config = NS(parallel_config=None)
        target_input_buffers = NS(query_start_loc=None)
        input_buffers = context_positions = sample_indices = sample_pos = sample_idx_mapping = None
        temperature = seeds = None

        _store_hidden_states = prepare_context_anchor = _prepare_eplb_forward = _build_uniform_attn_metadata = noop

        def __init__(self, mode):
            super().__init__(mode)
            self.query_cudagraph_manager = self
            self.block_tables = NS(block_sizes=[16], slot_mappings=np.zeros((1, 512)),
                                   input_block_tables=[None], cp_rank=0, cp_interleave=1)
            self._context_slot_mappings = np.zeros((1, 512)).view(Slots)
            self.draft_tokens = np.zeros((16, 7))

    class MiniDSparkSpeculator(Recorder, Pinned):
        pass

    return MiniDSparkSpeculator, lambda *args: predicate(None, *args), np.array


def counters(requests):
    """Independent synthetic snapshot from the scripted target outcomes. Unit times are placeholders."""
    accepts = [a for r in requests for a in r.accepts]
    n = len(requests)
    return dict(steps=len(accepts), proposed=7*len(accepts), verified=7*len(accepts), accepted=sum(accepts),
                prefill_count=n, decode_count=n, prefill_sum=n, decode_sum=n,
                **{f"pos{i}": sum(a > i for a in accepts) for i in range(7)})


def graph_eligible(prefill, slots):
    # A one-token extension over existing context may run as decode in the pinned runner.
    return all(not p or (s["computed"] > 0 and s["width"] == 1)
               for p, s in zip(prefill, slots, strict=True))


def schedule(group, phase, requests, predicate):
    """Allocate up to 512 target rows, in scripted admission order, then sort slots for the worker."""
    live = {}
    for r in group:
        owner = f"r{len(requests)}"
        requests[owner] = dict(phase=phase, prompt=r.prompt, cap=r.cap)
        live[owner] = NS(plan=r, computed=0, output=0, step=0)
    while live:
        slots = []
        budget = 512
        for owner, state in list(live.items()):
            if not budget:
                break
            r = state.plan
            prefill = state.computed < r.prompt
            width = min(budget, r.prompt - state.computed) if prefill else 8
            require(width <= budget, "Partial verification in synthetic schedule")
            budget -= width
            req = NS(num_tokens=r.prompt + state.output, num_output_tokens=state.output,
                     num_output_placeholders=0, max_tokens=r.cap)
            drop = predicate(req, state.computed, width)
            accepted = None if prefill else r.accepts[state.step]
            emitted = int(state.computed + width == r.prompt) if prefill else 1 + accepted
            slot = dict(owner=owner, computed=state.computed, width=width, unused=drop,
                        accepted=accepted, emitted=emitted)
            state.computed += width if prefill else emitted
            state.output += emitted
            state.step += int(not prefill)
            eos = r.eos and state.step == len(r.accepts)
            slot["eos"] = eos
            if eos or state.output == r.cap:
                requests[owner].update(output=state.output, finish="stop" if eos else "length")
                del live[owner]
            slots.append(slot)

        slots.sort(key=lambda s: (s["accepted"] is None, s["width"] != 8, s["width"]))
        yield slots


def observe(out, mode, case, backend=None, *, smoke=False):
    """Single rank, no in-flight steps, preemption, cache or adaptive verification."""
    factory, predicate, array = backend or (MiniDSparkSpeculator, unused, list)
    worker = factory(mode)
    start = f"synthetic-{mode}-{case}"
    out.mkdir(parents=True)
    events, requests, snapshots = [], {}, {}
    mark = draft_evidence.mark if smoke else pair.mark
    groups = [CASES[case]] if smoke else [[EOS]] * 3 + [CASES[case]]
    skip = case != "control"

    def visit(phase, group):
        for slots in schedule(group, phase, requests, predicate):
            k = 0 if skip and all(s["unused"] for s in slots) else 7
            sizes = [s["width"] for s in slots]
            prefill = [s["accepted"] is None for s in slots]
            eligible = graph_eligible(prefill, slots)
            batch = NS(req_ids=[s["owner"] for s in slots], num_reqs=len(slots),
                       num_scheduled_tokens=sizes, num_tokens=sum(sizes), num_tokens_after_padding=sum(sizes),
                       num_draft_tokens=7*prefill.count(False), is_prefilling_np=prefill,
                       has_prefill=any(prefill), decode_graph_eligible=eligible, query_start_loc=None,
                       seq_lens_cpu_upper_bound=array([s["computed"]+s["width"] for s in slots]))
            worker.context, worker.callbacks = [], []
            worker.propose(batch, *([None]*10), num_speculative_tokens=k)
            events.append(dict(seq=len(events), phase=phase, slots=slots, owners=batch.req_ids,
                               context=worker.context, callbacks=worker.callbacks))

    def greedy(prompts, max_tokens=16):
        # Real recovery order and checker, synthetic continuations and logprobs only.
        accepts = (7, 6) if max_tokens == 16 else (7,)
        visit("recovery", [Request(len(p), max_tokens, accepts) for p in prompts])
        return [dict(prompt_token_ids=p, token_ids=[42]*max_tokens, logprobs=[-0.1]*max_tokens)
                for p in prompts]

    with (patch.dict(os.environ, CDNA2_EVIDENCE_DIR=str(out)),
          patch.object(serve, "prompt_tokens", side_effect=lambda s: [len(s)]),
          patch.object(serve, "greedy_batch", side_effect=greedy)):
        mark(out, start, "recovery")
        spec_bench.probes(out)
        for phase, group in zip(PHASES[-len(groups):], groups, strict=True):
            mark(out, start, phase)
            visit(phase, group)
            snapshots[phase] = counters(group)
    save(out / "synthetic.json", dict(mode=mode, start=start, skip=skip, events=events,
                                      requests=requests, snapshots=snapshots))


def verdict(fn, *args):
    try:
        value = fn(*args)
        return "pass" if value is None else value
    except (ValueError, KeyError, FileNotFoundError) as exc:
        return {"refused": str(exc)}


def original(call):
    return {k: v for k, v in call.items() if k not in ("observe_requested_steps", "requested_steps")}


def compare(out):
    """Run both unchanged call and counter gates on two projections of one synthetic stream."""
    trace = read(out / "synthetic.json")
    start, mode = trace["start"], trace["mode"]
    groups = [[r for r in trace["requests"].values() if r["phase"] == p] for p in PHASES]
    snapshots = [trace["snapshots"][p] for p in PHASES]
    capped = [sum(r["output"] == r["cap"] for r in group) for group in groups]
    fixed = out / "original"
    fixed.mkdir(exist_ok=True)
    save_rows(fixed / "draft-calls.jsonl", map(original, rows(out / "draft-calls.jsonl")))
    save(fixed / "draft-execution.json", read(out / "draft-execution.json"))
    save(fixed / "draft-phase.json", original(read(out / "draft-phase.json")))
    calls = verdict(draft_evidence.verify_calls, fixed, start, mode, 1, 3, snapshots[-1]["steps"], 8)
    diagnostic = verdict(pair.check_calls, out, start, dict(mode=mode), groups, snapshots, capped)
    before = counters([])
    return dict(original_calls="pass" if "by_phase" in calls else calls, diagnostic_calls=diagnostic,
                original_delta=verdict(spec_bench.delta, before, snapshots[-1], len(groups[-1]), True),
                diagnostic_delta=verdict(pair.delta, before, snapshots[-1], len(groups[-1]), True))


def verify_slots(phase, slots, requests, states, finished, k):
    """Advance each owner by the target's committed rows, including rollback after rejection."""
    prefill, accepted = [], []
    for s in slots:
        owner, size = s["owner"], s["width"]
        r, state = requests[owner], states[owner]
        require(phase == r["phase"] and state.computed == s["computed"], "Phase or owner progress")
        remaining = r["prompt"] - state.computed
        prefill.append(remaining > 0)
        if remaining > 0:
            require(size <= remaining and s["accepted"] is None, "Invalid prefill")
            emitted = int(size == remaining)
            state.computed += size
        else:
            a = s["accepted"]
            require(size == 8 and state.pending == 7 and type(a) is int and 0 <= a <= 7,
                    "Missing prior proposal or wrong verification geometry")
            emitted = 1 + a
            state.accepts.append(a)
            accepted.append(a)
            state.computed += emitted
        # The scheduler knows the minimum before this step, never its future acceptances or EOS.
        require(s["unused"] is (not emitted or state.output + 1 >= r["cap"]),
                "Unsupported skip or false terminal")
        state.output += emitted
        require(s["emitted"] == emitted and state.output <= r["cap"] and (emitted or not s["eos"]),
                "Invalid emitted count")
        if s["eos"] or state.output == r["cap"]:
            require(r["output"] == state.output and r["finish"] == ("stop" if s["eos"] else "length"),
                    "Wrong termination")
            finished.add(owner)
        state.pending = k if emitted else 0
    return prefill, accepted


def audit(out):
    """Reconcile observations unavailable to either verifier. Only for our synchronous fixtures."""
    trace = read(out / "synthetic.json")
    mode, requests = trace["mode"], trace["requests"]
    require(mode in pair.MODES and type(trace["skip"]) is bool, "Invalid synthetic configuration")
    spec_bench.checked_recovery(out)
    calls = rows(out / "draft-calls.jsonl")
    phases = ["recovery", *PHASES]
    seen, details, finished = [], [], set()
    states = {owner: NS(computed=0, output=0, pending=0, accepts=[]) for owner in requests}
    for seq, (call, event) in enumerate(zip(calls, trace["events"], strict=True)):
        phase, slots = event["phase"], event["slots"]
        if not seen or seen[-1] != phase:
            seen.append(phase)
        require(call["start_id"] == trace["start"] and call["speculator"] == "MiniDSparkSpeculator"
                and seq == event["seq"] == call["seq"] and phase == call["phase"], "Worker or order")
        owners = event["owners"]
        require(owners == [s["owner"] for s in slots] and len(set(owners)) == len(slots)
                and set(owners) <= requests.keys() - finished, "Missing, stale or reordered owner")
        require(call["query_width"] == 8 and call["scheduled"] == [s["width"] for s in slots]
                and call["width"] <= 512, "Wrong target or query width")
        k = call.get("requested_steps")
        require(call.get("observe_requested_steps") is True and type(k) is int and k in (0, 7),
                "Missing or invalid requested count")
        kind = pair.kind_of(call, mode)
        expected = {None: [], "eager": ["generate"], "decode-graph": ["prepare", "replay"]}
        require(event["callbacks"] == expected[call["execution"]], "Missing or inconsistent callback")
        end = 0
        for lo, hi in sorted(event["context"]):
            require(lo == end and lo < hi, "Context storage gap or overlap")
            end = hi
        require(end == (max(call["width"], 8*len(slots)) if call["execution"] == "decode-graph"
                        else call["width"]), "Missing context storage")

        prefill, accepted = verify_slots(phase, slots, requests, states, finished, k)
        eligible = graph_eligible(prefill, slots)
        require(call["decode_graph_eligible"] is eligible and call["is_prefilling"] == prefill
                and call["draft_tokens"] == 7*len(accepted), "Inconsistent incoming drafts")
        require((k == 0) == (trace["skip"] and all(s["unused"] for s in slots)),
                "Requested count disagrees with scheduler")
        details.append(dict(seq=seq, phase=phase, owners=owners, width=call["width"], requested=k,
                            execution=call["execution"], context=event["context"], callbacks=event["callbacks"],
                            incoming=call["draft_tokens"], accepted=accepted,
                            original=verdict(draft_evidence.classify, original(call), mode, 8),
                            diagnostic=kind))

    require(seen == phases and finished == requests.keys(), "Missing phase or unfinished request")
    require(read(out / "draft-phase.json") == pair.marker(trace["start"], phases[-1]), "Stale marker")
    for phase in phases:
        group = [states[o] for o, r in requests.items() if r["phase"] == phase]
        require(any(detail["phase"] == phase and detail["diagnostic"] in ("serial", "batched")
                    for detail in details), "Missing live verification")
        if phase != "recovery":
            snapshot = trace["snapshots"][phase]
            pair.delta(counters([]), snapshot, len(group), True)
            require(snapshot == counters(group), "Counters disagree with verified steps")
    return details


def smoke_calls(out, case, backend=None):
    """Direct original-marker replay with recovery and one eager 1024/128 request, no warmups."""
    require(case in ("control", "chunked"), "Wrong smoke geometry")
    observe(out, "eager", case, backend, smoke=True)
    spec_bench.checked_recovery(out)
    trace = read(out / "synthetic.json")
    delta = spec_bench.delta(counters([]), trace["snapshots"]["measured-0"], 1, True)
    return verdict(draft_evidence.verify_calls, out, trace["start"], "eager", 1, 0, delta["steps"], 8)


def inspect_worker(call, worker, seq, identity, redacted):
    """Observe the eager smoke without turning the observation into a gate."""
    if not redacted:
        require(digest(call["start_id"]) == identity and call["speculator"] == "MiniDSparkSpeculator",
                "Wrong worker start or speculator")
    slots = worker["slots"]
    require(worker["start_sha256"] == identity and worker["seq"] == seq == call["seq"]
            and worker["phase"] == call["phase"], "Worker phase, sequence or start changed")
    require(call["query_width"] == 8 and len(slots) == call["num_reqs"] > 0
            and call["scheduled"] == [s["width"] for s in slots]
            and 0 < sum(call["scheduled"]) == call["width"] <= min(512, call["padded"])
            and call["draft_tokens"] == sum(s["incoming"] for s in slots),
            "Worker geometry or incoming drafts changed")
    requested = worker.get("requested_steps")
    require(type(requested) is int and requested in (0, 7), "Invalid requested proposal count")
    execution = "eager" if requested == 7 else None
    require(worker["execution"] == call["execution"] == execution
            and type(worker["generations"]) is int and worker["generations"] == int(requested > 0)
            and worker["storage"] == [[0, call["width"]]], "Inconsistent storage or execution")
    if requested:
        draft_evidence.classify(call, "eager", 8)
    else:
        refusal = verdict(draft_evidence.classify, call, "eager", 8)
        require(isinstance(refusal, dict) and "missing execution" in refusal["refused"],
                "Unexplained change to fixed classifier")
    return requested


def inspect_schedule(event, worker, call, states):
    """Reconstruct the pre-step lower bound, including outstanding async work."""
    k = worker["requested_steps"]
    scheduled = event["slots"]
    require(not event["preempted"] and event["configured_steps"] == 7
            and event["skip_drafts"] is (k == 0) and all(s["unused"] for s in scheduled) == (k == 0),
            "Unexpected preemption or scheduler K")
    ordered = sorted(scheduled, key=lambda s: (not s["incoming"], s["width"] != 8, s["width"]))
    require(len({s["owner_sha256"] for s in scheduled}) == len(scheduled)
            and len({s["slot"] for s in worker["slots"]}) == len(scheduled), "Duplicate owner or slot")
    prefill = []
    for s, w in zip(ordered, worker["slots"], strict=True):
        require(all(s[key] == w[key] for key in ("owner_sha256", "prompt_tokens", "width", "incoming", "computed")),
                "Worker order or progress differs from scheduler")
        owner, size = s["owner_sha256"], s["width"]
        if s["admitted"]:
            require(owner not in states and w["slot"] >= 0 and all(
                r.slot != w["slot"] or r.finished for r in states.values()), "Stale or overlapping owner")
            states[owner] = NS(slot=w["slot"], prompt=s["prompt_tokens"], cap=s["max_tokens"],
                               phase=event["phase"], output=0, computed=0, holds={}, pending=0, finished=False)
        state = states[owner]
        require((state.phase, state.slot, state.prompt, state.cap, state.output, state.computed)
                == (event["phase"], w["slot"], s["prompt_tokens"], s["max_tokens"],
                    s["output_tokens"], s["computed"]) and not state.finished, "Stale slot or output progress")
        remaining = state.prompt - state.computed
        prefill.append(remaining > 0)
        if remaining > 0:
            require(0 < size <= remaining and s["incoming"] == 0, "Unsupported prefill geometry")
        else:
            require(size == 8 and state.pending == s["incoming"] == 7, "Missing incoming proposal")
        intermediate = size < remaining
        minimum = len(state.holds)
        terminal = state.output + minimum + 1 >= state.cap
        require(s["intermediate"] is intermediate and s["cap_guaranteed"] is terminal
                and s["unused"] is (intermediate or terminal)
                and s["minimum"] == s["pending_steps"] == minimum
                and s["placeholders"] == sum(state.holds.values()), "Unproven skip or terminal claim")
        state.computed += size
        state.pending = 0 if intermediate else k
        if not intermediate:
            state.holds[event["seq"]] = s["incoming"] + 1
    require(call["is_prefilling"] == prefill and call["has_prefill"] is any(prefill)
            and call["decode_graph_eligible"] is graph_eligible(prefill, ordered), "Wrong prefill or eligibility")


def inspect_return(event, worker, states, accepted):
    for w, s in zip(worker["slots"], event["slots"], strict=True):
        require(s["owner_sha256"] == w["owner_sha256"], "Changed worker return order")
        state = states[s["owner_sha256"]]
        scheduled = state.holds.pop(event["seq"], 0)
        require(s["retired"] is state.finished, "Unexplained retired owner")
        if state.finished:
            # A step issued before an earlier return finished this owner. It
            # still needed its worker callback, but cannot earn counter credit.
            continue
        n = s["sampled"]
        require(type(n) is int and (1 <= n <= scheduled if scheduled else n == 0), "Wrong sample count")
        if w["incoming"]:
            require(s["proposed"] == s["verified"] == 7, "Unverified incoming proposals")
            if state.phase == "measured-0":
                accepted.append(n - 1)
        emitted = min(n, state.cap - state.output)
        state.computed -= scheduled - emitted
        state.output += emitted
        state.finished = state.output == state.cap
        require((state.computed, state.output, "length" if state.finished else None)
                == (s["computed"], s["output_tokens"], s["finish"]), "Wrong rollback, progress or finish")


def inspect_smoke(out, redacted=False):
    """Audit the observation sidecars only. Never grant speculation or replay credit."""
    calls = rows(out / "draft-calls.jsonl")
    workers = rows(out / dspark_observe.WORKER)
    schedule = rows(out / dspark_observe.SCHEDULE)
    require(bool(workers) and bool(schedule), "Missing smoke observations")
    identity = workers[0]["start_sha256"]
    if not redacted:
        start = read(out / "dispatch.json")["start_id"]
        require(digest(start) == identity and read(out / "draft-phase.json")
                == dict(start_id=start, phase="measured-0"), "Stale dispatch or marker")
    phases, context = [], []
    startup = 0
    for seq, (call, worker) in enumerate(zip(calls, workers, strict=True)):
        k = inspect_worker(call, worker, seq, identity, redacted)
        phase = worker["phase"]
        if not phases or phase != phases[-1]:
            phases.append(phase)
        if phase == "startup":
            # Stock warmup builds SchedulerOutputs in the worker process.
            # These calls have no scheduler counterpart and no live credit.
            require(k == 7, "Unexplained startup skip")
            startup += 1
        elif k == 0:
            context.append(seq)
    require(phases in (["startup", "recovery", "measured-0"], ["recovery", "measured-0"]),
            "Missing or reordered smoke phases")
    states, accepted = {}, []
    issued = completed = 0
    for event in schedule:
        seq = event["seq"]
        require(type(seq) is int and 0 <= seq < len(workers) - startup, "Invalid scheduler sequence")
        worker = workers[startup + seq]
        require(event["start_sha256"] == identity and event["phase"] == worker["phase"], "Stale scheduler")
        if event["returned"]:
            require(seq == completed < issued, "Missing or reordered completion")
            inspect_return(event, worker, states, accepted)
            completed += 1
        else:
            require(seq == issued, "Missing or reordered scheduler call")
            inspect_schedule(event, worker, calls[startup + seq], states)
            issued += 1
    require(issued == completed == len(workers) - startup and all(
        r.finished and not r.holds for r in states.values()), "Missing call, finish or scheduler return")
    recovery = [(r.prompt, r.cap) for r in states.values() if r.phase == "recovery"]
    measured = [(r.prompt, r.cap) for r in states.values() if r.phase == "measured-0"]
    require(recovery[:2] == [(65, 16), (1025, 16)] and recovery[-2:] == [(65, 16), (72, 9)]
            and sorted(recovery[2:-2]) == [(65, 16)] * 2 + [(1025, 16)] * 2
            and measured == [(1024, 128)], "Missing recovery or wrong request shape")
    actual = read(out / "counters.json")
    expected = counters([NS(accepts=accepted)])
    require(accepted and all(actual[key] == value for key, value in expected.items() if not key.endswith("_sum")),
            "Counters differ from worker and scheduler")
    def witness(prompt):
        owner = next(name for name, r in states.items() if r.prompt == prompt)
        return [dspark_observe.summary(w) for w in workers if w["phase"] != "startup"
                and any(s["owner_sha256"] == owner for s in w["slots"])][:3]

    b, serial = witness(1025), witness(1024)
    for block, expected in ((b, [(512, 0), (512, 0), (1, 7)]), (serial, [(512, 0), (512, 7), (8, 7)])):
        observed = [(w["slots"][0]["width"], w["requested_steps"]) for w in block]
        require(all(len(w["slots"]) == 1 for w in block) and observed == expected,
                f"Unexpected serial geometry or K: {observed}")
    return dict(diagnostic=True, redacted=redacted, startup_calls=startup, serving_calls=issued,
                fixed_null_refusals=context, recovery_b_witness=b, serial_witness=serial,
                steps=len(accepted), accepted=sum(accepted))


def rehearse(root, source=None):
    root.mkdir(parents=True)
    backend = pinned(source) if source else None
    results = {}
    for mode in pair.MODES:
        for case in CASES:
            out = root / mode / case
            observe(out, mode, case, backend)
            details = audit(out)
            save_rows(out / "classifications.jsonl", details)
            checks = compare(out)
            # Preserve refusals. These are assertions about the fixtures, never exemptions.
            fixed = checks["original_calls"]
            require(fixed == "pass" if case == "control" else "missing execution" in fixed["refused"],
                    "Original calls changed")
            expected = {"refused": "Missing live verification"} if case == "mixed" else "pass"
            require(checks["diagnostic_calls"] == expected, "Diagnostic calls changed")
            require(("refused" in checks["original_delta"]) == (case == "rejected"), "Fixed counters changed")
            require("refused" not in checks["diagnostic_delta"], "Diagnostic counters changed")
            results[f"{mode}/{case}"] = checks
    smoke = {case: smoke_calls(root / "smoke" / case, case, backend) for case in ("control", "chunked")}
    require("by_phase" in smoke["control"] and "missing execution" in smoke["chunked"]["refused"],
            "Original smoke calls changed")
    save(root / "summary.json", dict(synthetic=True, pinned_methods=bool(source), results=results,
                                    smoke_calls=smoke))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--source", type=Path, help="Optional pinned vLLM source tree (requires NumPy)")
    parser.add_argument("--inspect-smoke", type=Path, help="DSpark smoke start directory, diagnostic only")
    parser.add_argument("--redacted", action="store_true", help="Inspect checksummed export instead of raw files")
    args = parser.parse_args()
    if args.inspect_smoke and not (args.output or args.source):
        print(canonical(inspect_smoke(args.inspect_smoke, args.redacted)))
    elif args.output and not (args.inspect_smoke or args.redacted):
        rehearse(args.output, args.source)
    else:
        parser.error("Use OUTPUT [--source SOURCE] or --inspect-smoke DIRECTORY [--redacted]")
