"""Reconstruct diagnostic pairs from private evidence. No device entry point here."""

import math
import statistics
import time
import uuid
from collections import Counter
from pathlib import Path

from cdna2 import draft_evidence, dspark_observe, serve, spec_bench, telemetry
from cdna2.io import append, digest, read, rows, save, sha
from cdna2.mini_frames import CALL, END, EOS, HELIUM_NAME, MODEL, summary
from cdna2.models import MINI, model_shape, models
from cdna2.runtime import runtime

ORDER = (("none", 0), ("dspark", 0), ("dspark", 1), ("none", 1))
MODES = ("eager", "decode-graph")
INPUT_SHA = "6ee8935e2be0c84b9a94b020841f1129564087ddf4d75437fb711c2ca4c476e2"
# Canonical object digest also binds the in-memory cases after loading the file.
CASES_SHA = "21369893aa602862d89115e559178623db46f30e15b7887dca2c796e88ac9fa1"


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _graph_only(plan):
    # Absence retains the original eager-to-graph comparison. Never infer
    # permission to omit native eager from a missing or failed sibling.
    if "graph_only" not in plan:
        return False
    require(plan["graph_only"] is True and plan["mode"] == "decode-graph" and not plan.get("probe"),
            "Expected an explicit graph-only decode-graph plan")
    return True


def cohorts(plan):
    _graph_only(plan)
    cases = sorted(plan["cases"])
    mode, n = plan["mode"], plan["concurrency"]
    require(mode in MODES and n in (1, 2, 4, 16), "Unsupported mode or concurrency")
    require(mode == "eager" or n in (1, 2), "DSpark graph capture covers one and two requests only")
    require(3 <= len(cases) <= 12 and type(plan["repeats"]) is int and 1 <= plan["repeats"] <= 5,
            "Unsupported workload count or repeats")
    if plan["source"] == "device":
        require(plan["repeats"] in (3, 5) and plan.get("inputs_sha256") == INPUT_SHA
                and plan.get("cases_sha256") == digest(plan["cases"]) == CASES_SHA,
                "Expected twelve locked native inputs and three or five repeats")
    require(len({digest(item["input_ids"]) for item in plan["cases"].values()}) == len(cases),
            "Duplicate workload inputs")
    warmups = [[name] for name in (k for k in cases if not plan["cases"][k]["held_out"])][:3]
    require(len(warmups) == 3, "Need three non-held-out warmups")
    groups = [[cases[(start+i) % len(cases)] for i in range(n)] for start in range(0, len(cases), n)]
    return warmups + groups * plan["repeats"]


def trial(plan, arm):
    target = models()[MINI]
    tokens = 7
    if "width_arm" in plan:
        from cdna2.mini_width import width
        tokens = width(plan["width_arm"]).draft
    return dict(runtime="plugin", tp=1, prefix_cache=False, checkpoint=plan["checkpoint"],
                kv_cache_dtype="bfloat16", mode=plan["mode"], image=runtime()["stock_image"],
                model=MINI, revision=target["revision"], shape=model_shape(target),
                temperature=0, method=arm, build_sha256=plan["build"], traffic=plan["concurrency"] > 1,
                **(dict(mtp=plan["mtp"], num_speculative_tokens=tokens)
                   if arm == "dspark" else {}),
                **(dict(width_arm=plan["width_arm"]) if arm == "dspark" and "width_arm" in plan else {}),
                **(dict(dspark_variant=plan["dspark_variant"])
                   if arm == "dspark" and "dspark_variant" in plan else {}))


def delta(before, after, size, spec, *, width_arm=None):
    if width_arm is not None:
        from cdna2.mini_width import width as mini_width
        sizes = mini_width(width_arm)
        require(spec, "Width trial requires a draft")
        d = spec_bench.delta(before, after, size, False)
        positions = [d[f"pos{i}"] for i in range(sizes.draft) if f"pos{i}" in d]
        require({k for k in d if k.startswith("pos")} == {f"pos{i}" for i in range(sizes.draft)}
                and d["steps"] > 0 and d["proposed"] == d["verified"] == sizes.verify*d["steps"]
                and d["accepted"] == sum(positions) and d["steps"] >= max(positions)
                and min(positions) >= 0 and positions == sorted(positions, reverse=True)
                and not any(positions[sizes.verify:]), "Inconsistent width counters")
        return d
    # Preserve spec_bench's positive-acceptance gate. Handle only the separately
    # admissible case where every acceptance counter exists and is exactly flat.
    if not spec or after["accepted"] != before["accepted"]:
        return spec_bench.delta(before, after, size, spec)
    d = spec_bench.delta(before, after, size, False)
    require(0 < d["steps"] <= d["proposed"] <= 7*d["steps"] and 0 < d["verified"] <= d["proposed"]
            and all(d[f"pos{i}"] == 0 for i in range(7)), "Missing or inconsistent zero acceptance")
    return d


def frame(item, ids, finish):
    """Strict native no-argument tool wrapper. Keep cap exits distinct from native completion."""
    require(finish in ("stop", "length") and item["eos"] == EOS and EOS not in ids[:-1], "Stop policy")
    if finish == "stop":
        require(ids[-2:] == [END, EOS], "Incomplete native stop")
    else:
        require(len(ids) == item["max_tokens"] and ids[-1] != EOS, "Unexpected length stop")
    normalized = list(ids)
    if CALL in ids:
        require(item["tool"] and ids.count(CALL) == 1, "Undeclared or repeated tool")
        i = ids.index(CALL)
        name = item["tool_ids"]
        require(i > len(name) and ids[i-len(name)-1:i] == [MODEL, *name], "Tool header")
        payload = [*item["payload_ids"], END]
        observed = ids[i+1:i+1+len(payload)]
        require(observed == payload or (finish == "length" and observed == payload[:len(observed)]),
                "Tool payload")
        # Reuse the fixed-name frame checker only after verifying the actual name.
        normalized[i-len(name):i] = HELIUM_NAME
    detail = summary(dict(choices=[dict(message={}, token_ids=normalized, finish_reason=finish)]))
    require(not detail["malformed"] and (finish != "stop" or detail["state"] == "ended"), "Native frame")
    return dict(finish=finish, calls=detail["raw_calls"], state=detail["state"],
                reasoning=detail["reasoning_count"])


def stream(item, row):
    ids = row["output_token_ids"]
    require(row["prompt_token_ids"] == item["input_ids"] and row["done"] is True
            and row["prompt_tokens"] == len(item["input_ids"]) and row["completion_tokens"] == len(ids)
            and 1 < len(ids) <= item["max_tokens"] and all(type(i) is int and 0 <= i < 200058 for i in ids)
            and row["first_event_tokens"] == 1 and 2 <= row["events"] <= len(ids)
            and 0 <= row["start"] < row["first"] < row["last"] <= row["end"] < math.inf,
            "Incomplete or changed stream")
    return frame(item, ids, row["finish"])


def overlap(batch, schedule, width):
    n = len(batch)
    if n == 1:
        return
    require(max(r["first"] for r in batch) < min(r["last"] for r in batch), "No client decode overlap")
    new = {}
    together = False
    for step in schedule:
        require(not step["preempted"] and not step["evictions"], "Preemption or eviction")
        for rid, key in step["new"].items():
            require(rid not in new, "Restart")
            new[rid] = key
        if len(step["tokens"]) == n and set(step["tokens"]) == new.keys():
            together |= all(size == width and step["starts"][rid] > 0 for rid, size in step["tokens"].items())
    require(together and Counter(new.values()) == Counter(digest(r["prompt_token_ids"]) for r in batch),
            "Missing scheduler overlap or different prompts")


def phases(groups):
    return [f"warmup-{3-i}" if i < 3 else f"measured-{i-3}" for i in range(len(groups))]


def marker(start, phase):
    return dict(start_id=start, phase=phase, observe_requested_steps=True)


def mark(out, start, phase):
    save(out / "draft-phase.json", marker(start, phase))


def kind_of(call, mode, *, depth=7, next_depth=None):
    """Only the separate diagnostic records K. Never infer K from a missing callback."""
    require(call.get("observe_requested_steps") is True and type(call.get("requested_steps")) is int,
            "Missing scheduled proposal count")
    require(depth in (4, 7), "Unknown draft depth")
    if next_depth is None:
        next_depth = depth
    require(next_depth in (4, 7), "Unknown next draft budget")
    if call["requested_steps"] == next_depth:
        return draft_evidence.classify(call, mode, depth+1)
    require(call["requested_steps"] == 0 and call["execution"] is None, "Unexpected draft path")
    n = call["num_reqs"]
    require(n > 0 and len(call["scheduled"]) == len(call["is_prefilling"]) == n
            and min(call["scheduled"]) > 0 and sum(call["scheduled"]) == call["width"] <= call["padded"]
            and any(call["is_prefilling"]) == call["has_prefill"], "Invalid context-only geometry")
    if all(call["is_prefilling"]) and call["draft_tokens"] == 0 and not call["decode_graph_eligible"]:
        return "context"
    require(not call["has_prefill"] and call["scheduled"] == [depth+1]*n and call["draft_tokens"] == depth*n
            and call["decode_graph_eligible"], "Unresolved mixed context-only call")
    return "terminal"


def check_calls(out, start, plan, groups, counters, capped):
    mode = plan["mode"]
    names = phases(groups)
    calls = rows(out / "draft-calls.jsonl")
    require(read(out / "draft-phase.json") == marker(start, names[-1]), "Missing final phase")
    seen, counts, sizes = [], Counter(), Counter()
    terminal, lifetime = Counter(), set()
    for seq, call in enumerate(calls):
        require(call["start_id"] == start and call["seq"] == seq and call["query_width"] == 8
                and call["speculator"] == "MiniDSparkSpeculator", "Stale worker or reordered call")
        kind = kind_of(call, mode)
        phase = call["phase"]
        if not seen or phase != seen[-1]:
            seen.append(phase)
        if call["width"] == 8 and call["num_reqs"] == 1 and call["execution"]:
            lifetime.add(call["execution"])
        if phase in names:
            require(not terminal[phase], "Unexpected proposal after final verification")
            if kind == "terminal":
                terminal[phase] = call["num_reqs"]
        if kind in ("serial", "batched"):
            counts[phase] += call["num_reqs"]
            sizes[phase] = max(sizes[phase], call["num_reqs"])
    expected = ["recovery", *names]
    require(seen in (expected, ["startup", *expected]) and counts["recovery"], "Missing live phases")
    for name, group, c, limits in zip(names, groups, counters, capped, strict=True):
        require(terminal[name] <= limits and sizes[name] == len(group)
                and counts[name] >= max(1, c["steps"]-terminal[name]), "Missing live verification")
    require(read(out / "draft-execution.json") == dict(speculator="MiniDSparkSpeculator",
            width=8, modes=sorted(lifetime)), "Wrong lifetime modes")


def inspect_engine(root, plan, arm, index, start, groups, *, record_graph=False, fusion_a=False):
    out = root / f"{arm}-{index}"
    config = trial(plan, arm)
    dispatch = read(out / "dispatch.json")
    worker = read(out / "worker-0.json")
    require(read(out / "trial.json") == config and read(out / "server-command.json") == serve.serve_command(config)
            and len(list(out.glob("worker-*.json"))) == 1
            and dispatch["workers"] == [worker] and dispatch["start_id"] == start
            and dispatch["engine"] == index and dispatch["mode_requested"] == plan["mode"]
            and dispatch["method"] == worker["method"] == arm and not dispatch["prefix_cache"]
            and worker["kv"] == "bfloat16" and worker["rank"] == 0 and worker["rocr"] == "0"
            and worker["site_sha256"] == plan["build"] and "MI210" in worker["device_name"]
            and worker["vllm"] == plan["vllm"] and worker["loop_passes"] == 3
            and worker["visits"] == [1]*6+[3]*12+[1]*6, "Wrong build or dispatch")
    if plan["source"] == "device":
        require(worker["formats"] == ["nvfp4"]*20 + ["mxfp8"]*4
                and worker["model"] == "cdna2.mini" and worker["experts"] == "cdna2_inkling.moe"
                and worker["activation"] == "nvfp4/mxfp8" and worker["fusion_enabled"] is fusion_a
                and (not fusion_a or (arm == "dspark" and worker.get("dspark_fusion") == worker["mini_fusion"] == "A"))
                and dispatch["device_name"] == worker["device_name"], "Unexpected native worker")
    return inspect_streams(out, plan, arm, start, groups, dispatch, record_graph=record_graph)


def verify_dispatch(out, arm, plan):
    # Fixed archives include the original two-argument controller.
    if "width_arm" in plan:
        spec_bench.verify_dispatch(out, arm, width_arm=plan["width_arm"])
    else:
        spec_bench.verify_dispatch(out, arm)


def inspect_streams(out, plan, arm, start, groups, dispatch, *, record_graph):
    """Shared proof reconstruction after the caller has checked the worker and command."""
    verify_dispatch(out, arm, plan)
    recovery = spec_bench.checked_recovery(out)
    devices = telemetry.summarize(rows(out / "hbm.jsonl"))
    require(len(devices) == 1, "Missing or ambiguous HBM evidence")
    hbm, = devices
    peak = hbm["sampled_peak_bytes"]
    require(peak > 0, "Missing HBM")
    spec = arm == "dspark"
    width = 8 if spec else 1
    if spec and "width_arm" in plan:
        from cdna2.mini_width import width as mini_width
        width = mini_width(plan["width_arm"]).verify + 1
    counters, outputs, values = [], [], []
    by_case = {}
    schedule = rows(out / "schedule.jsonl")
    evidence = rows(out / "batches.jsonl")
    require(len(evidence) == len(groups), "Incomplete engine")
    previous = 0
    for name, group, entry in zip(phases(groups), groups, evidence, strict=True):
        batch = entry["streams"]
        require(entry["phase"] == name and group == entry["cases"] and len(batch) == len(group), "Wrong order")
        frames = [stream(plan["cases"][k], row) for k, row in zip(group, batch, strict=True)]
        outputs.append([(r["output_token_ids"], r["finish"]) for r in batch])
        for key, answer in zip(group, outputs[-1], strict=True):
            require(by_case.setdefault(key, answer) == answer, "Unstable greedy repeat")
        first, last = entry["schedule"]
        require(previous <= first <= last <= len(schedule), "Bad scheduler bounds")
        previous = last
        overlap(batch, schedule[first:last], width)
        snapshots = [spec_bench.metrics((out / f"{name}-{part}.prom").read_text(encoding="utf8"), spec)
                     for part in ("before", "after")]
        c = delta(*snapshots, len(batch), spec, width_arm=plan.get("width_arm"))
        counters.append(c)
        if spec:
            # One anchor per request, then at most one correction or bonus
            # per verification. EOS and output caps may truncate the last step.
            emitted = sum(r["completion_tokens"] - 1 for r in batch)
            require(c["steps"] + c["accepted"] >= emitted, "Insufficient verification counters")
        if name.startswith("measured"):
            wall = max(r["end"] for r in batch) - min(r["start"] for r in batch)
            lengths = [r["completion_tokens"] for r in batch]
            metrics = dict(ttft_s=statistics.median(r["first"]-r["start"] for r in batch),
                           decode_tps=statistics.median((r["completion_tokens"]-1)/(r["last"]-r["first"])
                                                        for r in batch),
                           total_s=statistics.median(r["end"]-r["start"] for r in batch),
                           peak_hbm_bytes=peak, throughput_tps=sum(lengths)/wall)
            values.append((group, lengths, frames, metrics, c))
    proof = None
    if spec:
        from scripts.dspark_native_proof import verify_calls
        proof = verify_calls(out, start, plan, groups, counters, evidence)
    if plan["mode"] == "decode-graph":
        log = (out / "logs/server.log").read_bytes()
        offset = read(out / "offset.json")
        require(0 <= offset < len(log), "Missing measured graph window")
        counts = serve.graph_counts(log[offset:].decode(errors="replace"))
        minimum = (sum(c["steps"] for c in counters[3:]) if spec else
                   sum(n-1 for _, lengths, *_ in values for n in lengths))
        n = plan["concurrency"]
        require(counts.get(str(n*width), 0) > 0 and
                sum(i*counts.get(str(i*width), 0) for i in range(1, n+1)) >= minimum,
                "Insufficient measured FULL replay")
        if record_graph:
            dispatch.update(full_graph_counts=counts, graph_replay_verified=True)
            save(out / "dispatch.json", dispatch)
        require(dispatch.get("graph_replay_verified") is True and dispatch.get("full_graph_counts") == counts,
                "Changed native graph receipt")
    return (recovery, outputs), values, proof


def inventory(root):
    return {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*")
            if p.is_file() and p != root / "result.json"}


def reconstruct(root, plan, eager=None, *, record_graph=False, graph_only=False):
    require(graph_only is _graph_only(plan) and (not graph_only or eager is None),
            "Wrong graph-only comparison")
    require(plan["source"] in ("synthetic", "device"), "Unknown evidence origin")
    if plan["source"] == "device":
        require(plan["vllm"].split("+")[0] == runtime()["vllm"] and plan["controls"]["graph"]
                and plan["cases_sha256"] == digest(plan["cases"]) and plan["build"] != "synthetic",
                "Missing original controls or changed workloads")
    groups = cohorts(plan)
    order = rows(root / "order.jsonl")
    require([(s["arm"], s["index"]) for s in order] == list(ORDER)
            and len({s["start"] for s in order if s["start"]}) == 4, "Incomplete or reused engines")
    reference = None
    values, proofs = {}, []
    for s in order:
        arm, index = s["arm"], s["index"]
        observed, values[arm, index], proof = inspect_engine(root, plan, arm, index, s["start"], groups,
                                                            record_graph=record_graph)
        if arm == "dspark":
            proofs.append(proof)
        if reference is None:
            reference = observed
        require(observed == reference, f"ID, finish or recovery mismatch at {arm}-{index}")
    if plan["mode"] == "decode-graph" and not graph_only:
        require(eager is not None and eager["reference"] == digest(reference), "Changed eager outputs")
    pairs = []
    for i in (0, 1):
        for a, b in zip(values["none", i], values["dspark", i], strict=True):
            group, lengths, frames, _, _ = a
            counts = b[4]
            pairs.append(dict(workload="+".join(group), mode=plan["mode"], engine=i,
                              concurrency=len(group), lengths=lengths, frames=frames,
                              held_out=[plan["cases"][k]["held_out"] for k in group],
                              inputs=[len(plan["cases"][k]["input_ids"]) for k in group],
                              generated=lengths[0] if len(group) == 1 else None,
                              none=a[3], dspark=b[3], accepted_per_step=counts["accepted"]/counts["steps"],
                              counters=counts))
    result = dict(source=plan["source"], diagnostic=True, reference=digest(reference), evidence=inventory(root),
                  pairs=pairs, draft_proofs=proofs, eager_sha256=digest(eager) if eager else None)
    if graph_only:
        result["graph_only"] = True
    return result


def preceding(root, plan):
    if _graph_only(plan) or plan["mode"] == "eager":
        return None
    eager = root.parent / "eager"
    require(read(eager / "plan.json") == dict(plan, mode="eager"), "Mismatched eager plan")
    return verify(eager)


def verify(root, *, graph_only=False):
    root = Path(root)
    plan = read(root / "plan.json")
    require(graph_only is _graph_only(plan), "Wrong graph-only verification mode")
    result = reconstruct(root, plan, preceding(root, plan), graph_only=graph_only)
    saved = read(root / "result.json")
    require(result == saved and saved.get("graph_only", False) is graph_only, "Evidence changed")
    return result


def _wait_log_closed(log, timeout=15.0):
    """Wait for all inherited writable log descriptors before hashing evidence."""
    import fcntl  # Linux device driver only

    # serving() waits for the server leader, but its children may still write
    # stdout/stderr. A read lease on our own log requires zero open writers,
    # even idle ones. Closing the descriptor releases the lease immediately.
    deadline = time.monotonic() + timeout
    with log.open("rb") as reader:
        while True:
            try:
                fcntl.fcntl(reader, fcntl.F_SETLEASE, fcntl.F_RDLCK)
                return
            except BlockingIOError as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Server log still has open writers") from exc
                time.sleep(min(0.1, remaining))


def measure_start(root, plan, driver, groups, arm, index, start):
    """Record one engine, including recovery and all warmups, in a fresh directory."""
    out = root / f"{arm}-{index}"
    out.mkdir()
    run_engine(out, plan, driver, groups, arm, index, start)


def run_engine(out, plan, driver, groups, arm, index, start):
    cfg = trial(plan, arm)
    save(out / "trial.json", cfg)
    spec = arm == "dspark"
    if spec:
        draft_evidence.mark(out, start, "startup")
        dspark_observe.arm_native(out, start)
    with driver.engine(cfg, out, index) as dispatch:
        save(out / "dispatch.json", dict(dispatch, start_id=start))
        verify_dispatch(out, arm, plan)
        if spec:
            draft_evidence.mark(out, start, "recovery")
        driver.recovery(out)
        if spec:
            dspark_observe.wait_for_returns(out, "recovery")
        log = out / "logs/server.log"
        for phase, group in zip(phases(groups), groups, strict=True):
            if phase == "measured-0" and plan["mode"] == "decode-graph":
                driver.drain()
                save(out / "offset.json", log.stat().st_size)
            if spec:
                draft_evidence.mark(out, start, phase)
            before = driver.snapshot(out, phase+"-before", spec)
            first = len(rows(out / "schedule.jsonl"))
            streams = driver.batch([plan["cases"][key] for key in group])
            if spec:
                dspark_observe.wait_for_returns(out, phase, native_size=len(group))
            last = len(rows(out / "schedule.jsonl"))
            append(out / "batches.jsonl", dict(phase=phase, cases=group, streams=streams, schedule=[first, last]))
            after = driver.snapshot(out, phase+"-after", spec)
            delta(before, after, len(group), spec, width_arm=plan.get("width_arm"))
        if plan["mode"] == "decode-graph":
            driver.drain()
    if plan["source"] == "device":
        _wait_log_closed(log)


def run(root, plan, driver):
    groups = cohorts(plan)
    graph_only = _graph_only(plan)
    require(root.name == plan["mode"] and driver.source == plan["source"], "Wrong output or driver")
    eager = preceding(root, plan)
    root.mkdir(parents=True)
    save(root / "plan.json", plan)
    for arm, index in ORDER:
        start = uuid.uuid4().hex
        append(root / "order.jsonl", dict(arm=arm, index=index, start=start))
        measure_start(root, plan, driver, groups, arm, index, start)
    report = reconstruct(root, plan, eager, record_graph=True, graph_only=graph_only)
    save(root / "result.json", report)
    return verify(root, graph_only=graph_only)
