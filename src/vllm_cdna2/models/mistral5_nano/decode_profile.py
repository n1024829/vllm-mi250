"""Bounded M2.47 post-timing Kineto profile summary and trace cleanup."""

import hashlib
import json
import math
import tempfile
from collections import defaultdict
from pathlib import Path

MAX_TRACE_BYTES = 2 * 1024 * 1024 * 1024
MAX_EVENTS = 8_000_000
MAX_KERNELS = 2_000_000
TOP_KERNELS = 20
TOP_GAPS = 10
STEP_LABEL = "nano/decode_step"
WARMUP_OUTPUTS = 3
MAX_EMPTY_STEPS = 32


def family(name):
    lower = name.lower()
    if any(part in lower for part in ("attention", "flash", "paged", "fmha", "mla")):
        return "attention"
    if any(part in lower for part in ("gemm", "bgemm", "matmul", "gemv", "blas", "matvec")):
        return "gemm"
    if any(part in lower for part in ("moe", "expert", "topk", "sort", "align_block")):
        return "moe"
    if any(part in lower for part in ("memcpy", "memset", "copy", "transpose", "cat", "permute")):
        return "memory"
    if any(
        part in lower
        for part in ("silu", "sigmoid", "rms", "norm", "softmax", "reduce", "sum", "mul", "add", "exp")
    ):
        return "pointwise"
    return "other"


def _union(intervals):
    if not intervals:
        return 0.0, []
    merged = []
    gaps = []
    for start, end in sorted(intervals):
        if not merged:
            merged.append([start, end])
        elif start >= merged[-1][1]:
            if start > merged[-1][1]:
                gaps.append((merged[-1][1], start))
            merged.append([start, end])
        elif end > merged[-1][1]:
            merged[-1][1] = end
    busy = math.fsum(end - start for start, end in merged)
    return busy, gaps


def analyse_events(events, *, host_label=STEP_LABEL):
    if not isinstance(events, list):
        raise ValueError("Missing Kineto traceEvents list")
    if not events or len(events) > MAX_EVENTS:
        raise ValueError(f"Unexpected Kineto event count {len(events)} > {MAX_EVENTS}")
    kernels = []
    launches = {}
    annotations = []
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Malformed Kineto event")
        if event.get("ph") != "X":
            continue
        try:
            start = float(event["ts"])
            duration = float(event["dur"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Malformed Kineto interval") from exc
        if duration < 0 or not math.isfinite(start) or not math.isfinite(duration):
            raise ValueError("Invalid Kineto interval")
        if duration == 0:
            continue
        name = event.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError("Missing Kineto event name")
        category = event.get("cat")
        if not isinstance(category, str) or not category:
            raise ValueError("Missing Kineto event category")
        args = event.get("args", {})
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ValueError("Malformed Kineto event args")
        correlation = args.get("correlation")
        if category in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels.append((start, start + duration, name, correlation, category))
            if len(kernels) > MAX_KERNELS:
                raise ValueError(f"Too many Kineto device events {len(kernels)} > {MAX_KERNELS}")
        elif (
            category in ("cuda_runtime", "hip_runtime", "cuda_driver", "hip_driver")
            and correlation is not None
        ):
            launches[correlation] = (event.get("tid"), start, name)
        elif category == "user_annotation" and name == host_label:
            annotations.append((start, start + duration))
    if not kernels or len(annotations) != 1:
        raise ValueError("Expected exactly one labelled decode step with device activity")

    correlated = bool(launches) and any(correlation in launches for *_, correlation, _ in kernels)
    launch_mode = "correlated" if correlated else "graph-fallback"
    intervals = [(start, end) for start, end, *_ in kernels]
    busy, gaps = _union(intervals)
    first = min(start for start, _ in intervals)
    last = max(end for _, end in intervals)
    span = last - first
    gap_rows = sorted(
        ({"start_us": start - first, "duration_us": end - start} for start, end in gaps),
        key=lambda row: -row["duration_us"],
    )[:TOP_GAPS]

    names = defaultdict(list)
    buckets = defaultdict(list)
    grouped = defaultdict(list)
    for start, end, name, correlation, category in kernels:
        names[name].append(end - start)
        buckets[family(name)].append((start, end))
        if category != "kernel":
            groups = "memory"
        elif correlated:
            launch = launches.get(correlation)
            if launch is None:
                groups = "unattributed"
            else:
                launch_name = str(launch[2] or "launch")
                if any(token in launch_name.lower() for token in ("graph", "hipgraph", "cudagraph")):
                    groups = "graph-launch"
                else:
                    groups = "launch:" + launch_name
        else:
            groups = "graph-fallback"
        grouped[groups].append((start, end))

    families = {}
    for bucket, spans in sorted(buckets.items()):
        bucket_busy, _ = _union(spans)
        families[bucket] = {
            "launches": len(spans),
            "summed_us": math.fsum(end - start for start, end in spans),
            "busy_us": bucket_busy,
        }
    return {
        "available": True,
        "launch_mode": launch_mode,
        "kernel_count": len(kernels),
        "busy_us": busy,
        "kernel_span_us": span,
        "uncovered_us": span - busy,
        "gaps_us": span - busy,
        "gap_count": len(gaps),
        "max_gap_us": max((end - start for start, end in gaps), default=0.0),
        "gaps": gap_rows,
        "host_step_us": annotations[0][1] - annotations[0][0],
        "families": families,
        "groups": {
            name: {"launches": len(spans), "busy_us": _union(spans)[0]}
            for name, spans in sorted(grouped.items())
        },
        "top_kernels": sorted(
            (
                {
                    "kernel": name,
                    "launches": len(values),
                    "summed_us": math.fsum(values),
                }
                for name, values in names.items()
            ),
            key=lambda row: (-row["summed_us"], row["kernel"]),
        )[:TOP_KERNELS],
    }


def summary_from_path(path, *, host_label=STEP_LABEL):
    path = Path(path)
    size = path.stat().st_size
    if not 0 < size <= MAX_TRACE_BYTES:
        raise ValueError(f"Kineto trace size {size} outside bound {MAX_TRACE_BYTES}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed Kineto trace JSON") from exc
    events = data.get("traceEvents") if isinstance(data, dict) else None
    summary = analyse_events(events, host_label=host_label)
    summary["trace_sha256"] = digest
    summary["trace_bytes"] = size
    summary["diagnostic_only"] = True
    return summary


def unavailable(reason):
    text = str(reason).replace("\n", " ")[:240]
    return {"available": False, "reason": f"{type(reason).__name__}: {text}"}


def _consume_profile_rows(rows, tag, prompt, seen):
    if not isinstance(rows, list) or not rows:
        raise ValueError("Missing profiled output")
    if len(rows) != 1:
        raise ValueError("Unexpected profiled request output")
    seen = list(seen)
    row = rows[0]
    try:
        request_id = row.request_id
        prompt_ids = list(row.prompt_token_ids)
        outputs = row.outputs
    except (AttributeError, TypeError) as exc:
        raise ValueError("Malformed profiled output") from exc
    if request_id != tag or prompt_ids != list(prompt):
        raise ValueError("Unexpected profiled request output")
    if not outputs or len(outputs) != 1:
        raise ValueError("Missing profiled output")
    try:
        ids = list(outputs[0].token_ids)
    except (AttributeError, TypeError) as exc:
        raise ValueError("Malformed profiled output") from exc
    if not ids or any(type(token) is not int for token in ids):
        raise ValueError("Invalid profiled token ids")
    if ids[: len(seen)] != seen:
        raise ValueError("Unexpected profiled output prefix")
    return ids


def collect_warmup(step, active, consume, *, target=WARMUP_OUTPUTS, max_steps=None, max_empty=None):
    """Step an engine through asynchronous empty queue-fill steps safely.

    vLLM 0.35 async scheduling returns an empty output list while the batch
    queue fills. Empty steps are not accepted as progress: count bounded empty
    steps, require completed request outputs and stop only after ``target``
    verified token-progress outputs.
    """
    if max_empty is None:
        max_empty = MAX_EMPTY_STEPS
    if max_steps is None:
        max_steps = max_empty + target + 8
    seen = []
    empty_steps = 0
    output_steps = 0
    steps = 0
    while output_steps < target:
        if not active():
            raise ValueError("Profile request finished before decode step")
        if steps >= max_steps:
            raise ValueError("Profile step budget exhausted before decode step")
        rows = step()
        steps += 1
        if not isinstance(rows, list):
            raise ValueError("Missing profiled output")
        if not rows:
            empty_steps += 1
            if empty_steps > max_empty:
                raise ValueError("Too many empty engine steps")
            continue
        new_seen = consume(rows, seen)
        if len(new_seen) <= len(seen):
            raise ValueError("Warm-up step emitted no token")
        seen = new_seen
        output_steps += 1
    return seen, {"output_steps": output_steps, "empty_steps": empty_steps, "steps": steps}


def _consume_followup(step, active, consume, seen, *, max_empty=4, max_steps=8):
    """Verify the token produced by the batch executed during the profile step."""
    seen = list(seen)
    empty_steps = 0
    for _ in range(max_steps):
        if not active():
            return seen, {"verified": False, "finished": True, "empty_steps": empty_steps}
        rows = step()
        if not isinstance(rows, list):
            raise ValueError("Missing profiled output")
        if not rows:
            empty_steps += 1
            if empty_steps > max_empty:
                raise ValueError("Too many empty engine steps after profile")
            continue
        updated = consume(rows, seen)
        if len(updated) <= len(seen):
            raise ValueError("Profiled decode step emitted no token")
        return updated, {"verified": True, "finished": False, "empty_steps": empty_steps}
    raise ValueError("Profiled decode step did not yield a verified token")


def capture_step(engine, reset, tag, *, prompt, max_tokens=16):
    """Profile one graph-replayed decode step after timing and discard raw trace."""
    import torch

    from vllm_cdna2.models.mistral5_nano.qualification_worker import sampling

    budget = max(8, int(max_tokens))
    added = False
    try:
        profiler = torch.profiler
        if profiler.ProfilerActivity.CUDA not in profiler.supported_activities():
            raise RuntimeError("HIP activity tracing unavailable")
        reset()
        engine.add_request(tag, {"prompt_token_ids": list(prompt)}, sampling(budget, scored=False))
        added = True
        max_empty = max(MAX_EMPTY_STEPS, (len(prompt) + 511) // 512 + 8)
        # Prefill, then let the decode graph warm up and capture without tracing.
        # A graph already captured during timing simply replays these steps.
        seen, warmup = collect_warmup(
            engine.step,
            engine.has_unfinished_requests,
            lambda rows, current: _consume_profile_rows(rows, tag, prompt, current),
            max_steps=max_empty + budget + 8,
            max_empty=max_empty,
        )
        if not engine.has_unfinished_requests():
            raise ValueError("Profile request finished before decode step")
        with tempfile.TemporaryDirectory(prefix="nano-profile-") as folder:
            path = Path(folder) / "decode.trace.json"
            with profiler.profile(
                activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
                with_stack=False,
                record_shapes=False,
            ) as prof:
                with profiler.record_function(STEP_LABEL):
                    rows = engine.step()
                torch.cuda.synchronize()
            if not isinstance(rows, list) or not rows:
                raise ValueError("Profiled decode step returned no output")
            profiled = _consume_profile_rows(rows, tag, prompt, seen)
            if len(profiled) <= len(seen):
                raise ValueError("Profiled decode step emitted no token")
            followup = {"verified": False, "finished": not engine.has_unfinished_requests(), "empty_steps": 0}
            if engine.has_unfinished_requests():
                post, followup = _consume_followup(
                    engine.step,
                    engine.has_unfinished_requests,
                    lambda rows, current: _consume_profile_rows(rows, tag, prompt, current),
                    profiled,
                )
                if not followup["verified"]:
                    raise ValueError("Profiled decode step did not yield a verified token")
                followup["token_progress"] = len(post) - len(profiled)
            prof.export_chrome_trace(str(path))
            size = path.stat().st_size
            if not 0 < size <= MAX_TRACE_BYTES:
                raise ValueError(f"Kineto trace size {size} outside bound {MAX_TRACE_BYTES}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            events = json.loads(path.read_text(encoding="utf-8")).get("traceEvents")
        summary = analyse_events(events)
        summary["trace_sha256"] = digest
        summary["trace_bytes"] = size
        summary["diagnostic_only"] = True
        summary["decode_step_verified"] = True
        summary["profiled_token_progress"] = len(profiled) - len(seen)
        summary["warmup"] = warmup
        summary["followup"] = followup
        return summary
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return unavailable(exc)
    finally:
        abort = getattr(engine, "abort_request", None)
        if added and engine.has_unfinished_requests():
            if callable(abort):
                abort([tag])
            for _ in range(budget + 4):
                if not engine.has_unfinished_requests():
                    break
                engine.step()
            if engine.has_unfinished_requests() and callable(abort):
                abort([tag])
            if engine.has_unfinished_requests():
                raise RuntimeError("Profile request was left active")


def validate_profile(profile):
    if not isinstance(profile, dict):
        raise ValueError("Missing arm profile summary")
    available = profile.get("available")
    if available is False:
        reason = profile.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Unavailable profile must record a reason")
        if set(profile) - {"available", "reason"}:
            raise ValueError("Unavailable profile must not carry timing fields")
        return
    if available is not True:
        raise ValueError("Invalid profile availability")
    if profile.get("diagnostic_only") is not True:
        raise ValueError("Profile summary must be diagnostic only")
    required = (
        "trace_sha256",
        "trace_bytes",
        "launch_mode",
        "kernel_count",
        "busy_us",
        "kernel_span_us",
        "uncovered_us",
        "gaps_us",
        "gap_count",
        "max_gap_us",
        "gaps",
        "host_step_us",
        "families",
        "groups",
        "top_kernels",
    )
    if any(key not in profile for key in required):
        raise ValueError("Incomplete arm profile summary")
    digest = profile["trace_sha256"]
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid profile trace hash")
    if type(profile["trace_bytes"]) is not int or not 0 < profile["trace_bytes"] <= MAX_TRACE_BYTES:
        raise ValueError(f"Invalid profile trace size {profile['trace_bytes']} bound {MAX_TRACE_BYTES}")
    if profile["launch_mode"] not in ("correlated", "graph-fallback"):
        raise ValueError("Invalid profile launch mode")
    if type(profile["kernel_count"]) is not int or not 0 < profile["kernel_count"] <= MAX_KERNELS:
        raise ValueError("Invalid profile kernel count")
    for key in ("busy_us", "kernel_span_us", "uncovered_us", "gaps_us", "host_step_us"):
        value = profile[key]
        minimum = -1e-6 if key == "uncovered_us" else 0
        if type(value) not in (int, float) or not math.isfinite(value) or value < minimum:
            raise ValueError(f"Invalid profile {key}")
    if (
        profile["busy_us"] > profile["kernel_span_us"]
        or profile["kernel_span_us"] > profile["host_step_us"] * 1000
    ):
        raise ValueError("Invalid profile union bounds")
    if not isinstance(profile["families"], dict) or not profile["families"]:
        raise ValueError("Missing profile family buckets")
    for bucket, values in profile["families"].items():
        if not isinstance(bucket, str) or not isinstance(values, dict):
            raise ValueError("Invalid profile family")
        if not all(type(values.get(k)) in (int, float) for k in ("launches", "summed_us", "busy_us")):
            raise ValueError("Incomplete profile family")
    if not isinstance(profile["groups"], dict) or not profile["groups"]:
        raise ValueError("Missing profile launch groups")
    if not isinstance(profile["top_kernels"], list) or not 0 < len(profile["top_kernels"]) <= TOP_KERNELS:
        raise ValueError("Missing profile top kernels")
    if not isinstance(profile["gaps"], list) or len(profile["gaps"]) > TOP_GAPS:
        raise ValueError("Invalid profile gap rows")
    if type(profile["gap_count"]) is not int or profile["gap_count"] < len(profile["gaps"]):
        raise ValueError("Invalid profile gap count")
    if "decode_step_verified" in profile and profile["decode_step_verified"] is not True:
        raise ValueError("Profile decode step was not verified")
    if "warmup" in profile:
        warmup = profile["warmup"]
        if (
            not isinstance(warmup, dict)
            or type(warmup.get("output_steps")) is not int
            or warmup["output_steps"] < WARMUP_OUTPUTS
            or type(warmup.get("empty_steps")) is not int
            or warmup["empty_steps"] < 0
            or type(warmup.get("steps")) is not int
            or warmup["steps"] != warmup["output_steps"] + warmup["empty_steps"]
        ):
            raise ValueError("Invalid profile warmup evidence")
