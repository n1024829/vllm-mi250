"""Offline Kineto analysis for a single, separately profiled Mini decode.

Worker annotations cover target execute_model. DSpark may launch its query
graph later in sample_tokens. Only the separate scheduler and draft evidence
can establish which proposals were live. Kernel roles are name-based and
their summed durations can overlap. GPU timestamps need not lie inside the
host annotation that enqueued them.
"""

import gzip
import hashlib
import io
import json
import math
from pathlib import Path
import re
import zlib

from cdna2.profile import KERNEL_FILES, STEP
from cdna2.trace import category

KERNELS = set(KERNEL_FILES) | {"_markov_gate_kernel", "_mix_rmsnorm_kernel", "_add_softcap_kernel",
                               "_qk_norm_rope_kernel", "_silu_and_mul_kernel"}


ROLES = ("quantisation", "grouped", "linear", "attention", "draft", "routing", "other")
_RUNTIME = {"runtime", "cuda_runtime", "hip_runtime", "cuda_driver", "hip_driver"}
_LAUNCH = re.compile(r"(?:hip|cuda)GraphLaunch(?:_ptsz)?(?:_v\d+)?", re.I)
_LIMIT = 512 * 2**20  # Bound both the stored file and gzip expansion.


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _role(name):
    # The ordinary sampler also runs _combine_sampled_and_draft_tokens_kernel
    # and _get_num_sampled_and_rejected_kernel. Neither identifies draft work.
    lower = name.lower()
    if "combine_sampled_and_draft" in lower or "sampled_and_rejected" in lower:
        return "other"
    if any(tag in lower for tag in ("dspark", "markov", "draft", "speculat", "spec_decode", "mix_rmsnorm")):
        return "draft"
    if any(tag in lower for tag in ("split_combine", "gate_sink", "log_scaling_tau")):
        return "attention"
    return {"experts": "grouped", "projection": "linear", "attention": "attention",
            "quantisation": "quantisation", "routing/combine": "routing"}.get(category(name), "other")


def _load(root):
    directory = Path(root) / "traces"
    files = list(directory.glob("*.pt.trace.json*"))
    _require(not directory.is_symlink() and len(files) == 1, "Expected exactly one TP1 trace")
    path, = files
    _require(path.is_file() and not path.is_symlink() and path.name.startswith("decode_")
             and path.name.endswith((".pt.trace.json", ".pt.trace.json.gz")), "Expected a decode trace")
    _require(0 < path.stat().st_size <= _LIMIT, "Invalid trace size")
    payload = path.read_bytes()
    checksum = hashlib.sha256(payload).hexdigest()
    if path.suffix == ".gz":
        with gzip.GzipFile(fileobj=io.BytesIO(payload)) as stream:
            payload = stream.read(_LIMIT + 1)
        _require(len(payload) <= _LIMIT, "Trace expansion limit")
    document = json.loads(payload)
    events = document["traceEvents"]
    synthetic = document.get("synthetic", False)
    _require(isinstance(events, list) and type(synthetic) is bool, "Invalid Kineto events")
    return events, checksum, synthetic


def _time(event, key):
    value = event[key]
    _require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "Invalid trace time")
    return value


def _interval(event):
    start = _time(event, "ts")
    duration = _time(event, "dur")
    end = start + duration
    _require(math.isfinite(end) and end > start, "Invalid trace duration")
    return start, end


def _check_launches(windows, launches, method, steps):
    windows.sort()
    _require(len(windows) == steps and all(a[1] <= b[0] for a, b in zip(windows, windows[1:])),
             "Wrong number of decode steps or overlapping annotations")
    _require(len(launches) >= steps and (method == "dspark" or len(launches) == steps),
             "Unexpected graph launch count")
    # A count across the trace alone can hide a missed target step. Match
    # host launch timestamps and the issuing thread, never GPU kernel times.
    launches.sort()
    _require(launches[0] >= windows[0][0], "Graph launch before decode")
    i = 0
    for left, right in windows:
        while i < len(launches) and launches[i] < left:
            i += 1
        _require(i < len(launches) and launches[i] < right, "Missing graph launch in decode step")
        i += 1


def _summary(events, checksum, synthetic, method, steps, emitted):
    width = 1 if method == "none" else 8
    windows, launches, intervals = [], [], []
    threads, devices = set(), set()
    durations = {role: [] for role in ROLES}
    kernels = {}
    names = {}
    empty = 0
    for event in events:
        cat, name = event.get("cat"), event.get("name", "")
        if cat == "user_annotation" and name.startswith("execute_context_"):
            match = STEP.fullmatch(name)
            _require(event.get("ph") == "X" and match, "Invalid worker annotation")
            geometry = tuple(map(int, match.groups()))
            if geometry == (0, 0, 0, 0):
                empty += 1
                continue
            _require(geometry == (0, 0, 1, width), "Mixed, prefill or wrong decode width")
            windows.append(_interval(event))
            threads.add((event.get("pid"), event.get("tid")))
        elif cat in _RUNTIME and _LAUNCH.fullmatch(name):
            _require(event.get("ph") == "X", "Invalid graph launch")
            if "dur" in event:
                _time(event, "dur")
            launches.append(_time(event, "ts"))
            threads.add((event.get("pid"), event.get("tid")))
        elif cat == "kernel":
            _require(event.get("ph") == "X" and isinstance(name, str) and name.strip(), "Invalid GPU event")
            intervals.append(_interval(event))
            devices.add(event.get("pid"))
            if name not in names:
                names[name] = _role(name)
            durations[names[name]].append(event["dur"])
            kernel = name.removesuffix(".kd")
            if kernel in KERNELS:
                kernels.setdefault(kernel, []).append(event["dur"])
    _require(len(threads) == 1, "Expected a single worker thread")
    _require(len(devices) == 1 and intervals, "Expected timed GPU kernels on one device")
    _check_launches(windows, launches, method, steps)
    # Kineto uses microseconds. The union of kernel intervals measures
    # covered time, not utilisation. Gaps exclude the idle trace edges.
    intervals.sort()
    first, right = intervals[0]
    _require(first >= windows[0][0], "Kernel activity before decode")
    gaps = 0.0
    for left, end in intervals[1:]:
        gaps += max(0, left - right)
        right = max(right, end)
    span = (right - first) / 1000
    uncovered = gaps / 1000
    busy = span - uncovered
    sums = {role: math.fsum(values) / 1000 for role, values in durations.items()}
    total = math.fsum(sums.values())
    _require(total > 0 and busy > 0, "No measurable GPU activity")
    def stats(calls, ms):
        return dict(calls=calls, total_ms=ms, share_pct=100 * ms / total, ms_per_token=ms / emitted)

    roles = {role: stats(len(durations[role]), ms) for role, ms in sums.items()}
    matched = {name: stats(len(times), math.fsum(times)/1000) for name, times in kernels.items()}
    result = dict(method=method, synthetic=synthetic, steps=steps, emitted=emitted, width=width,
                  scheduled_tokens=width * steps, empty_steps=empty, graph_launches=len(launches),
                  scheduled_replays=steps, extra_launches=len(launches) - steps,
                  kernel_calls=len(intervals), kernel_ms=total, kernel_ms_per_token=total / emitted,
                  kernel_ms_per_step=total / steps, kernel_span_ms=span, busy_ms=busy,
                  uncovered_ms=uncovered, uncovered_pct=100 * uncovered / span,
                  overlap_ms=max(0.0, total - busy), busy_ms_per_token=busy / emitted,
                  uncovered_ms_per_token=uncovered / emitted, roles=roles, kernels=matched, trace_sha256=checksum)
    # Bound the public payload even when a private trace contains many names.
    _require(len(json.dumps(result, allow_nan=False)) < 8192, "Oversized trace summary")
    return result


def summarize(root, method, *, steps, emitted):
    """Rebuild aggregate timings from one arm and an externally verified FULL count."""
    _require(method in ("none", "dspark") and type(steps) is int and type(emitted) is int
             and 0 < emitted <= 127 and (steps == emitted if method == "none" else steps * 8 >= emitted),
             "Invalid decode method, steps or emitted tokens")
    try:
        return _summary(*_load(root), method, steps, emitted)
    except (AttributeError, KeyError, TypeError, OSError, EOFError, OverflowError, zlib.error) as exc:
        raise ValueError("Invalid Kineto decode evidence") from exc


def fake_trace(root, method, steps):
    """Write a deterministic synthetic trace to a fresh offline rehearsal directory."""
    _require(method in ("none", "dspark") and type(steps) is int and steps > 0, "Invalid synthetic profile")
    directory = Path(root) / "traces"
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "decode_synthetic.pt.trace.json"
    width = 1 if method == "none" else 8
    events = []
    for i in range(steps):
        offset = 100 * i
        events.append(dict(ph="X", cat="user_annotation", ts=offset, dur=20,
                           name=f"execute_context_0(0)_generation_1({width})"))
        events.append(dict(ph="X", cat="cuda_runtime", ts=offset + 2, dur=1, name="hipGraphLaunch"))
        for k, name in enumerate(("_quantize_rows", "_grouped_mm", "_k_group_kernel", "_rel_attention_kernel")):
            events.append(dict(ph="X", cat="kernel", ts=offset + 5 + 10*k, dur=8, name=name))
        if method == "dspark" and i < steps - 1:
            events.append(dict(ph="X", cat="cuda_runtime", ts=offset + 45, dur=1, name="hipGraphLaunch"))
            events.append(dict(ph="X", cat="kernel", ts=offset + 60, dur=10, name="_markov_step"))
    with path.open("x", encoding="utf-8") as stream:
        json.dump(dict(traceEvents=events, synthetic=True), stream)
    return path
