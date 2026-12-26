"""Bounded prompt-prefill event attribution (diagnostic only; never timed)."""

import math
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

from vllm_cdna2.io import read, save, sha

MAX_TRACE_BYTES = 2 * 1024 * 1024 * 1024
MAX_EVENTS = 8_000_000
MAX_KERNELS = 2_000_000
BUDGET = 512
PROMPT_LENGTHS = (511, 512, 513, 2048, 2049, 3968, 4088)
PHASES = ("target", "gdp", "attention", "conv_rms", "routed_ffn")
PREFIX = "nano/prefill/"


def chunks(length, budget=BUDGET):
    """Return the scheduled prefill chunk sizes for one request."""
    if type(length) is not int or length <= 0:
        raise ValueError("Expected a positive prompt length")
    if type(budget) is not int or budget <= 0:
        raise ValueError("Expected a positive chunk budget")
    return tuple(min(budget, length - start) for start in range(0, length, budget))


def expected(length, budget=BUDGET):
    """Chunk geometry plus the ordered prefill dispatch count."""
    sizes = chunks(length, budget)
    optimized = sum(size > 16 for size in sizes)
    return {
        "prompt_length": length,
        "budget": budget,
        "chunks": list(sizes),
        "chunk_count": len(sizes),
        "optimized_chunks": optimized,
        "gdp_dispatches": 32 * optimized,
        "attention_dispatches": 8 * optimized,
        "prefill_dispatches": 40 * optimized,
        "prefill_count": 40 * optimized,
    }


def label(chunk, phase):
    if type(chunk) is not int or chunk < 0:
        raise ValueError("Expected a non-negative prefill chunk index")
    if phase not in PHASES:
        raise ValueError("Unknown prefill profile phase")
    return f"{PREFIX}chunk-{chunk}/{phase}"


def union(intervals):
    end, total = -math.inf, 0.0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def _parse_label(name):
    rest = name.removeprefix(PREFIX)
    chunk, sep, phase = rest.partition("/")
    if not sep or not chunk.startswith("chunk-") or phase not in PHASES:
        raise ValueError(f"Invalid prefill span label: {name}")
    raw = chunk[6:]
    if not raw.isdigit():
        raise ValueError(f"Invalid prefill span label: {name}")
    return int(raw), phase


def analyse(events, length, budget=BUDGET):
    """Attribute asynchronous kernels to prefill chunk and phase spans."""
    info = expected(length, budget)
    if not isinstance(events, list) or not events:
        raise ValueError("Expected prefill kernel activity")
    if len(events) > MAX_EVENTS:
        raise ValueError(f"Unexpected Kineto event count {len(events)} > {MAX_EVENTS}")
    spans = []
    launches = {}
    kernels = []
    for event in events:
        if not isinstance(event, dict):
            raise ValueError("Malformed Kineto event")
        if event.get("ph") != "X":
            continue
        try:
            a = float(event["ts"])
            duration = float(event["dur"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Malformed Kineto interval") from exc
        if duration < 0 or not math.isfinite(a) or not math.isfinite(duration):
            raise ValueError("Invalid timestamp")
        if duration == 0:
            continue
        b = a + duration
        cat, name = event.get("cat"), event.get("name")
        if not isinstance(cat, str) or not cat or not isinstance(name, str) or not name:
            raise ValueError("Malformed Kineto event")
        args = event.get("args", {})
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise ValueError("Malformed Kineto event args")
        correlation = args.get("correlation")
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels.append((a, b, name, correlation))
            if len(kernels) > MAX_KERNELS:
                raise ValueError(f"Too many Kineto device events {len(kernels)} > {MAX_KERNELS}")
        elif cat in ("cuda_runtime", "hip_runtime", "cuda_driver", "hip_driver") and correlation is not None:
            if "tid" not in event:
                raise ValueError("Malformed Kineto launch event")
            launches[correlation] = (event["tid"], a)
        elif cat == "user_annotation" and name.startswith(PREFIX):
            if "tid" not in event:
                raise ValueError("Malformed Kineto annotation")
            chunk, phase = _parse_label(name)
            spans.append((event["tid"], a, b, chunk, phase, name))
    if not kernels:
        raise ValueError("Expected prefill kernel activity")
    found = sorted({chunk for _, _, _, chunk, _, _ in spans})
    want = list(range(info["chunk_count"]))
    if found != want:
        raise ValueError(f"Expected {info['chunk_count']} prefill chunks, found {found}")
    for chunk in want:
        targets = [span for span in spans if span[3] == chunk and span[4] == "target"]
        if len(targets) != 1:
            raise ValueError(f"Expected one target span for prefill chunk {chunk}")

    # Host spans by thread for innermost-launch attribution.
    by_thread = {}
    host = {chunk: {phase: [] for phase in PHASES} for chunk in want}
    for tid, a, b, chunk, phase, _ in spans:
        by_thread.setdefault(tid, []).append((a, b, chunk, phase))
        host[chunk][phase].append((a, b))

    busy = {chunk: {phase: [] for phase in PHASES} for chunk in want}
    counts = {chunk: {phase: 0 for phase in PHASES} for chunk in want}
    names = {}
    launch_counts = {}
    outside = []
    for a, b, name, key in kernels:
        tid, ts = launches.get(key, (None, 0))
        candidates = [
            (hi - lo, chunk, phase) for lo, hi, chunk, phase in by_thread.get(tid, ()) if lo <= ts < hi
        ]
        names[name] = names.get(name, 0) + (b - a)
        launch_counts[name] = launch_counts.get(name, 0) + 1
        if not candidates:
            outside.append((a, b))
            continue
        _, chunk, phase = min(candidates)
        busy[chunk][phase].append((a, b))
        counts[chunk][phase] += 1

    chunk_rows = []
    for chunk, size in enumerate(info["chunks"]):
        phases = {}
        for phase in PHASES:
            phases[phase] = {
                "host_us": union(host[chunk][phase]),
                "busy_us": union(busy[chunk][phase]),
                "launches": counts[chunk][phase],
            }
        chunk_rows.append({"chunk": chunk, "rows": size, "phases": phases})
    phase_summary = {}
    for phase in PHASES:
        intervals = [item for chunk in want for item in busy[chunk][phase]]
        phase_summary[phase] = {
            "host_us": union([item for chunk in want for item in host[chunk][phase]]),
            "busy_us": union(intervals),
            "launches": sum(counts[chunk][phase] for chunk in want),
        }
    target_spans = [span for span in spans if span[4] == "target"]
    host_span = max(span[2] for span in target_spans) - min(span[1] for span in target_spans)
    busy_total = union((a, b) for a, b, _, _ in kernels)
    span = max(b for _, b, _, _ in kernels) - min(a for a, _, _, _ in kernels)
    return {
        "diagnostic_only": True,
        "excluded_from_timing": True,
        "prompt_length": length,
        "budget": budget,
        "expected": info,
        "chunk_count": len(want),
        "chunks": chunk_rows,
        "phases": phase_summary,
        "kernel_count": len(kernels),
        "busy_us": busy_total,
        "kernel_span_us": span,
        "uncovered_us": span - busy_total,
        "host_prefill_us": host_span,
        "outside": {"launches": len(outside), "busy_us": union(outside)},
        "top_kernels": sorted(
            [dict(kernel=k, launches=launch_counts[k], summed_us=math.fsum([v])) for k, v in names.items()],
            key=lambda row: -row["summed_us"],
        )[:20],
    }


@contextmanager
def record_request(out, *, length, budget=BUDGET):
    """Profile one prompt request; caller must exclude it from timing."""
    import torch

    from vllm_cdna2.models.mistral5_nano import model, prefill_profile
    from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables

    info = expected(length, budget)
    profiler = torch.profiler
    if profiler.ProfilerActivity.CUDA not in profiler.supported_activities():
        raise RuntimeError("HIP activity tracing unavailable")
    state = {"chunk": None, "rows": []}

    def scoped(original, phase):
        @wraps(original)
        def call(*args, **kwargs):
            chunk = state["chunk"]
            if chunk is None:
                return original(*args, **kwargs)
            with profiler.record_function(label(chunk, phase)):
                return original(*args, **kwargs)

        return call

    original_target = model.target

    @wraps(original_target)
    def target(w, embeddings, lookup, reduce):
        rows = len(embeddings)
        chunk = len(state["rows"])
        if state["chunk"] is None and chunk < info["chunk_count"]:
            if rows != info["chunks"][chunk]:
                raise ValueError(f"Unexpected prefill chunk {chunk}: {rows} rows != {info['chunks'][chunk]}")
            with profiler.record_function(label(chunk, "target")):
                state["chunk"] = chunk
                try:
                    result = original_target(w, embeddings, lookup, reduce)
                finally:
                    state["chunk"] = None
            state["rows"].append(rows)
            return result
        return original_target(w, embeddings, lookup, reduce)

    owned = [
        (model, "target", target),
        (model, "gdp", scoped(model.gdp, "gdp")),
        (model, "attention", scoped(model.attention, "attention")),
        (model, "ffn", scoped(model.ffn, "routed_ffn")),
        (model, "routed", scoped(model.routed, "routed_ffn")),
        (Tables, "_mix", scoped(Tables._mix, "conv_rms")),
        (Tables, "_readout", scoped(Tables._readout, "conv_rms")),
    ]
    torch.cuda.synchronize()
    with ExitStack() as stack:
        for owner, name, replacement in owned:
            stack.enter_context(patch.object(owner, name, replacement))
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
            with_stack=False,
            record_shapes=False,
        ) as prof:
            yield
            torch.cuda.synchronize()
    if state["rows"] != info["chunks"]:
        raise ValueError(f"Expected prefill rows {info['chunks']}, observed {state['rows']}")
    trace = out / "prefill.private.json"
    prof.export_chrome_trace(str(trace))
    size = trace.stat().st_size
    if not 0 < size <= MAX_TRACE_BYTES:
        raise ValueError(f"Kineto trace size {size} outside bound {MAX_TRACE_BYTES}")
    summary = dict(
        trace_sha256=sha(trace), **prefill_profile.analyse(read(trace)["traceEvents"], length, budget)
    )
    save(out / "prefill_profile.json", summary)
