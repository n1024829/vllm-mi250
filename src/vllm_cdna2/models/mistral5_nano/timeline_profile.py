"""Bounded Nano prefill/decode phase timeline analysis and byte estimates.

Kineto traces are diagnostic only. Raw traces are hashed and discarded by the
runtime helpers; summaries carry kernel attribution, host gaps, explicit
shape/dtype byte estimates and no measured hardware-counter claims.
"""

import hashlib
import json
import math
import tempfile
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import cache, wraps
from pathlib import Path
from unittest.mock import patch

from vllm_cdna2.models.mistral5_nano import prefill_profile

MAX_TRACE_BYTES = 2 * 1024 * 1024 * 1024
MAX_EVENTS = 8_000_000
MAX_KERNELS = 2_000_000
TOP_KERNELS = 20
ROCM_BUFFER_OPS = ("__amd_rocclr_copyBuffer.kd", "__amd_rocclr_fillBufferUnAligned.kd")
TOP_GAPS = 10
MAX_CONTEXT = 4096
MIN_DECODE_BUDGET = 8
STEP_LABEL = "nano/decode_step"
PREFILL_STEP_LABEL = "nano/prefill_step"
COMPONENT_PREFIX = "nano/component/"
COMPONENTS = (
    "projections",
    "gdp",
    "sparse_attention",
    "routing",
    "mxfp4_experts",
    "vocabulary_head",
    "conv_rms",
    "other",
    "unattributed",
)
PHASE_COMPONENTS = {
    "target": "other",
    "gdp": "gdp",
    "attention": "sparse_attention",
    "conv_rms": "conv_rms",
    "routed_ffn": "other",
}
HARDWARE_COUNTERS = {
    "measured": False,
    "reason": "ROCm Kineto traces expose kernel timing, not hardware performance counters",
}
TRAFFIC_LIMITS = (
    "Shape/dtype byte estimates only; not measured hardware counters. "
    "Weights are counted once per scheduled row (or per selected expert) because the "
    "ordered row kernels expose a row grid; L2/Infinity cache reuse, padding, allocator "
    "scratch, memory transactions/alignment and overlap are not modelled. Practical "
    "traffic is an upper bound on HBM bytes for cache-resident small weights."
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _close(left, right):
    return math.isclose(left, right, rel_tol=1e-9, abs_tol=1e-6)


def _at_most(value, bound):
    return value <= bound or _close(value, bound)


def component_label(name):
    if name not in COMPONENTS or name == "unattributed":
        raise ValueError(f"Unknown Nano profile component: {name}")
    return COMPONENT_PREFIX + name


def _parse_component(name):
    rest = name.removeprefix(COMPONENT_PREFIX)
    if rest not in COMPONENTS or rest == "unattributed":
        raise ValueError(f"Invalid component span label: {name}")
    return rest


def _parse_phase(name):
    rest = name.removeprefix(prefill_profile.PREFIX)
    chunk, sep, phase = rest.partition("/")
    if not sep or not chunk.startswith("chunk-") or phase not in prefill_profile.PHASES:
        raise ValueError(f"Invalid prefill span label: {name}")
    raw = chunk[6:]
    if not raw.isdigit():
        raise ValueError(f"Invalid prefill span label: {name}")
    return int(raw), phase


def classify_kernel(name):
    """Deterministic fallback for replay kernels without capture annotations."""
    lower = name.lower()
    if any(
        token in lower
        for token in (
            "_expert",
            "expert_four",
            "expert_stream",
            "expert_pairs",
            "expert_block",
            "partial_w2",
            "mxfp4",
            "moe_align",
        )
    ):
        return "mxfp4_experts"
    if any(token in lower for token in ("router_logits", "ordered_route", "router_kernel", "fused_router")):
        return "routing"
    if any(
        token in lower
        for token in (
            "launch_index",
            "store_rows",
            "attention",
            "flash",
            "paged",
            "fmha",
            "indexer",
            "_unpack",
            "_product",
            "attn",
            "sparse",
        )
    ):
        return "sparse_attention"
    if any(
        token in lower
        for token in (
            "_chunk",
            "gdp",
            "recurrent",
            "_step",
            "_normalize",
            "conv_silu",
        )
    ):
        return "gdp"
    if any(token in lower for token in ("gated_rms", "_rms_scale", "rms_norm", "residual", "layer_norm")):
        return "conv_rms"
    if any(token in lower for token in ("lm_head", "logits", "output_head", "vocab", "weighted_fp8")):
        return "vocabulary_head"
    if any(
        token in lower
        for token in (
            "ordered_mv",
            "_projection",
            "gemv",
            "gemm",
            "bgemm",
            "matmul",
            "matvec",
            "blas",
            "linear",
            ".mm",
        )
    ):
        return "projections"
    if any(token in lower for token in ("silu", "sigmoid", "softmax", "reduce", "sum", "copy", "memcpy")):
        return "conv_rms"
    return "unattributed"


def union(intervals):
    end, total = -math.inf, 0.0
    gaps = []
    for start, stop in sorted(intervals):
        if start > end and end != -math.inf:
            gaps.append((end, start))
        if stop > end:
            total += stop - max(start, end)
            end = stop
    return total, gaps


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def _parse_events(events):
    require(isinstance(events, list), "Missing Kineto traceEvents list")
    require(
        bool(events) and len(events) <= MAX_EVENTS,
        f"Unexpected Kineto event count {len(events)} > {MAX_EVENTS}",
    )
    kernels = []
    launches = {}
    annotations = []
    components = []
    phases = []
    for event in events:
        require(isinstance(event, dict), "Malformed Kineto event")
        if event.get("ph") != "X":
            continue
        try:
            start = float(event["ts"])
            duration = float(event["dur"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("Malformed Kineto interval") from exc
        require(duration >= 0 and math.isfinite(start) and math.isfinite(duration), "Invalid Kineto interval")
        if duration == 0:
            continue
        name = event.get("name")
        require(isinstance(name, str) and name, "Missing Kineto event name")
        category = event.get("cat")
        require(isinstance(category, str) and category, "Missing Kineto event category")
        args = event.get("args", {})
        if args is None:
            args = {}
        require(isinstance(args, dict), "Malformed Kineto event args")
        correlation = args.get("correlation")
        if category in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels.append((start, start + duration, name, correlation, category))
            require(
                len(kernels) <= MAX_KERNELS,
                f"Too many Kineto device events {len(kernels)} > {MAX_KERNELS}",
            )
        elif (
            category in ("cuda_runtime", "hip_runtime", "cuda_driver", "hip_driver")
            and correlation is not None
        ):
            launches[correlation] = (event.get("tid"), start, name)
        elif category == "user_annotation":
            if name == STEP_LABEL or name == PREFILL_STEP_LABEL:
                annotations.append((event.get("tid"), start, start + duration, name))
            elif name.startswith(COMPONENT_PREFIX):
                components.append((event.get("tid"), start, start + duration, _parse_component(name)))
            elif name.startswith(prefill_profile.PREFIX):
                phases.append((event.get("tid"), start, start + duration, _parse_phase(name)))
    return kernels, launches, annotations, components, phases


def _innermost(spans, tid, ts):
    matches = [(hi - lo, payload) for span_tid, lo, hi, payload in spans if span_tid == tid and lo <= ts < hi]
    return min(matches)[1] if matches else None


def validate_traffic_estimates(traffic, label):
    require(isinstance(traffic, dict), f"Missing traffic estimate limits: {label}")
    require(
        traffic.get("method") == "shape-dtype-estimate"
        and traffic.get("measured_hardware_counters") is False
        and traffic.get("limits") == TRAFFIC_LIMITS,
        f"Invalid traffic estimate limits: {label}",
    )


def compute_sequence_digest(names):
    compute = [name for name in names if name not in ROCM_BUFFER_OPS]
    return hashlib.sha256(json.dumps(compute).encode()).hexdigest()


def validate_buffer_counts(sequence, positions):
    """Allow only the observed two fills becoming replay copies in job 12502."""
    copies, fills = ROCM_BUFFER_OPS
    delta = tuple(len(positions[op]) - sum(name == op for name, _ in sequence) for op in (copies, fills))
    require(delta in ((0, 0), (2, -2)), f"Kernel sequence mismatch in ROCm buffer counts: {delta}")


def analyse_events(
    events,
    *,
    mode,
    length=None,
    budget=prefill_profile.BUDGET,
    host_label=None,
    mapping=None,
    emit_sequence=False,
    sequence=None,
):
    """Attribute one bounded prefill/decode/capture trace summary."""
    require(mode in ("prefill", "decode", "capture"), "Unknown profile mode")
    require(type(emit_sequence) is bool, "Invalid kernel sequence flag")
    if host_label is None:
        host_label = PREFILL_STEP_LABEL if mode == "prefill" else STEP_LABEL
    kernels, launches, annotations, components, phases = _parse_events(events)
    require(bool(kernels), "Expected GPU device activity in trace")
    # Kineto can serialize device records out of timestamp order. Compare
    # execution order on both sides, keeping the launch correlation attached.
    if emit_sequence or sequence is not None:
        kernels.sort(key=lambda kernel: kernel[0])
        # Runtime transfers can interleave differently with graph execution.
        # Keep their intervals and original positions. Compare counts per name.
        buffer_positions = {name: [] for name in ROCM_BUFFER_OPS}
        for index, kernel in enumerate(kernels):
            if kernel[2] in buffer_positions:
                buffer_positions[kernel[2]].append(index)
        kernels.sort(key=lambda kernel: kernel[2] if kernel[2] in buffer_positions else "")
    sequence_aligned = False
    template_components = []
    if sequence is not None:
        require(
            isinstance(sequence, (list, tuple)) and len(sequence) == len(kernels),
            f"Kernel sequence length mismatch: {len(kernels)} kernels vs template "
            f"{len(sequence) if isinstance(sequence, (list, tuple)) else 'non-list'}",
        )
        for index, (item, kernel) in enumerate(zip(sequence, kernels, strict=True)):
            require(
                isinstance(item, (list, tuple))
                and len(item) == 2
                and isinstance(item[0], str)
                and item[0]
                and item[1] in COMPONENTS,
                f"Malformed kernel sequence template at index {index}",
            )
            if item[0] in ROCM_BUFFER_OPS and kernel[2] in ROCM_BUFFER_OPS:
                require(item[1] == "other", "Invalid buffer attribution")
            elif item[0] != kernel[2]:
                raise ValueError(
                    f"Kernel sequence mismatch at index {index} of {len(kernels)}: "
                    f"trace {kernel[2][:75]!r} != template {item[0][:75]!r}"
                )
            template_components.append(item[1])
        validate_buffer_counts(sequence, buffer_positions)
        sequence_aligned = True
    labelled = [span for span in annotations if span[3] == host_label]
    require(len(labelled) == 1, f"Expected one labelled {host_label} step with device activity")
    host_tid, host_start, host_end, _ = labelled[0]
    host_step_us = host_end - host_start
    require(host_step_us > 0, "Invalid host step span")
    if mode == "prefill":
        require(length is not None, "Missing prefill prompt length")
        info = prefill_profile.expected(length, budget)
        found = sorted({item[3][0] for item in phases})
        want = list(range(info["chunk_count"]))
        require(found == want, f"Expected {info['chunk_count']} prefill chunks, found {found}")
        for chunk in want:
            targets = [item for item in phases if item[3] == (chunk, "target")]
            require(len(targets) == 1, f"Expected one target span for prefill chunk {chunk}")
    else:
        info = None

    if mapping is not None:
        require(isinstance(mapping, dict), "Malformed kernel mapping")
        clean_mapping = {}
        for name, component in mapping.items():
            require(isinstance(name, str) and name, "Malformed kernel mapping name")
            require(component in COMPONENTS, "Malformed kernel mapping component")
            clean_mapping[name] = component
        mapping = clean_mapping

    component_intervals = defaultdict(list)
    phase_busy = defaultdict(list)
    launch_counts = defaultdict(int)
    phase_launches = defaultdict(int)
    kernel_times = defaultdict(list)
    outside = []
    correlated_count = 0
    mapped_capture = {}
    mapping_conflicts = set()
    phase_host = defaultdict(list)
    for item in phases:
        phase_host[item[3]].append((item[1], item[2]))
    phase_chunk_host = defaultdict(list)
    for chunk in range(info["chunk_count"]) if info else ():
        for phase in prefill_profile.PHASES:
            phase_chunk_host[chunk][phase] if False else None

    ordered_components = []
    for index, (start, stop, name, correlation, category) in enumerate(kernels):
        launch = launches.get(correlation) if correlation is not None else None
        explicit = None
        phase_key = None
        if launch is not None:
            correlated_count += 1
            tid, ts = launch[0], launch[1]
            explicit = _innermost(components, tid, ts)
            if mode == "prefill":
                phase_key = _innermost(phases, tid, ts)
        if mode == "prefill" and phase_key is None:
            outside.append((start, stop))
        component = explicit
        if component is None and mapping is not None:
            component = mapping.get(name)
        if component is None and mode == "prefill" and phase_key is not None:
            component = PHASE_COMPONENTS[phase_key[1]]
        if component is None:
            classified = classify_kernel(name)
            component = classified if classified != "unattributed" else "unattributed"
        if sequence_aligned:
            component = template_components[index]
        if (emit_sequence or sequence_aligned) and name in ROCM_BUFFER_OPS:
            component = "other"
            explicit = None
        if explicit is not None:
            previous = mapped_capture.get(name)
            if previous is not None and previous != explicit:
                mapping_conflicts.add(name)
            else:
                mapped_capture[name] = explicit
        ordered_components.append(component)
        component_intervals[component].append((start, stop))
        launch_counts[component] += 1
        kernel_times[name].append(stop - start)
        if phase_key is not None:
            key = (phase_key[0], phase_key[1])
            phase_busy[key].append((start, stop))
            phase_launches[key] += 1

    intervals = [(start, stop) for start, stop, *_ in kernels]
    busy_us, gaps = union(intervals)
    first = min(start for start, _ in intervals)
    last = max(stop for _, stop in intervals)
    span = last - first
    summed_us = math.fsum(stop - start for start, stop, *_ in kernels)
    gap_rows = sorted(
        ({"start_us": start - first, "duration_us": stop - start} for start, stop in gaps),
        key=lambda row: -row["duration_us"],
    )[:TOP_GAPS]
    mapping_conflicts = sorted(mapping_conflicts)
    if mapping is not None:
        kernel_mapping = dict(sorted(mapping.items()))
    else:
        kernel_mapping = {
            name: ("unattributed" if name in mapping_conflicts else value)
            for name, value in sorted(mapped_capture.items())
        }

    components_summary = {}
    for component in COMPONENTS:
        spans = component_intervals.get(component, [])
        busy, _ = union(spans) if spans else (0.0, [])
        summed = math.fsum(stop - start for start, stop in spans)
        components_summary[component] = {
            "launches": len(spans),
            "summed_us": summed,
            "busy_us": busy,
            "summed_ms": summed / 1000.0,
            "busy_ms": busy / 1000.0,
            "share_of_host": summed / host_step_us if host_step_us else 0.0,
            "share_of_kernel_sum": summed / summed_us if summed_us else 0.0,
            "share_of_busy": busy / busy_us if busy_us else 0.0,
        }

    families = {}
    by_family = defaultdict(list)
    for start, stop, name, correlation, category in kernels:
        lower = name.lower()
        if any(part in lower for part in ("attention", "flash", "paged", "fmha", "mla", "indexer")):
            bucket = "attention"
        elif any(part in lower for part in ("gemm", "bgemm", "matmul", "gemv", "blas", "matvec")):
            bucket = "gemm"
        elif any(part in lower for part in ("moe", "expert", "topk", "sort", "align_block")):
            bucket = "moe"
        elif any(part in lower for part in ("memcpy", "memset", "copy", "transpose", "cat", "permute")):
            bucket = "memory"
        elif any(part in lower for part in ("silu", "sigmoid", "rms", "norm", "softmax", "reduce", "sum")):
            bucket = "pointwise"
        else:
            bucket = "other"
        by_family[bucket].append((start, stop))
    for bucket, spans in sorted(by_family.items()):
        busy, _ = union(spans)
        families[bucket] = {
            "launches": len(spans),
            "summed_us": math.fsum(stop - start for start, stop in spans),
            "busy_us": busy,
        }

    summary = {
        "available": True,
        "diagnostic_only": True,
        "excluded_from_timing": True,
        "mode": mode,
        "host_label": host_label,
        "host_step_us": host_step_us,
        "host_step_ms": host_step_us / 1000.0,
        "kernel_count": len(kernels),
        "busy_us": busy_us,
        "busy_ms": busy_us / 1000.0,
        "kernel_span_us": span,
        "kernel_span_ms": span / 1000.0,
        "summed_us": summed_us,
        "summed_ms": summed_us / 1000.0,
        "overlap_us": max(0.0, summed_us - busy_us),
        "overlap_ms": max(0.0, summed_us - busy_us) / 1000.0,
        "uncovered_us": span - busy_us,
        "uncovered_ms": (span - busy_us) / 1000.0,
        "gaps_us": span - busy_us,
        "gap_count": len(gaps),
        "max_gap_us": max((stop - start for start, stop in gaps), default=0.0),
        "gaps": gap_rows,
        "components": components_summary,
        "families": families,
        "top_kernels": sorted(
            (
                {
                    "kernel": name,
                    "launches": len(values),
                    "summed_us": math.fsum(values),
                }
                for name, values in kernel_times.items()
            ),
            key=lambda row: (-row["summed_us"], row["kernel"]),
        )[:TOP_KERNELS],
        "launch_mode": "correlated" if correlated_count else "name-fallback",
        "correlated_kernels": correlated_count,
        "kernel_mapping": kernel_mapping,
        "mapping_conflicts": mapping_conflicts,
        "hardware_counters": dict(HARDWARE_COUNTERS),
        "traffic_estimates": {
            "method": "shape-dtype-estimate",
            "measured_hardware_counters": False,
            "limits": TRAFFIC_LIMITS,
        },
    }
    if emit_sequence or sequence_aligned:
        summary["buffer_positions"] = buffer_positions
        summary["buffer_summed_us"] = {op: math.fsum(kernel_times.get(op, ())) for op in ROCM_BUFFER_OPS}
        summary["compute_sequence_sha256"] = compute_sequence_digest(k[2] for k in kernels)
    if emit_sequence:
        summary["kernel_sequence"] = [
            [name, component]
            for (_, _, name, _, _), component in zip(kernels, ordered_components, strict=True)
        ]
    if sequence_aligned:
        summary["sequence_aligned"] = True
        summary["mapping_source"] = "capture-sequence"
    elif mode == "decode":
        summary["sequence_aligned"] = False
    if mode == "prefill":
        chunk_rows = []
        phase_summary = {}
        for chunk, rows in enumerate(info["chunks"]):
            phases_row = {}
            for phase in prefill_profile.PHASES:
                host_spans = phase_host.get((chunk, phase), [])
                spans = phase_busy.get((chunk, phase), [])
                busy, _ = union(spans) if spans else (0.0, [])
                phases_row[phase] = {
                    "host_us": union(host_spans)[0] if host_spans else 0.0,
                    "busy_us": busy,
                    "launches": phase_launches.get((chunk, phase), 0),
                }
            chunk_rows.append({"chunk": chunk, "rows": rows, "phases": phases_row})
        for phase in prefill_profile.PHASES:
            host_spans = [
                span for (chunk, name), values in phase_host.items() if name == phase for span in values
            ]
            spans = [span for (chunk, name), values in phase_busy.items() if name == phase for span in values]
            busy, _ = union(spans) if spans else (0.0, [])
            phase_summary[phase] = {
                "host_us": union(host_spans)[0] if host_spans else 0.0,
                "busy_us": busy,
                "launches": sum(
                    phase_launches.get((chunk, phase), 0) for chunk in range(info["chunk_count"])
                ),
            }
        target_spans = [item for item in phases if item[3][1] == "target"]
        host_prefill_us = max(item[2] for item in target_spans) - min(item[1] for item in target_spans)
        for phase, values in phase_summary.items():
            values["host_ms"] = values["host_us"] / 1000.0
            values["busy_ms"] = values["busy_us"] / 1000.0
        for chunk in chunk_rows:
            for values in chunk["phases"].values():
                values["host_ms"] = values["host_us"] / 1000.0
                values["busy_ms"] = values["busy_us"] / 1000.0
        summary.update(
            prompt_length=length,
            budget=budget,
            expected=info,
            chunk_count=info["chunk_count"],
            chunks=chunk_rows,
            phases=phase_summary,
            host_prefill_us=host_prefill_us,
            host_prefill_ms=host_prefill_us / 1000.0,
            outside={"launches": len(outside), "busy_us": union(outside)[0] if outside else 0.0},
        )
    else:
        summary["outside"] = {"launches": 0, "busy_us": 0.0}
    return summary


def summary_from_path(path, **kwargs):
    path = Path(path)
    size = path.stat().st_size
    require(0 < size <= MAX_TRACE_BYTES, f"Kineto trace size {size} outside bound {MAX_TRACE_BYTES}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Malformed Kineto trace JSON") from exc
    events = data.get("traceEvents") if isinstance(data, dict) else None
    summary = analyse_events(events, **kwargs)
    summary["trace_sha256"] = digest
    summary["trace_bytes"] = size
    return summary


def unavailable(reason):
    text = str(reason).replace("\n", " ")[:240]
    return {"available": False, "reason": f"{type(reason).__name__}: {text}"}


GRAPH_CAPTURE_FIELDS = {"captures", "host_seconds", "total_ms", "steps"}
CAPTURE_STEP_FIELDS = {"step", "seconds", "replay_delta", "body_calls", "token_progress"}


def validate_graph_capture(capture):
    """Validate capture host-time and per-step replay/token evidence."""
    require(
        isinstance(capture, dict) and set(capture) == GRAPH_CAPTURE_FIELDS, "Invalid graph capture evidence"
    )
    captures = capture["captures"]
    require(type(captures) is int and captures > 0, "Invalid graph capture count")
    host_seconds = capture["host_seconds"]
    require(
        isinstance(host_seconds, list)
        and len(host_seconds) == captures
        and all(_number(value) and value > 0 for value in host_seconds),
        "Invalid graph capture host seconds",
    )
    total_ms = capture["total_ms"]
    require(
        _number(total_ms) and total_ms > 0 and _close(total_ms, 1000.0 * math.fsum(host_seconds)),
        "Inconsistent graph capture total",
    )
    steps = capture["steps"]
    require(isinstance(steps, list) and 1 <= len(steps) <= captures, "Invalid graph capture steps")
    flat_seconds = []
    last_step = -1
    for row in steps:
        require(
            isinstance(row, dict) and set(row) == CAPTURE_STEP_FIELDS,
            "Invalid graph capture step fields",
        )
        step = row["step"]
        require(type(step) is int and step >= 0 and step > last_step, "Invalid graph capture step index")
        last_step = step
        seconds = row["seconds"]
        require(
            isinstance(seconds, list) and seconds and all(_number(value) and value > 0 for value in seconds),
            "Invalid graph capture step seconds",
        )
        replay_delta = row["replay_delta"]
        require(type(replay_delta) is int and replay_delta >= 1, "Invalid graph capture replay delta")
        body_calls = row["body_calls"]
        require(type(body_calls) is int and body_calls >= 0, "Invalid graph capture body calls")
        token_progress = row["token_progress"]
        require(type(token_progress) is int and token_progress >= 0, "Invalid graph capture token progress")
        flat_seconds.extend(seconds)
    require(flat_seconds == host_seconds, "Inconsistent graph capture step seconds")
    require(
        len(flat_seconds) == captures and _close(1000.0 * math.fsum(flat_seconds), total_ms),
        "Inconsistent graph capture step sum",
    )


def decode_profile_budget(prompt_length, max_tokens=16):
    """Clamp the diagnostic decode budget to the frozen 4,096-token context."""
    require(type(prompt_length) is int and 0 < prompt_length <= MAX_CONTEXT, "Invalid profile prompt length")
    require(type(max_tokens) is int and max_tokens > 0, "Invalid profile max_tokens")
    remaining = MAX_CONTEXT - prompt_length
    require(remaining >= MIN_DECODE_BUDGET, f"Insufficient decode profile context: {remaining} tokens")
    require(max_tokens >= MIN_DECODE_BUDGET, f"Insufficient decode profile budget: {max_tokens} tokens")
    return min(max_tokens, remaining), remaining


# ---------------------------------------------------------------------------
# Shape/dtype traffic estimates
# ---------------------------------------------------------------------------


def _dtype_bytes(dtype):
    return {"BF16": 2, "F32": 4, "U8": 1}[dtype]


def _product(shape):
    value = 1
    for item in shape:
        value *= item
    return value


@cache
def _model_weight_breakdown():
    from vllm_cdna2.models.mistral5_nano import layout

    layers = {i: (kind, moe) for i, kind, moe in layout.layers()}
    totals = {name: 0 for name in ("projections", "routing", "gdp", "conv_rms", "vocabulary_head")}
    # weights.stream packs each scaled matrix and its exponents into one-byte
    # tensors. Unscaled BF16 projections keep their original representation.
    scaled = {k.removesuffix(".qscale_weight") for k, _ in layout.schema() if k.endswith(".qscale_weight")}
    projection_io = 0
    experts = {}
    expert_seen = set()
    for key, (dtype, shape, _axis) in layout.schema():
        size = _product(shape) * _dtype_bytes(dtype)
        if ".experts." in key:
            param = key.split(".experts.", 1)[1].split(".", 1)[1]
            if param not in expert_seen:
                expert_seen.add(param)
                experts[param] = size
            continue
        if key == "output.weight":
            totals["vocabulary_head"] += size
            continue
        if key == "tok_embeddings.weight":
            continue
        if not key.startswith("layers."):
            totals["conv_rms"] += size
            continue
        _, index, tail = key.split(".", 2)
        layer = int(index)
        kind, _moe = layers[layer]
        if tail == "gate.weight" or tail == "router_biases":
            totals["routing"] += size
            continue
        if tail.startswith("attention.decay."):
            totals["gdp"] += size
            continue
        projection = False
        if kind == "M" and tail.startswith("attention."):
            part = tail.removeprefix("attention.").split(".", 1)[0]
            projection = part in {"wq", "wk", "wv", "w_beta", "w_decay", "wo_gate", "wo"}
        elif kind == "*" and tail.startswith("attention."):
            rest = tail.removeprefix("attention.").split(".")
            projection = rest[0] in {"wq", "wk", "wv", "wo"} or (
                rest[0] == "indexer" and len(rest) > 1 and rest[1] in {"wq_b", "wk", "weights_proj"}
            )
        elif any(
            part in tail
            for part in (
                "shared_experts.",
                "ffn.ffn.",
                "routed_expert_down_proj",
                "routed_expert_up_proj",
            )
        ):
            projection = True
        if projection:
            if key.rsplit(".", 1)[0] in scaled:
                size = _product(shape)
            totals["projections"] += size
            if tail.endswith(".weight"):
                out_dim, in_dim = shape
                projection_io += (in_dim + out_dim) * 2
        else:
            totals["conv_rms"] += size
    return {
        "projections_weight_per_row": totals["projections"],
        "projections_io_per_row": projection_io,
        "routing_weight_per_row": totals["routing"],
        "gdp_weight_per_row": totals["gdp"],
        "conv_rms_weight_per_row": totals["conv_rms"],
        "vocabulary_head_weight": totals["vocabulary_head"],
        "expert_bytes": sum(experts.values()),
        "moe_layers": sum(1 for _, _, moe in layout.layers() if moe),
        "gdp_layers": sum(1 for _, kind, _ in layout.layers() if kind == "M"),
        "sparse_layers": sum(1 for _, kind, _ in layout.layers() if kind == "*"),
        "total_layers": sum(1 for _ in layout.layers()),
    }


def estimate_traffic(
    *, stage, prompt_length, emitted_tokens=1, context_length=None, budget=prefill_profile.BUDGET
):
    """Explicit shape/dtype operand-byte estimates for the six cost buckets."""
    require(stage in ("prefill", "decode"), "Unknown profile stage")
    require(type(prompt_length) is int and prompt_length > 0, "Invalid prompt length")
    require(type(emitted_tokens) is int and 0 <= emitted_tokens <= 4096, "Invalid emitted token count")
    if context_length is None:
        context_length = prompt_length + (0 if stage == "prefill" else 1)
    require(type(context_length) is int and 0 < context_length <= 1048576, "Invalid context length")
    data = _model_weight_breakdown()
    moe_layers = data["moe_layers"]
    gdp_layers = data["gdp_layers"]
    sparse_layers = data["sparse_layers"]
    state_bytes = 24 * 64 * 128 * 4  # FP32 GDP memory per recurrent layer
    page_row_bytes = 660  # sparse page: index/v + scales + KV per token per sparse layer
    kv_selected_bytes = 528  # FP32-unpacked logical KV row bytes per selected position (saved packed 528)
    top = 2048

    components = {name: 0 for name in COMPONENTS}
    if stage == "decode":
        rows = 1
        chunks = 1
        per_chunk_rows = [1]
    else:
        chunks_list = prefill_profile.chunks(prompt_length, budget)
        chunks = len(chunks_list)
        per_chunk_rows = list(chunks_list)
        rows = prompt_length

    # Dense projections: one row-grid weight read plus input/output operands per row.
    components["projections"] += rows * (data["projections_weight_per_row"] + data["projections_io_per_row"])
    # Every routed layer emits 512 FP32 logits, ten int32 IDs and ten FP32 gains.
    components["routing"] += rows * (data["routing_weight_per_row"] + moe_layers * (512 * 4 + 10 * 8))
    components["vocabulary_head"] += emitted_tokens * (data["vocabulary_head_weight"] + 262144 * 4 + 3072 * 2)
    # MXFP4 routed experts: 10 selected experts per token per MoE layer.
    components["mxfp4_experts"] += rows * 10 * moe_layers * data["expert_bytes"]
    # The serial ordered recurrence reads and writes for decay, then reads
    # twice and writes once per update, then reads once for the output.
    # A fused prefill chunk keeps the matrix live across rows. Count logical
    # kernel operands only, excluding page gather/scatter and cache effects.
    transfers = sum(2 if 16 < n <= 512 else 12 * n for n in per_chunk_rows)
    per_row_io = (3072 + 9216) * (2 + 4) + (3072 + 9216 + 4608 + 24 * 64) * 2
    components["gdp"] += gdp_layers * (transfers * state_bytes + rows * per_row_io)
    # Sparse attention cache writes, index scan above TOP, selected KV reads and FP32 scratch.
    sparse_bytes = 0
    for chunk_index, chunk_rows in enumerate(per_chunk_rows):
        start = 0 if stage == "decode" else sum(per_chunk_rows[:chunk_index])
        end = context_length if stage == "decode" else min(prompt_length, start + chunk_rows)
        chunk_kv = chunk_rows * page_row_bytes
        width = 8 * ((end + 7) // 8)
        index_scan = 0 if end <= top else chunk_rows * (132 * width + width * 4)
        selected = min(top, 1 << (max(16, end) - 1).bit_length())
        kv_read = chunk_rows * (min(end, top) * kv_selected_bytes)
        scratch_rows = min(64, chunk_rows) if stage == "prefill" else chunk_rows
        scratch = scratch_rows * selected * 256 * 4 * 4  # unpack scores/values plus score tensor traffic
        sparse_bytes += sparse_layers * (chunk_kv + index_scan + kv_read + scratch)
    components["sparse_attention"] += sparse_bytes
    # Residual wide streams read/write per block per row plus norm/readout parameters.
    components["conv_rms"] += rows * (
        data["conv_rms_weight_per_row"] + (data["total_layers"] * 2 * 3 * 3072 * 2)
    )
    components["other"] = 0
    components["unattributed"] = 0
    return {
        "method": "shape-dtype-estimate",
        "measured_hardware_counters": False,
        "stage": stage,
        "prompt_length": prompt_length,
        "context_length": context_length,
        "chunks": chunks,
        "emitted_tokens": emitted_tokens,
        "components": components,
        "projection_layout": "packed-mxfp8",
        "expert_bytes_per_slot": data["expert_bytes"],
        "moe_layers": moe_layers,
        "gdp_layers": gdp_layers,
        "sparse_layers": sparse_layers,
        "limits": TRAFFIC_LIMITS,
    }


def rank_components(summary, *, reduction=0.25):
    """Rank measured kernel components by direct-step time saving potential."""
    require(
        isinstance(summary, dict) and summary.get("available") is True, "Missing available profile summary"
    )
    host = summary.get("host_step_us")
    require(_number(host) and host > 0, "Invalid host step time")
    rows = []
    for name, values in summary["components"].items():
        require(isinstance(values, dict), "Malformed component summary")
        summed = values.get("summed_us", 0.0)
        busy = values.get("busy_us", 0.0)
        rows.append(
            {
                "component": name,
                "launches": values.get("launches", 0),
                "summed_us": summed,
                "busy_us": busy,
                "summed_ms": summed / 1000.0,
                "busy_ms": busy / 1000.0,
                "saving_25pct_summed_ms": reduction * summed / 1000.0,
                "saving_25pct_busy_ms": reduction * busy / 1000.0,
                "share_of_host_summed": summed / host,
                "share_of_host_busy": busy / host,
                "saving_25pct_summed_us": reduction * summed,
                "saving_25pct_busy_us": reduction * busy,
                "saving_25pct_host_pct": 100.0 * reduction * busy / host,
            }
        )
    rows.sort(key=lambda row: (-row["busy_us"], -row["summed_us"], row["component"]))
    return rows


def validate_summary(summary, *, mode, require_mapping=False):
    require(isinstance(summary, dict), "Missing profile summary")
    if summary.get("available") is False:
        reason = summary.get("reason")
        require(isinstance(reason, str) and reason.strip(), "Unavailable profile must record a reason")
        require(set(summary) == {"available", "reason"}, "Unavailable profile carries extra fields")
        return
    require(summary.get("available") is True, "Invalid profile availability")
    require(
        summary.get("diagnostic_only") is True and summary.get("excluded_from_timing") is True,
        "Profile must be diagnostic only",
    )
    require(summary.get("mode") == mode, "Profile mode mismatch")
    digest = summary.get("trace_sha256")
    require(
        isinstance(digest, str) and len(digest) == 64 and all(c in "0123456789abcdef" for c in digest),
        "Invalid profile trace hash",
    )
    trace_bytes = summary.get("trace_bytes")
    require(
        type(trace_bytes) is int and 0 < trace_bytes <= MAX_TRACE_BYTES,
        f"Invalid profile trace size {trace_bytes} bound {MAX_TRACE_BYTES}",
    )
    for key in (
        "host_step_us",
        "host_step_ms",
        "busy_us",
        "busy_ms",
        "kernel_span_us",
        "kernel_span_ms",
        "summed_us",
        "summed_ms",
        "overlap_us",
        "overlap_ms",
        "uncovered_us",
        "uncovered_ms",
        "gaps_us",
        "max_gap_us",
    ):
        value = summary.get(key)
        require(_number(value) and value >= 0, f"Invalid profile {key}")
    require(summary["host_step_us"] > 0, "Invalid host step time")
    require(
        type(summary.get("kernel_count")) is int and 0 < summary["kernel_count"] <= MAX_KERNELS,
        "Invalid kernel count",
    )
    require(summary["busy_us"] <= summary["summed_us"] + 1e-6, "Invalid kernel union bounds")
    require(summary["busy_us"] <= summary["kernel_span_us"] + 1e-6, "Invalid kernel span bounds")
    require(
        _close(summary["overlap_us"], max(0.0, summary["summed_us"] - summary["busy_us"])),
        "Invalid overlap",
    )
    for base in ("host_step", "busy", "kernel_span", "summed", "overlap", "uncovered"):
        require(
            _close(summary[f"{base}_ms"], summary[f"{base}_us"] / 1000.0),
            f"Inconsistent profile {base}_ms",
        )
    expected_gap = summary["kernel_span_us"] - summary["busy_us"]
    require(_close(summary["uncovered_us"], expected_gap), "Inconsistent profile uncovered_us")
    require(
        _close(summary["gaps_us"], expected_gap) and _close(summary["gaps_us"], summary["uncovered_us"]),
        "Inconsistent profile gaps_us",
    )
    gaps = summary.get("gaps")
    require(isinstance(gaps, list) and len(gaps) <= TOP_GAPS, "Invalid gap rows")
    gap_count = summary.get("gap_count")
    require(type(gap_count) is int and gap_count >= len(gaps), "Invalid gap count")
    require(_at_most(summary["max_gap_us"], summary["gaps_us"]), "Inconsistent profile max_gap_us")
    if gap_count == 0:
        require(not gaps and _close(summary["max_gap_us"], 0.0), "Inconsistent profile gap rows")
    else:
        require(bool(gaps) and len(gaps) == min(gap_count, TOP_GAPS), "Invalid gap rows")
        for row in gaps:
            require(
                isinstance(row, dict)
                and set(row) == {"start_us", "duration_us"}
                and _number(row["start_us"])
                and row["start_us"] >= 0
                and _number(row["duration_us"])
                and row["duration_us"] > 0,
                "Invalid gap rows",
            )
            require(_at_most(row["duration_us"], summary["max_gap_us"]), "Inconsistent profile gap rows")
        require(_close(gaps[0]["duration_us"], summary["max_gap_us"]), "Inconsistent profile gap rows")
    require(isinstance(summary.get("components"), dict), "Missing component breakdown")
    require(set(summary["components"]) == set(COMPONENTS), "Incomplete component breakdown")
    total_launches = 0
    component_summed = []
    for name, values in summary["components"].items():
        require(isinstance(values, dict), f"Invalid component {name}")
        for key in (
            "launches",
            "summed_us",
            "busy_us",
            "summed_ms",
            "busy_ms",
            "share_of_host",
            "share_of_kernel_sum",
            "share_of_busy",
        ):
            require(_number(values.get(key)) and values[key] >= 0, f"Invalid component {name}/{key}")
        require(type(values["launches"]) is int, f"Invalid component launches: {name}")
        if values["launches"] == 0:
            require(
                _close(values["summed_us"], 0.0) and _close(values["busy_us"], 0.0),
                f"Invalid component {name} zero-launch activity",
            )
        else:
            require(
                values["summed_us"] > 0 and values["busy_us"] > 0,
                f"Invalid component {name} missing activity",
            )
        require(
            _at_most(values["busy_us"], values["summed_us"]),
            f"Invalid component {name} busy bounds",
        )
        require(
            _at_most(values["busy_us"], summary["busy_us"]),
            f"Invalid component {name} global busy bounds",
        )
        require(
            _close(values["summed_ms"], values["summed_us"] / 1000.0)
            and _close(values["busy_ms"], values["busy_us"] / 1000.0),
            f"Inconsistent component {name} ms timing",
        )
        total_launches += values["launches"]
        component_summed.append(values["summed_us"])
    require(total_launches == summary["kernel_count"], "Component launch count mismatch")
    require(_close(math.fsum(component_summed), summary["summed_us"]), "Component summed time mismatch")
    for name, values in summary["components"].items():
        require(
            _close(values["share_of_host"], values["summed_us"] / summary["host_step_us"]),
            f"Inconsistent component {name}/share_of_host",
        )
        require(
            _close(
                values["share_of_kernel_sum"],
                values["summed_us"] / summary["summed_us"] if summary["summed_us"] else 0.0,
            ),
            f"Inconsistent component {name}/share_of_kernel_sum",
        )
        require(
            _close(
                values["share_of_busy"],
                values["busy_us"] / summary["busy_us"] if summary["busy_us"] else 0.0,
            ),
            f"Inconsistent component {name}/share_of_busy",
        )
    families = summary.get("families")
    require(isinstance(families, dict) and families, "Missing family buckets")
    family_launches = 0
    family_summed = []
    for name, values in families.items():
        require(isinstance(name, str) and name and isinstance(values, dict), "Invalid family bucket")
        require(set(values) == {"launches", "summed_us", "busy_us"}, "Invalid family bucket")
        for key in ("launches", "summed_us", "busy_us"):
            require(_number(values[key]) and values[key] >= 0, "Invalid family bucket")
        require(type(values["launches"]) is int and values["launches"] > 0, "Invalid family bucket")
        require(
            _at_most(values["busy_us"], values["summed_us"]),
            f"Invalid family {name} busy bounds",
        )
        require(
            _at_most(values["busy_us"], summary["busy_us"]),
            f"Invalid family {name} global busy bounds",
        )
        family_launches += values["launches"]
        family_summed.append(values["summed_us"])
    require(family_launches == summary["kernel_count"], "Family launch count mismatch")
    require(_close(math.fsum(family_summed), summary["summed_us"]), "Family summed time mismatch")
    top_kernels = summary.get("top_kernels")
    require(
        isinstance(top_kernels, list) and top_kernels and len(top_kernels) <= TOP_KERNELS,
        "Missing top kernels",
    )
    top_launches = 0
    top_summed = []
    for row in top_kernels:
        require(
            isinstance(row, dict) and set(row) == {"kernel", "launches", "summed_us"},
            "Invalid top kernel row",
        )
        require(isinstance(row["kernel"], str) and row["kernel"], "Invalid top kernel row")
        require(type(row["launches"]) is int and row["launches"] > 0, "Invalid top kernel row")
        require(_number(row["summed_us"]) and row["summed_us"] > 0, "Invalid top kernel row")
        require(_at_most(row["summed_us"], summary["summed_us"]), "Inconsistent top kernel row")
        top_launches += row["launches"]
        top_summed.append(row["summed_us"])
    require(top_launches <= summary["kernel_count"], "Inconsistent top kernel launches")
    require(_at_most(math.fsum(top_summed), summary["summed_us"]), "Inconsistent top kernel time")
    require(summary.get("hardware_counters") == HARDWARE_COUNTERS, "Invalid counter declaration")
    validate_traffic_estimates(summary.get("traffic_estimates"), "profile summary")
    mapping = summary.get("kernel_mapping")
    require(isinstance(mapping, dict), "Missing kernel mapping")
    for name, component in mapping.items():
        require(isinstance(name, str) and name and component in COMPONENTS, "Invalid kernel mapping entry")
    if require_mapping:
        require(bool(mapping), "Missing capture kernel mapping for replay attribution")
    conflicts = summary.get("mapping_conflicts")
    require(isinstance(conflicts, list), "Missing mapping conflicts")
    require(
        all(isinstance(name, str) and name for name in conflicts) and conflicts == sorted(set(conflicts)),
        "Invalid mapping conflicts",
    )
    for name in conflicts:
        require(
            mapping.get(name) == "unattributed", f"Conflicting kernel mapping is not unattributed: {name}"
        )
    if "buffer_positions" in summary:
        positions = summary["buffer_positions"]
        require(
            isinstance(positions, dict) and set(positions) == set(ROCM_BUFFER_OPS),
            "Invalid buffer operation names",
        )
        seen = set()
        for indices in positions.values():
            require(
                isinstance(indices, list)
                and all(type(i) is int and 0 <= i < summary["kernel_count"] for i in indices)
                and indices == sorted(set(indices))
                and seen.isdisjoint(indices),
                "Invalid buffer operation positions",
            )
            seen.update(indices)
        times = summary.get("buffer_summed_us")
        require(
            isinstance(times, dict)
            and set(times) == set(positions)
            and all(_number(t) and t >= 0 and bool(t) == bool(positions[op]) for op, t in times.items())
            and _at_most(math.fsum(times.values()), summary["components"]["other"]["summed_us"]),
            "Invalid ROCm buffer durations",
        )
    if "kernel_sequence" in summary:
        kernel_sequence = summary["kernel_sequence"]
        require(
            isinstance(kernel_sequence, list) and len(kernel_sequence) == summary["kernel_count"],
            "Invalid kernel sequence",
        )
        sequence_counts = defaultdict(int)
        for entry in kernel_sequence:
            require(
                isinstance(entry, list)
                and len(entry) == 2
                and isinstance(entry[0], str)
                and entry[0]
                and entry[1] in COMPONENTS,
                "Invalid kernel sequence entry",
            )
            sequence_counts[entry[1]] += 1
        for name in COMPONENTS:
            require(
                sequence_counts.get(name, 0) == summary["components"][name]["launches"],
                f"Inconsistent kernel sequence counts: {name}",
            )
    if "sequence_aligned" in summary:
        require(type(summary["sequence_aligned"]) is bool, "Invalid sequence alignment marker")
        if summary["sequence_aligned"]:
            require(
                summary.get("mapping_source") == "capture-sequence",
                "Invalid sequence mapping source",
            )
    if mode == "prefill":
        require("phases" in summary and "chunks" in summary, "Missing prefill phase breakdown")
        chunks = summary["chunks"]
        phases = summary["phases"]
        length = summary.get("prompt_length")
        budget = summary.get("budget")
        require(type(length) is int and length > 0, "Invalid prefill prompt length")
        require(type(budget) is int and budget > 0, "Invalid prefill budget")
        expected_geometry = prefill_profile.expected(length, budget)
        require(summary.get("expected") == expected_geometry, "Inconsistent prefill expected geometry")
        require(
            summary.get("chunk_count") == expected_geometry["chunk_count"],
            "Inconsistent prefill expected chunk count",
        )
        require(
            summary.get("chunk_count") == len(chunks) and summary["chunk_count"] > 0,
            "Missing prefill chunks",
        )
        require(
            isinstance(phases, dict) and set(phases) == set(prefill_profile.PHASES),
            "Missing prefill phase breakdown",
        )
        host_prefill_us = summary.get("host_prefill_us")
        host_prefill_ms = summary.get("host_prefill_ms")
        require(_number(host_prefill_us) and host_prefill_us >= 0, "Invalid prefill host time")
        require(
            _number(host_prefill_ms) and _close(host_prefill_ms, host_prefill_us / 1000.0),
            "Inconsistent prefill host time",
        )
        phase_launches = {}
        for name, values in phases.items():
            require(isinstance(values, dict), f"Invalid prefill phase {name}")
            for key in ("host_us", "busy_us", "host_ms", "busy_ms", "launches"):
                require(_number(values.get(key)) and values[key] >= 0, f"Invalid prefill phase {name}/{key}")
            require(type(values["launches"]) is int, f"Invalid prefill phase launches: {name}")
            if values["launches"] == 0:
                require(
                    _close(values["busy_us"], 0.0),
                    f"Invalid prefill phase {name} zero-launch activity",
                )
            else:
                require(values["busy_us"] > 0, f"Invalid prefill phase {name} missing activity")
            require(
                _at_most(values["busy_us"], summary["busy_us"]),
                f"Invalid prefill phase {name} global busy bounds",
            )
            require(
                _close(values["host_ms"], values["host_us"] / 1000.0)
                and _close(values["busy_ms"], values["busy_us"] / 1000.0),
                f"Inconsistent prefill phase {name} ms timing",
            )
            phase_launches[name] = values["launches"]
        require(isinstance(chunks, list) and len(chunks) == summary["chunk_count"], "Missing prefill chunks")
        chunk_launches = dict.fromkeys(prefill_profile.PHASES, 0)
        for index, chunk in enumerate(chunks):
            require(isinstance(chunk, dict), f"Invalid prefill chunk {index}")
            require(chunk.get("chunk") == index, f"Invalid prefill chunk index: {index}")
            require(
                type(chunk.get("rows")) is int and chunk["rows"] > 0,
                f"Invalid prefill chunk rows: {index}",
            )
            require(
                chunk["rows"] == expected_geometry["chunks"][index],
                f"Inconsistent prefill chunk rows: {index}",
            )
            chunk_phases = chunk.get("phases")
            require(
                isinstance(chunk_phases, dict) and set(chunk_phases) == set(prefill_profile.PHASES),
                f"Missing prefill chunk phases: {index}",
            )
            for name, values in chunk_phases.items():
                require(isinstance(values, dict), f"Invalid prefill chunk phase {index}/{name}")
                for key in ("host_us", "busy_us", "host_ms", "busy_ms", "launches"):
                    require(
                        _number(values.get(key)) and values[key] >= 0,
                        f"Invalid prefill chunk phase {index}/{name}/{key}",
                    )
                require(
                    type(values["launches"]) is int,
                    f"Invalid prefill chunk phase launches: {index}/{name}",
                )
                if values["launches"] == 0:
                    require(
                        _close(values["busy_us"], 0.0),
                        f"Invalid prefill chunk phase {index}/{name} zero-launch activity",
                    )
                else:
                    require(
                        values["busy_us"] > 0,
                        f"Invalid prefill chunk phase {index}/{name} missing activity",
                    )
                require(
                    _at_most(values["busy_us"], summary["busy_us"]),
                    f"Invalid prefill chunk phase {index}/{name} global busy bounds",
                )
                require(
                    _close(values["host_ms"], values["host_us"] / 1000.0)
                    and _close(values["busy_ms"], values["busy_us"] / 1000.0),
                    f"Inconsistent prefill chunk phase {index}/{name} ms timing",
                )
                chunk_launches[name] += values["launches"]
        require(
            all(chunk_launches[name] == phase_launches[name] for name in prefill_profile.PHASES),
            "Inconsistent prefill phase launches",
        )
        outside = summary.get("outside")
        require(
            isinstance(outside, dict) and set(outside) == {"launches", "busy_us"},
            "Invalid prefill outside breakdown",
        )
        require(
            type(outside["launches"]) is int and outside["launches"] >= 0,
            "Invalid prefill outside launches",
        )
        require(_number(outside["busy_us"]) and outside["busy_us"] >= 0, "Invalid prefill outside time")
        if outside["launches"] == 0:
            require(_close(outside["busy_us"], 0.0), "Invalid prefill outside zero-launch activity")
        require(
            _at_most(outside["busy_us"], summary["busy_us"]),
            "Invalid prefill outside global busy bounds",
        )
        require(
            sum(phase_launches.values()) + outside["launches"] == summary["kernel_count"],
            "Inconsistent prefill launch accounting",
        )
    return


# ---------------------------------------------------------------------------
# Runtime helpers (lazy torch/vLLM imports)
# ---------------------------------------------------------------------------


def _annotation_contexts(state):
    """Patch model entry points with phase and component spans."""
    from vllm_cdna2.models.mistral5_nano import candidate, model, weights
    from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables

    try:
        from vllm_cdna2.models.mistral5_nano import ordered_panel
    except ImportError:
        ordered_panel = None

    profiler = state["profiler"]

    def span(name):
        return profiler.record_function(name)

    def wrap(original, labels):
        @wraps(original)
        def call(*args, **kwargs):
            with ExitStack() as stack:
                for item in labels:
                    stack.enter_context(span(item))
                return original(*args, **kwargs)

        return call

    owned = []
    if state.get("prefill"):
        info = state["info"]
        original_target = model.target

        @wraps(original_target)
        def target(w, embeddings, lookup, reduce):
            rows = len(embeddings)
            chunk = len(state["rows"])
            if state.get("chunk") is None and chunk < info["chunk_count"]:
                require(rows == info["chunks"][chunk], f"Unexpected prefill chunk {chunk}: {rows} rows")
                with span(prefill_profile.label(chunk, "target")):
                    state["chunk"] = chunk
                    try:
                        result = original_target(w, embeddings, lookup, reduce)
                    finally:
                        state["chunk"] = None
                state["rows"].append(rows)
                return result
            return original_target(w, embeddings, lookup, reduce)

        def chunked_phase(original, phase, *labels):
            @wraps(original)
            def call(*args, **kwargs):
                chunk = state.get("chunk")
                if chunk is None:
                    return original(*args, **kwargs)
                with ExitStack() as stack:
                    stack.enter_context(span(prefill_profile.label(chunk, phase)))
                    for label in labels:
                        stack.enter_context(span(label))
                    return original(*args, **kwargs)

            return call

        plain = [
            (Tables, "read", [component_label("conv_rms")]),
            (Tables, "write", [component_label("conv_rms")]),
            (candidate.Ordered, "wide_read", [component_label("conv_rms")]),
            (candidate.Ordered, "wide_write", [component_label("conv_rms")]),
            (Tables, "window", [component_label("gdp")]),
            (weights.Bank, "linear", [component_label("projections")]),
            (weights.Bank, "partial", [component_label("mxfp4_experts")]),
        ]
        if ordered_panel is not None:
            plain.append((ordered_panel, "router_logits", [component_label("routing")]))
        owned.append((model, "target", target))
        owned.extend(
            [
                (model, "gdp", chunked_phase(model.gdp, "gdp", component_label("gdp"))),
                (
                    model,
                    "attention",
                    chunked_phase(model.attention, "attention", component_label("sparse_attention")),
                ),
                (model, "ffn", chunked_phase(model.ffn, "routed_ffn", component_label("projections"))),
                (model, "routed", chunked_phase(model.routed, "routed_ffn", component_label("routing"))),
                (Tables, "_mix", chunked_phase(Tables._mix, "conv_rms", component_label("conv_rms"))),
                (Tables, "_readout", chunked_phase(Tables._readout, "conv_rms", component_label("conv_rms"))),
            ]
        )
        for owner, name, labels in plain:
            owned.append((owner, name, wrap(getattr(owner, name), labels)))
        try:
            from vllm_cdna2.models.mistral5_nano import integration

            owned.append(
                (
                    integration.Nano,
                    "compute_logits",
                    wrap(integration.Nano.compute_logits, [component_label("vocabulary_head")]),
                )
            )
            owned.append(
                (
                    integration.Nano,
                    "_logits",
                    wrap(integration.Nano._logits, [component_label("vocabulary_head")]),
                )
            )
        except ImportError:
            pass
    else:
        owned.extend(
            [
                (model, "gdp", wrap(model.gdp, [component_label("gdp")])),
                (model, "attention", wrap(model.attention, [component_label("sparse_attention")])),
                (model, "ffn", wrap(model.ffn, [component_label("projections")])),
                (model, "routed", wrap(model.routed, [component_label("routing")])),
                (Tables, "_mix", wrap(Tables._mix, [component_label("conv_rms")])),
                (Tables, "_readout", wrap(Tables._readout, [component_label("conv_rms")])),
                (Tables, "read", wrap(Tables.read, [component_label("conv_rms")])),
                (Tables, "write", wrap(Tables.write, [component_label("conv_rms")])),
                (
                    candidate.Ordered,
                    "wide_read",
                    wrap(candidate.Ordered.wide_read, [component_label("conv_rms")]),
                ),
                (
                    candidate.Ordered,
                    "wide_write",
                    wrap(candidate.Ordered.wide_write, [component_label("conv_rms")]),
                ),
                (Tables, "window", wrap(Tables.window, [component_label("gdp")])),
                (weights.Bank, "linear", wrap(weights.Bank.linear, [component_label("projections")])),
                (weights.Bank, "partial", wrap(weights.Bank.partial, [component_label("mxfp4_experts")])),
            ]
        )
        if ordered_panel is not None:
            owned.append(
                (
                    ordered_panel,
                    "router_logits",
                    wrap(ordered_panel.router_logits, [component_label("routing")]),
                )
            )
        try:
            from vllm_cdna2.models.mistral5_nano import integration

            owned.append(
                (
                    integration.Nano,
                    "compute_logits",
                    wrap(integration.Nano.compute_logits, [component_label("vocabulary_head")]),
                )
            )
            owned.append(
                (
                    integration.Nano,
                    "_logits",
                    wrap(integration.Nano._logits, [component_label("vocabulary_head")]),
                )
            )
        except ImportError:
            pass

        def observed_target(original):
            @wraps(original)
            def call(w, embeddings, lookup, reduce):
                if len(embeddings) == 1:
                    state["body_calls"].append(1)
                return original(w, embeddings, lookup, reduce)

            return call

        owned.append((model, "target", observed_target(model.target)))
    return owned


@contextmanager
def _annotated(state):
    with ExitStack() as stack:
        for owner, name, replacement in _annotation_contexts(state):
            stack.enter_context(patch.object(owner, name, replacement))
        yield


def profile_prefill(engine, reset, tag, prompt, *, budget=prefill_profile.BUDGET, max_tokens=1):
    """Profile prompt prefill chunks only; return hashed diagnostic summary."""
    import torch

    from vllm_cdna2.models.mistral5_nano.qualification_worker import sampling

    added = False
    try:
        profiler = torch.profiler
        if profiler.ProfilerActivity.CUDA not in profiler.supported_activities():
            raise RuntimeError("HIP activity tracing unavailable")
        length = len(prompt)
        info = prefill_profile.expected(length, budget)
        state = {"profiler": profiler, "prefill": True, "info": info, "rows": [], "chunk": None}
        reset()
        with tempfile.TemporaryDirectory(prefix="nano-timeline-") as folder, _annotated(state):
            path = Path(folder) / "prefill.trace.json"
            torch.cuda.synchronize()
            with profiler.profile(
                activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
                with_stack=False,
                record_shapes=False,
            ) as prof:
                with profiler.record_function(PREFILL_STEP_LABEL):
                    engine.add_request(
                        tag, {"prompt_token_ids": list(prompt)}, sampling(max_tokens, scored=False)
                    )
                    added = True
                    seen = []
                    empty = 0
                    max_empty = max(32, info["chunk_count"] + 16)
                    steps = 0
                    while engine.has_unfinished_requests():
                        steps += 1
                        require(steps <= max_empty + max_tokens + 16, "Prefill step budget exhausted")
                        rows = engine.step()
                        require(isinstance(rows, list), "Missing prefill output")
                        if not rows:
                            empty += 1
                            require(empty <= max_empty, "Too many empty prefill engine steps")
                            continue
                        updated = _consume_rows(rows, tag, prompt, seen)
                        require(len(updated) > len(seen), "Prefill step emitted no token")
                        seen = updated
                    torch.cuda.synchronize()
            require(
                state["rows"] == info["chunks"],
                f"Expected prefill rows {info['chunks']}, observed {state['rows']}",
            )
            require(seen and len(seen) >= 1, "Prefill profile emitted no token")
            require(not engine.has_unfinished_requests(), "Prefill profile request left active")
            prof.export_chrome_trace(str(path))
            size = path.stat().st_size
            require(0 < size <= MAX_TRACE_BYTES, f"Kineto trace size {size} outside bound {MAX_TRACE_BYTES}")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            events = json.loads(path.read_text(encoding="utf-8")).get("traceEvents")
        summary = analyse_events(events, mode="prefill", length=length, budget=budget)
        summary["trace_sha256"] = digest
        summary["trace_bytes"] = size
        summary["prefill_empty_steps"] = empty
        validate_summary(summary, mode="prefill")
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
            for _ in range(32):
                if not engine.has_unfinished_requests():
                    break
                engine.step()
            if engine.has_unfinished_requests() and callable(abort):
                abort([tag])
            if engine.has_unfinished_requests():
                raise RuntimeError("Prefill profile request was left active")


def _consume_rows(rows, tag, prompt, seen):
    require(isinstance(rows, list) and rows, "Missing profiled output")
    require(len(rows) == 1, "Unexpected profiled request output")
    row = rows[0]
    try:
        request_id = row.request_id
        prompt_ids = list(row.prompt_token_ids)
        outputs = row.outputs
    except (AttributeError, TypeError) as exc:
        raise ValueError("Malformed profiled output") from exc
    require(request_id == tag and prompt_ids == list(prompt), "Unexpected profiled request output")
    require(outputs and len(outputs) == 1, "Missing profiled output")
    try:
        ids = list(outputs[0].token_ids)
    except (AttributeError, TypeError) as exc:
        raise ValueError("Malformed profiled output") from exc
    require(ids and all(type(token) is int for token in ids), "Invalid profiled token ids")
    require(ids[: len(seen)] == list(seen), "Unexpected profiled output prefix")
    return ids


def _capture_pending(graph):
    """True when the capture-capable graph has a warmed stream without a graph."""
    for name in ("body", "head"):
        replay = getattr(graph, name, None)
        if replay is None:
            continue
        if getattr(replay, "stream", None) is not None and getattr(replay, "graph", None) is None:
            return True
    return False


def _capture_profile_step(profiler, torch, engine, state, *, host_label, trace=True):
    """Run one engine step; never keep Kineto active across graph capture."""
    from vllm_cdna2.models.mistral5_nano import performance

    captures = []
    if not trace:
        with performance.capture_times(torch, captures):
            rows = engine.step()
        torch.cuda.synchronize()
        return rows, captures, None
    with tempfile.TemporaryDirectory(prefix="nano-timeline-") as folder:
        path = Path(folder) / "step.trace.json"
        with performance.capture_times(torch, captures):
            with profiler.profile(
                activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
                with_stack=False,
                record_shapes=False,
            ) as prof:
                with profiler.record_function(host_label):
                    rows = engine.step()
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(path))
        return rows, captures, path.read_bytes()


def profile_decode(engine, target, reset, tag, prompt, *, max_tokens=16, ignore_eos=True):
    """Isolate first decode, graph capture and steady-state replay for one request."""
    import torch

    from vllm_cdna2.models.mistral5_nano import model as nano_model
    from vllm_cdna2.models.mistral5_nano.qualification_worker import sampling

    added = False
    added_budget = None
    result = None
    try:
        require(isinstance(ignore_eos, bool), "Profile ignore_eos must be boolean")
        profiler = torch.profiler
        if profiler.ProfilerActivity.CUDA not in profiler.supported_activities():
            raise RuntimeError("HIP activity tracing unavailable")
        length = len(prompt)
        budget, context_remaining = decode_profile_budget(length, max_tokens)
        info = prefill_profile.expected(length)
        graph = getattr(target, "decode_graph", None)
        require(graph is not None and not graph.failed, "Missing or failed decode graph")
        reset()
        graph.invalidate()
        require(graph.owner is None and not graph.failed, "Decode graph did not invalidate cleanly")
        # Observe prefill chunks without tracing, then start at the first decode step.
        observed_rows = []

        @wraps(nano_model.target)
        def observed_target(w, embeddings, lookup, reduce):
            if len(embeddings) != 1:
                observed_rows.append(len(embeddings))
            return original_target(w, embeddings, lookup, reduce)

        original_target = nano_model.target
        with patch.object(nano_model, "target", observed_target):
            params = sampling(budget, scored=False, ignore_eos=ignore_eos)
            engine.add_request(tag, {"prompt_token_ids": list(prompt)}, params)
            added = True
            added_budget = budget
            empty = 0
            seen = []
            max_empty = max(32, info["chunk_count"] + 16)
            steps = 0
            while len(observed_rows) < info["chunk_count"]:
                require(engine.has_unfinished_requests(), "Profile request finished before decode step")
                require(steps <= max_empty + 8, "Profile prefill warmup exhausted")
                steps += 1
                rows = engine.step()
                require(isinstance(rows, list), "Missing profiled output")
                if not rows:
                    empty += 1
                    require(empty <= max_empty, "Too many empty engine steps")
                    continue
                updated = _consume_rows(rows, tag, prompt, seen)
                require(len(updated) >= len(seen), "Changed profiled output prefix")
                seen = updated
        require(observed_rows == info["chunks"], f"Unexpected prefill chunks {observed_rows}")
        require(not graph.failed, "Decode graph failed during prefill")
        torch.cuda.synchronize()
        require(engine.has_unfinished_requests(), "Profile request finished before decode step")

        prefill_tokens = len(seen)
        state = {"profiler": profiler, "prefill": False, "body_calls": []}
        capture_seconds = []
        capture_steps = []
        first_decode = None
        steady_state = None
        mapping = {}
        sequence = None
        verified_followup = False
        finish_reason = None
        step_index = 0
        first_decode_step = None
        steady_state_step = None
        followup_step = None
        pending_replay = None
        with _annotated(state):
            for _ in range(24):
                if not engine.has_unfinished_requests():
                    break
                before_replays = graph.replay_count
                before_tokens = len(seen)
                state["body_calls"].clear()
                capture_guard = _capture_pending(graph)
                rows, captures, raw = _capture_profile_step(
                    profiler,
                    torch,
                    engine,
                    state,
                    host_label=STEP_LABEL,
                    trace=not capture_guard,
                )
                size = None if raw is None else len(raw)
                if size is not None:
                    require(
                        0 < size <= MAX_TRACE_BYTES,
                        f"Kineto trace size {size} outside bound {MAX_TRACE_BYTES}",
                    )
                require(isinstance(rows, list), "Missing profiled output")
                if captures:
                    capture_seconds.extend(captures)
                if not rows:
                    if captures:
                        capture_steps.append(
                            {
                                "step": step_index,
                                "seconds": list(captures),
                                "replay_delta": graph.replay_count - before_replays,
                                "body_calls": len(state["body_calls"]),
                                "token_progress": 0,
                            }
                        )
                    step_index += 1
                    continue
                row = rows[0]
                if getattr(row, "finished", False):
                    outputs = getattr(row, "outputs", None)
                    if outputs and len(outputs) == 1:
                        finish_reason = getattr(outputs[0], "finish_reason", None)
                updated = _consume_rows(rows, tag, prompt, seen)
                require(len(updated) >= len(seen), "Changed profiled output prefix")
                progressed = len(updated) > len(seen)
                seen = updated
                replay_delta = graph.replay_count - before_replays
                body_calls = len(state["body_calls"])
                if captures:
                    capture_steps.append(
                        {
                            "step": step_index,
                            "seconds": list(captures),
                            "replay_delta": replay_delta,
                            "body_calls": body_calls,
                            "token_progress": len(seen) - before_tokens,
                        }
                    )
                if raw is not None:
                    events = json.loads(raw.decode("utf-8")).get("traceEvents")
                    digest = hashlib.sha256(raw).hexdigest()
                    steady_set = False
                    if (
                        first_decode is None
                        and progressed
                        and not captures
                        and replay_delta == 0
                        and body_calls > 0
                    ):
                        summary = analyse_events(
                            events,
                            mode="capture",
                            host_label=STEP_LABEL,
                            emit_sequence=True,
                        )
                        summary["trace_sha256"] = digest
                        summary["trace_bytes"] = size
                        summary["step_progress_tokens"] = len(seen) - before_tokens
                        summary["replay_delta"] = replay_delta
                        summary["body_calls"] = body_calls
                        mapping = dict(summary["kernel_mapping"])
                        sequence = [list(item) for item in summary["kernel_sequence"]]
                        summary["emitted_kernel_mapping"] = mapping
                        validate_summary(summary, mode="capture")
                        first_decode = summary
                        first_decode_step = step_index
                    elif (
                        steady_state is None
                        and first_decode is not None
                        and progressed
                        and not captures
                        and replay_delta > 0
                        and body_calls == 0
                    ):
                        try:
                            summary = analyse_events(
                                events, mode="decode", mapping=mapping, sequence=sequence
                            )
                        except ValueError as exc:
                            mismatch = ("Kernel sequence mismatch", "Kernel sequence length mismatch")
                            if not str(exc).startswith(mismatch):
                                raise
                            # Preserve measured device times without asserting any component assignment.
                            replay = analyse_events(events, mode="decode")
                            return {
                                **unavailable(exc),
                                "diagnostic_only": True,
                                "excluded_from_timing": True,
                                "unaligned_replay": {
                                    "trace_sha256": digest,
                                    "trace_bytes": size,
                                    "replay_delta": replay_delta,
                                    "step_progress_tokens": len(seen) - before_tokens,
                                    "kernel_count": replay["kernel_count"],
                                    "busy_us": replay["busy_us"],
                                    "summed_us": replay["summed_us"],
                                    "top_kernels": replay["top_kernels"],
                                },
                            }
                        summary["trace_sha256"] = digest
                        summary["trace_bytes"] = size
                        summary["step_progress_tokens"] = len(seen) - before_tokens
                        summary["replay_delta"] = replay_delta
                        summary["mapping_source"] = "capture-sequence"
                        validate_summary(summary, mode="decode", require_mapping=True)
                        steady_state = summary
                        steady_state_step = step_index
                        pending_replay = True
                        steady_set = True
                    if pending_replay and steady_state is not None and not steady_set:
                        if progressed:
                            verified_followup = True
                            followup_step = step_index
                            pending_replay = False
                step_index += 1
                if steady_state is not None and verified_followup:
                    break
        require(first_decode is not None, "Missing first decode trace")
        require(steady_state is not None, "Missing steady-state decode trace")
        require(verified_followup is True, "Missing verified post-steady decode follow-up")
        require(len(seen) <= budget, "Profile request exceeded token budget")
        finished = not engine.has_unfinished_requests()
        if finished:
            require(finish_reason in ("length", "stop"), "Profiled request finished without reason")
        else:
            require(finish_reason is None, "Unexpected finish reason while request active")
        result = {
            "available": True,
            "diagnostic_only": True,
            "excluded_from_timing": True,
            "verified_decode_step": True,
            "profile_settings": {
                "prompt_length": length,
                "context_limit": MAX_CONTEXT,
                "context_remaining": context_remaining,
                "requested_max_tokens": max_tokens,
                "max_tokens": budget,
                "budget": budget,
                "ignore_eos": ignore_eos,
                "scored": False,
                "stop_token_ids": [] if ignore_eos else [2],
            },
            "progress": {
                "prefill_chunks": len(observed_rows),
                "prefill_tokens": prefill_tokens,
                "tokens_generated": len(seen),
                "decode_tokens": len(seen) - prefill_tokens,
                "steps": step_index,
                "first_decode_step": first_decode_step,
                "steady_state_step": steady_state_step,
                "followup_step": followup_step,
            },
            "outcome": {
                "finished": finished,
                "finish_reason": finish_reason,
                "aborted": False,
                "abort_steps": 0,
                "active_after_cleanup": engine.has_unfinished_requests(),
            },
            "graph_capture": {
                "captures": len(capture_seconds),
                "host_seconds": list(capture_seconds),
                "total_ms": 1000.0 * sum(capture_seconds),
                "steps": capture_steps,
            },
            "first_decode": first_decode,
            "steady_state": steady_state,
            "verified_followup": verified_followup,
            "hardware_counters": dict(HARDWARE_COUNTERS),
            "traffic_estimates": {
                "method": "shape-dtype-estimate",
                "measured_hardware_counters": False,
                "limits": TRAFFIC_LIMITS,
            },
        }
        validate_graph_capture(result["graph_capture"])
        validate_traffic_estimates(result["traffic_estimates"], "decode profile")
        return result
    except BaseException as exc:
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        return unavailable(exc)
    finally:
        abort = getattr(engine, "abort_request", None)
        if added and engine.has_unfinished_requests():
            if callable(abort):
                abort([tag])
            abort_steps = 0
            for _ in range((added_budget or MIN_DECODE_BUDGET) + 8):
                if not engine.has_unfinished_requests():
                    break
                engine.step()
                abort_steps += 1
            if engine.has_unfinished_requests() and callable(abort):
                abort([tag])
            if engine.has_unfinished_requests():
                raise RuntimeError("Profile request was left active")
            if result is not None:
                result["outcome"].update(
                    finished=False,
                    finish_reason=None,
                    aborted=True,
                    abort_steps=abort_steps,
                    active_after_cleanup=False,
                )
