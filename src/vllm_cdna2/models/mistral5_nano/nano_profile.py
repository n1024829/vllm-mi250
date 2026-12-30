"""One warm, eager Nano decode step. No profiler or graph in qualification."""

import math
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps
from unittest.mock import patch

from vllm_cdna2.io import read, save, sha


def union(intervals):
    end, total = -math.inf, 0.0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def analyse(events):
    """Attribute asynchronous kernels to the innermost labelled host launch."""
    windows = defaultdict(list)
    launches = {}
    kernels = []
    for e in events:
        if e.get("ph") != "X" or e.get("dur", 0) <= 0:
            continue
        a, b = e["ts"], e["ts"] + e["dur"]
        if not all(map(math.isfinite, (a, b))):
            raise ValueError("Invalid timestamp")
        cat, name = e.get("cat"), e["name"]
        correlation = e.get("args", {}).get("correlation")
        if cat == "kernel":
            kernels.append((a, b, name, correlation))
        elif cat in ("cuda_runtime", "hip_runtime", "cuda_driver") and correlation is not None:
            launches[correlation] = (e["tid"], a)
        elif cat == "user_annotation" and name.startswith("nano/"):
            windows[e["tid"]].append((a, b, name[5:]))
    steps = [(a, b) for spans in windows.values() for a, b, label in spans if label == "decode"]
    if len(steps) != 1 or not kernels:
        raise ValueError("Expected one labelled decode step with HIP kernel activity")
    grouped, names = defaultdict(list), defaultdict(list)
    for a, b, name, key in kernels:
        tid, ts = launches.get(key, (None, 0))
        _, group = min(
            ((hi - lo, label) for lo, hi, label in windows[tid] if lo <= ts < hi), default=(0, "unattributed")
        )
        grouped["other" if group == "decode" else group].append((a, b))
        names[name].append(b - a)
    busy = union((a, b) for a, b, _, _ in kernels)
    span = max(b for _, b, _, _ in kernels) - min(a for a, _, _, _ in kernels)
    return dict(
        diagnostic_only=True,
        kernel_count=len(kernels),
        busy_us=busy,
        kernel_span_us=span,
        uncovered_us=span - busy,
        host_step_us=steps[0][1] - steps[0][0],
        groups={key: dict(launches=len(value), busy_us=union(value)) for key, value in grouped.items()},
        top_kernels=sorted(
            [dict(kernel=k, launches=len(v), summed_us=math.fsum(v)) for k, v in names.items()],
            key=lambda x: -x["summed_us"],
        )[:20],
    )


@contextmanager
def _decode_window(record, synchronize, *, runtime):
    with record("nano/decode"):
        yield
        if not runtime:
            synchronize()
    if runtime:
        # Keep trace collection's barrier out of engine host waits.
        with record("nano/profiler_drain"):
            synchronize()


@contextmanager
def record_step(out, *, runtime=False):
    import torch

    from vllm_cdna2.models.mistral5_nano import integration, model, weights

    profiler = torch.profiler
    if profiler.ProfilerActivity.CUDA not in profiler.supported_activities():
        raise RuntimeError("HIP activity tracing unavailable")

    def scope(fn, label):
        @wraps(fn)
        def call(*args, **kwargs):
            with profiler.record_function("nano/" + label):
                return fn(*args, **kwargs)

        return call

    torch.cuda.synchronize()
    with ExitStack() as stack:
        if runtime:
            from vllm.v1.core.sched.scheduler import Scheduler
            from vllm.v1.worker.gpu.async_utils import AsyncOutput

            from vllm_cdna2.models.mistral5_nano.ordered_graph import Buffers, Replay

            for owner, name, label in (
                (Scheduler, "schedule", "schedule"),
                (Scheduler, "update_from_output", "commit"),
                (AsyncOutput, "get_output", "output_wait"),
                (Buffers, "update", "metadata"),
                (Replay, "run", "replay"),
            ):
                stack.enter_context(patch.object(owner, name, scope(getattr(owner, name), label)))
        for owner, name in [
            (model, "gdp"),
            (model, "attention"),
            (model, "ffn"),
            (model, "routed"),
            (weights.Bank, "partial"),
            (integration.Nano, "compute_logits"),
        ]:
            stack.enter_context(patch.object(owner, name, scope(getattr(owner, name), name)))
        with profiler.profile(
            activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
            with_stack=False,
            record_shapes=False,
        ) as prof:
            with _decode_window(profiler.record_function, torch.cuda.synchronize, runtime=runtime):
                yield
    path = out / "decode.private.json"
    prof.export_chrome_trace(str(path))
    events = read(path)["traceEvents"]
    report = analyse(events)
    if runtime:
        report["runtime"] = host_intervals(events)
    save(out / "profile.json", dict(trace_sha256=sha(path), **report))


def host_intervals(events):
    """Report inclusive host intervals and the union outside traced GPU activity.

    Include device copies and fills as well as kernels. Do not add overlapping
    scheduler, metadata and runtime waits or equate uncovered time with savings.
    """
    categories = {"schedule", "commit", "output_wait", "metadata", "replay"}
    intervals = defaultdict(list)
    device = []
    steps = []
    for event in events:
        if event.get("ph") != "X" or event.get("dur", 0) <= 0:
            continue
        a = event["ts"]
        b = a + event["dur"]
        if not (math.isfinite(a) and math.isfinite(b)):
            raise ValueError("Nonfinite trace interval")
        name = event["name"]
        cat = event.get("cat")
        if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
            device.append((a, b))
        elif cat == "user_annotation":
            if name == "nano/decode":
                steps.append((a, b))
            elif name.startswith("nano/") and name[5:] in categories:
                intervals[name[5:]].append((a, b))
        elif cat in ("hip_runtime", "cuda_runtime", "cuda_driver") and "Synchronize" in name:
            intervals["sync"].append((a, b))
        elif cat == "cpu_op" and name in ("aten::item", "aten::_local_scalar_dense"):
            intervals["scalar"].append((a, b))
    if len(steps) != 1 or not device:
        raise ValueError("Missing decode or device activity")
    lo, hi = steps[0]

    def clip(spans):
        return [(max(a, lo), min(b, hi)) for a, b in spans if a < hi and b > lo]

    gpu = clip(device)
    if not gpu:
        raise ValueError("No device activity during decode")
    busy = union(gpu)
    host = {name: clip(spans) for name, spans in intervals.items()}
    measured = [pair for spans in host.values() for pair in spans]
    return dict(
        step_us=hi - lo,
        device_us=busy,
        uncovered_us=hi - lo - busy,
        host_union_us=union(measured),
        exposed_host_us=union(gpu + measured) - busy,
        inclusive_us={name: union(spans) for name, spans in host.items()},
    )


def check_graph(replay, inputs, expected):
    import torch

    if len(inputs) != 2 or len(expected) != 2 or torch.equal(*expected):
        raise ValueError("Need two distinct logit rows")
    for i in (0, 1, 0):
        actual = replay(inputs[i])
        if (
            actual.dtype != torch.float32
            or actual.shape != expected[i].shape
            or not torch.equal(actual.view(torch.int32), expected[i].view(torch.int32))
            or not torch.isfinite(actual).all()
        ):
            raise ValueError("Captured head changed logits")
