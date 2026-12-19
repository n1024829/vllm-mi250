"""One warm, eager Nano decode step. No profiler or graph in qualification."""
import argparse
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from functools import wraps
import math
from pathlib import Path
from statistics import median
from unittest.mock import patch

from cdna2.io import read, save, sha


def union(intervals):
    end, total = -math.inf, 0.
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
    steps = [(a,b) for spans in windows.values() for a,b,label in spans if label == "decode"]
    if len(steps) != 1 or not kernels:
        raise ValueError("Expected one labelled decode step with HIP kernel activity")
    grouped, names = defaultdict(list), defaultdict(list)
    for a, b, name, key in kernels:
        tid, ts = launches.get(key, (None, 0))
        _, group = min(((hi-lo, label) for lo,hi,label in windows[tid] if lo <= ts < hi),
                       default=(0, "unattributed"))
        grouped["other" if group == "decode" else group].append((a,b))
        names[name].append(b-a)
    busy = union((a,b) for a,b,_,_ in kernels)
    span = max(b for _,b,_,_ in kernels) - min(a for a,_,_,_ in kernels)
    return dict(diagnostic_only=True, kernel_count=len(kernels), busy_us=busy, kernel_span_us=span,
                uncovered_us=span-busy, host_step_us=steps[0][1]-steps[0][0],
                groups={key: dict(launches=len(value), busy_us=union(value)) for key,value in grouped.items()},
                top_kernels=sorted([dict(kernel=k, launches=len(v), summed_us=math.fsum(v))
                                    for k,v in names.items()], key=lambda x:-x["summed_us"])[:20])


@contextmanager
def record_step(out):
    import torch
    from cdna2_nano import model, weights, integration
    profiler = torch.profiler
    if profiler.ProfilerActivity.CUDA not in profiler.supported_activities():
        raise RuntimeError("HIP activity tracing unavailable")

    def scope(fn, label):
        @wraps(fn)
        def call(*args, **kwargs):
            with profiler.record_function("nano/"+label):
                return fn(*args, **kwargs)
        return call

    torch.cuda.synchronize()
    with ExitStack() as stack:
        for owner, name in [(model, "gdp"), (model, "attention"), (model, "ffn"), (model, "routed"),
                            (weights.Bank, "partial"), (integration.Nano, "compute_logits")]:
            stack.enter_context(patch.object(owner, name, scope(getattr(owner, name), name)))
        with profiler.profile(activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
                              with_stack=False, record_shapes=False) as prof:
            with profiler.record_function("nano/decode"):
                yield
                torch.cuda.synchronize()
    path = out/"decode.private.json"
    prof.export_chrome_trace(str(path))
    save(out/"profile.json", dict(trace_sha256=sha(path), **analyse(read(path)["traceEvents"])))


def check_graph(replay, inputs, expected):
    import torch
    if len(inputs) != 2 or len(expected) != 2 or torch.equal(*expected):
        raise ValueError("Need two distinct logit rows")
    for i in (0, 1, 0):
        actual = replay(inputs[i])
        if (actual.dtype != torch.float32 or actual.shape != expected[i].shape
                or not torch.equal(actual.view(torch.int32), expected[i].view(torch.int32))
                or not torch.isfinite(actual).all()):
            raise ValueError("Captured head changed logits")


def head_probe(fn, inputs):
    """Capture only the 64-tile pure head, with a private fixed input and output."""
    import torch
    if len(inputs) != 2 or any(x.shape != (1,3072) or x.dtype != torch.bfloat16 or not x.is_cuda
                               for x in inputs):
        raise ValueError("Expected two single-token hidden states")
    with torch.inference_mode():
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            expected = [fn(x).clone() for x in inputs]
            if any(x.shape != (1,262144) or x.dtype != torch.float32 for x in expected):
                raise ValueError("Wrong vocabulary")
            buf = inputs[0].clone()
            fn(buf)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                output = fn(buf)

            def replay(x):
                buf.copy_(x)
                graph.replay()
                return output

            check_graph(replay, inputs, expected)
            timings = {"eager": [], "graph_with_input_copy": []}
            for i in (0,1,1,0)*3:
                start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                start.record()
                for j in range(8):
                    (fn, replay)[i](inputs[j % 2])
                end.record()
                end.synchronize()
                timings[list(timings)[i]].append(start.elapsed_time(end)/8)
            check_graph(replay, inputs, expected)
        torch.cuda.synchronize()
        return dict(diagnostic_only=True, bitwise=True, milliseconds=timings,
                    median_ms={k: median(v) for k,v in timings.items()})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("trace", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    if args.out.exists():
        cli.error("Fresh output required")
    save(args.out, dict(trace_sha256=sha(args.trace), **analyse(read(args.trace)["traceEvents"])))
