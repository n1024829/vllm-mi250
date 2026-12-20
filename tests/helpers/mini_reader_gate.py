"""Compare the two bundled BF16 readers in a short-lived process before loading Mini."""
import importlib.util
from importlib.metadata import version
from itertools import accumulate
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from cdna2.io import read, save
from cdna2.runtime import site_hash


ARMS = ("original", "q8local")
SITES = {"original": "site", "q8local": "q8local"}
ATTN = "cdna2_inkling/ops/attention.py"
# (Past length, live query rows) per independent history. Graphs reserve eight rows each.
CHECKS = {"short1": ((129, 8),), "short2": ((129, 8), (2017, 8)),
          "solo": ((262185, 8),), "burst": ((262186, 8), (262184, 8)),
          "padded": ((262186, 8), (262184, 1)), "late": ((262665, 8), (262687, 8))}
TIMED = ("solo", "burst")
PAIRS = 12
REPLAYS = 5
MAX_RATIO = .95
MIN_WINS = 9


def summarize(pairs):
    if len(pairs) != PAIRS or any(set(p) != set(ARMS) or any(
            type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in p.values()) for p in pairs):
        raise ValueError("Missing or invalid paired GPU timings")
    ratios = [p["q8local"]/p["original"] for p in pairs]
    wins = sum(r < 1 for r in ratios)
    return dict(median_ms={arm: median(p[arm] for p in pairs) for arm in ARMS},
                median_ratio=median(ratios), wins=wins, passed=median(ratios) <= MAX_RATIO and wins >= MIN_WINS)


def decide(report, sites):
    if (set(sites) != set(ARMS) or report.get("sites") != sites or report.get("complete") is not True
            or report.get("cases") != {key: list(map(list, val)) for key, val in CHECKS.items()}
            or report.get("device") != "gfx90a" or report.get("replays") != REPLAYS):
        raise ValueError("Wrong device, site or incomplete reader probe")
    if any(report["exact"].get(key) is not True for key in CHECKS):
        return dict(selected="original", reason="accuracy")
    scores = {key: summarize(report["timings"][key]) for key in TIMED}
    ok = all(s["passed"] for s in scores.values())
    return dict(selected="q8local" if ok else "original", reason="passed" if ok else "speed", scores=scores)


def select(job, out, build):
    """Run the probe outside the server. An error must never promote the candidate."""
    sites = build.get("reader_sites")
    if not sites:
        return dict(selected="original", reason="disabled")
    if sites["original"] != build["site"] or site_hash(job/"site") != sites["original"]:
        raise ValueError("Changed original Mini site")
    try:
        with (out/"reader.log").open("x") as log:
            subprocess.run([sys.executable, "-u", "-m", "scripts.mini_reader_gate", "--device"],
                           cwd=job, stdout=log, stderr=subprocess.STDOUT, timeout=300, check=True)
        decision = decide(read(out/"reader.json"), sites)
        if decision["selected"] == "q8local" and site_hash(job/"q8local") != sites["q8local"]:
            raise ValueError("Changed q8local site")
    except (subprocess.SubprocessError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        decision = dict(selected="original", reason="probe_error", error=str(exc))
    save(out/"selection.json", decision)
    print("Mini reader selection", decision, flush=True)
    return decision


def load_reader(job, arm):
    path = job/SITES[arm]/ATTN
    spec = importlib.util.spec_from_file_location("mini_probe_"+arm, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def inputs(torch, case, *, device="cuda", columns=8217):
    """Use the serving layout. K and V are views of one interleaved cache."""
    n = len(case)
    nt = n*8
    lengths = [past+rows for past, rows in case]
    if max(lengths) > columns*32:
        raise ValueError("Reader case exceeds page table")

    def bf(*shape):
        return torch.empty(shape, dtype=torch.bfloat16, device=device).normal_(std=.5)

    # Disjoint, shuffled physical pages. Keep the full-width table on short prompts too.
    pages = (max(lengths)+31)//32
    table = torch.zeros((n, columns), device=device, dtype=torch.int32)
    table[:, :pages] = torch.randperm(n*pages, device=device, dtype=torch.int32).view(n, pages)
    k, v = bf(n*pages, 8, 32, 256).transpose(1, 2).split(128, dim=-1)
    q = bf(nt, 24, 128)
    bias = bf(nt+128, 24, 1280)
    _, _, gate, sink = bf(nt, 6552).split([3072, 384, 3072, 24], dim=1)
    seq = torch.tensor(lengths, device=device, dtype=torch.int32)
    cu = torch.tensor(list(accumulate((rows for _, rows in case), initial=0)), device=device, dtype=torch.int32)
    return q, k, v, bias, gate, sink, table, seq, cu


def capture(torch, module, tensors, stream):
    q, k, v, bias, gate, sink, table, seq, cu = tensors
    splits = module.plan_decode_attention(False, len(seq), 8, 24, 8, 1024)
    if splits != 26//len(seq):
        raise ValueError("Unexpected MI210 split count")
    output = torch.empty(gate.shape, device=q.device, dtype=q.dtype)

    def invoke():
        # Same two operations as rel_decode_attention, exposing the intermediate buffers.
        parts, masses = module._launch(q, k, v, bias, None, None, table, seq, cu, 8, 128**-.5, -1,
                                       draft=False, num_splits=splits)
        module._combine(parts, masses, gate, sink, output, cu, parts.shape[0]//len(q), True)
        return parts, masses, output

    for _ in range(3):
        invoke()
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        buffers = invoke()
    graph.replay()
    stream.synchronize()
    return graph, buffers


def compare(torch, reference, candidate, case):
    # Compare bits, including signed zero and padded entries. Unused masses must be -inf.
    expected = 24*sum((p+i)//64+1 for p, rows in case for i in range(rows))
    for name, a, b in zip(("partials", "masses", "gated"), reference, candidate, strict=True):
        if a.shape != b.shape or a.dtype != b.dtype:
            return name+" layout"
        if name == "masses":
            if (torch.isfinite(a).sum().item() != expected or torch.isneginf(a).sum().item() != a.numel()-expected):
                return "invalid reference masses"
        elif not torch.isfinite(a).all().item() or not torch.count_nonzero(a).item():
            return "invalid reference "+name
        dtype = torch.int16 if a.dtype == torch.bfloat16 else torch.int32
        if not torch.equal(a.view(dtype), b.view(dtype)):
            return name
    return None


def measure(torch, graphs):
    def elapsed(graph):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(REPLAYS):
            graph.replay()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)/REPLAYS

    for arm in ARMS:
        elapsed(graphs[arm])
    return [{arm: elapsed(graphs[arm]) for arm in (ARMS if i % 2 == 0 else ARMS[::-1])} for i in range(PAIRS)]


def check_case(torch, modules, name, case, stream):
    frozen = inputs(torch, case)
    modules[1]._q8local_widths.clear()
    captures = [capture(torch, module, frozen, stream) for module in modules]
    if len(case) not in modules[1]._q8local_widths:
        raise ValueError("Candidate did not dispatch")
    ref, test = [c[1] for c in captures]
    diff = compare(torch, ref, test, case)
    pairs = None
    if diff is None and name in TIMED:
        pairs = measure(torch, dict(zip(ARMS, (c[0] for c in captures), strict=True)))
        diff = compare(torch, ref, test, case)
    return diff, pairs


def probe(job, out):
    import torch
    import triton

    if (not torch.version.hip or torch.cuda.device_count() != 1 or os.getenv("ROCR_VISIBLE_DEVICES") != "0"
            or os.getenv("TRITON_INTERPRET", "0") != "0" or triton.__version__ != "3.8.0"
            or version("triton") != "3.8.0+git669b31ac.rocm10.1.0"):
        raise ValueError("Expected one MI210 and the pinned ROCm compiler")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.gcnArchName.split(":")[0] != "gfx90a" or "MI210" not in gpu.name:
        raise ValueError("Expected MI210")
    sites = {a: site_hash(job/SITES[a]) for a in ARMS}
    if sites != read(job/"build.json")["reader_sites"]:
        raise ValueError("Reader sites changed")
    modules = [load_reader(job, a) for a in ARMS]
    report = dict(complete=False, sites=sites, device="gfx90a", gpu=gpu.name, triton=version("triton"),
                  seed=1219, cases=CHECKS, exact={}, timings={}, replays=REPLAYS)
    torch.manual_seed(report["seed"])
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        for name, case in CHECKS.items():
            diff, pairs = check_case(torch, modules, name, case, stream)
            report["exact"][name] = diff is None
            if pairs:
                report["timings"][name] = pairs
            print(name, diff or "exact", flush=True)
            if diff:
                report["mismatch"] = dict(case=name, field=diff)
                break
            save(out/"reader.json", report)
    report["complete"] = True
    save(out/"reader.json", report)


if __name__ == "__main__":
    if sys.argv[1:] != ["--device"]:
        raise SystemExit("Run via the isolated Mini launcher")
    probe(Path("/job"), Path("/results"))
