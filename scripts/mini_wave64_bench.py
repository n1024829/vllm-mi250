"""Same-stream MI210 router experiment, using the actual staged gate projection."""
import importlib.util
from importlib.metadata import version
from itertools import permutations
import math
from statistics import median

from scripts.dspark_pair import require
from scripts.mini_wave64_sites import ARMS

ROWS = (1, 8, 16, 24, 32)
SCOPES = ("selection", "router")
VISITS = 48
REPEATS = 4
ORDERS = list(permutations(ARMS)) * 3
# The pinned ROCm image ships its own Triton. The offline compiler is separate.
TRITON_RUNTIME = "3.8.0"
TRITON_BUILD = "3.8.0+git669b31ac.rocm10.1.0"


def check_compiler(triton):
    require(triton.__version__ == TRITON_RUNTIME and version("triton") == TRITON_BUILD,
            "Unexpected Triton build in pinned ROCm image")


def summarize(samples):
    require(len(samples) == len(ORDERS), "Missing timing rounds")
    for order, sample in zip(ORDERS, samples, strict=True):
        require(list(order) == sample["order"] and set(sample["us"]) == set(ARMS)
                and all(0 < x < math.inf for x in sample["us"].values()), "Invalid timing or order")
    stats = {}
    for arm in ARMS:
        times = sorted(s["us"][arm] for s in samples)
        ratios = [s["us"]["bf16"]/s["us"][arm] for s in samples]
        stats[arm] = dict(median_us=median(times), min_us=times[0], max_us=times[-1],
                          median_paired_speedup=median(ratios),
                          faster_rounds=sum(r > 1 for r in ratios))
    return stats


def audit(result, manifest):
    require(result["manifest"] == manifest and result["status"] == "complete"
            and result["device_execution"] is True and result["device"]["arch"] == "gfx90a"
            and "MI210" in result["device"]["name"] and result["device"]["triton"] == TRITON_RUNTIME
            and result["device"].get("triton_build") == TRITON_BUILD
            and result["tie_rows"] == 128 and result["visits"] == VISITS and result["repeats"] == REPEATS,
            "Wrong benchmark or device")
    require(set(result["cases"]) == {f"{scope}/{n}" for n in ROWS for scope in SCOPES},
            "Missing benchmark case")
    for case in result["cases"].values():
        require(case["parity"] == ["eager", "graph", "changed", "restored"]
                and case["stats"] == summarize(case["samples"]), "Missing parity or invalid timings")


def check_equal(torch, actual, expected, where):
    for name, x, y in zip(("ids", "raw", "gamma")[:len(expected)], actual, expected, strict=True):
        require(x.shape == y.shape and x.dtype == y.dtype and x.is_contiguous()
                and torch.equal(x.view(torch.int32), y.view(torch.int32)), f"{where} differs in {name}")


def select(arm, scores, logits):
    if arm == "bf16":
        import torch
        ids = torch.argsort(scores, dim=-1, descending=True, stable=True)[:, :8].contiguous()
        return ids, logits.gather(1, ids)
    from scripts.mini_wave64_kernel import wave64_select
    return wave64_select(scores, logits, arm == "packed")


def ties(torch, generator):
    logits = torch.randn((128, 128), generator=generator)
    scores = torch.randint(-5, 6, logits.shape, generator=generator).float()
    scores[0].fill_(-1.)
    scores[1].zero_()
    scores[1, ::2] = -0.
    scores[2, :7] = 10.
    scores[2, 7:] = 1.
    scores[3] = torch.arange(128).flip(0)
    scores[4] = torch.arange(128)
    expected = tuple(v.cuda() for v in select("bf16", scores, logits))
    scores, logits = scores.cuda(), logits.cuda()
    for arm in ARMS:
        check_equal(torch, select(arm, scores, logits), expected, f"ties/{arm}")
    return len(scores)


def measure(torch, stream, run, change):
    expected = run("bf16")
    graphs = {}
    outputs = {}
    for arm in ARMS:
        for _ in range(10):
            actual = run(arm)
        check_equal(torch, actual, expected, f"eager/{arm}")
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            for _ in range(VISITS):
                last = run(arm)
        graphs[arm], outputs[arm] = graph, last
    for phase in ("graph", "changed", "restored"):
        if phase != "graph":
            change()
        reference = run("bf16")
        require(torch.equal(reference[1], expected[1]) == (phase != "changed"), "Static graph input test failed")
        for arm, graph in graphs.items():
            graph.replay()
            check_equal(torch, outputs[arm], reference, f"{phase}/{arm}")
    for graph in graphs.values():
        for _ in range(5):
            graph.replay()
    stream.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record(stream)
    end.record(stream)
    end.synchronize()
    samples = []
    for order in ORDERS:
        us = {}
        for arm in order:
            start.record(stream)
            for _ in range(REPEATS):
                graphs[arm].replay()
            end.record(stream)
            end.synchronize()
            us[arm] = start.elapsed_time(end)*1000/(REPEATS*VISITS)
        samples.append(dict(order=list(order), us=us))
    return dict(parity=["eager", "graph", "changed", "restored"], stats=summarize(samples), samples=samples)


def bench(manifest, site):
    import torch
    import triton
    check_compiler(triton)
    require(torch.version.hip and torch.cuda.device_count() == 1,
            "Expected pinned single-GPU ROCm runtime")
    prop = torch.cuda.get_device_properties(0)
    device = dict(name=prop.name, arch=prop.gcnArchName.split(":")[0],
                  torch=str(torch.__version__), hip=torch.version.hip, triton=triton.__version__,
                  triton_build=version("triton"))
    require("MI210" in prop.name and device["arch"] == "gfx90a", "Expected MI210")
    # Load the exact control projection without installing a plugin or starting vLLM.
    spec = importlib.util.spec_from_file_location("wave64_linear", site/"cdna2_inkling/ops/linear.py")
    linear = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(linear)
    require(linear.on_gfx90a(), "Incorrect vLLM architecture")
    stream = torch.cuda.Stream()
    gen = torch.Generator().manual_seed(181218)
    cases = {}
    with torch.inference_mode(), torch.cuda.stream(stream):
        tie_rows = ties(torch, gen)
        weight = (torch.randn((128, 2304), generator=gen)/48).bfloat16().cuda()
        bias = (torch.randn((128,), generator=gen)*0.05).cuda()
        for n in ROWS:
            x = torch.randn((n, 2304), generator=gen).bfloat16().cuda()
            logits = linear.linear_k_groups(x, weight)
            scores = logits.sigmoid() + bias
            require(torch.isfinite(scores).all().item(), "Non-finite input")

            def run_selection(arm):
                return select(arm, scores, logits)

            def run_router(arm):
                projected = linear.linear_k_groups(x, weight)
                ids, raw = select(arm, projected.sigmoid() + bias, projected)
                gamma = torch.nn.functional.logsigmoid(raw).softmax(-1) * 8.
                return ids, raw, gamma

            def change_selection():
                logits.neg_()
                scores.copy_(logits.sigmoid() + bias)

            cases[f"selection/{n}"] = measure(torch, stream, run_selection, change_selection)
            cases[f"router/{n}"] = measure(torch, stream, run_router, x.neg_)
    result = dict(manifest=manifest, device=device, device_execution=True, tie_rows=tie_rows,
                  visits=VISITS, repeats=REPEATS, cases=cases, status="complete")
    audit(result, manifest)
    return result
