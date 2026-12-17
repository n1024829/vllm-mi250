"""Offline ML4 component checks and optional single-device gfx90a comparisons."""
import argparse
from pathlib import Path
from statistics import median

from . import ml4, packed, quark
from .io import save, sha
from .models import models
from .reference import e2m1, e8m0
from .runtime import check_version, runtime

VARIANTS = ("direct", "lookup", "packed")
SEED = 20261215


def equal(label, actual, expected):
    import torch

    if actual.dtype != torch.bfloat16 or expected.dtype != actual.dtype or actual.shape != expected.shape:
        raise ValueError(f"{label}: unexpected shape or dtype")
    a, b = actual.cpu(), expected.cpu()
    bad = (a.view(torch.int16) != b.view(torch.int16)) | ~torch.isfinite(a)
    if bad.any():
        i, j = bad.nonzero()[0].tolist()
        raise ValueError(f"{label}: {int(bad.sum())} mismatches, first [{i},{j}] {a[i,j]} vs {b[i,j]}")
    return a.numel()


def route(ids, experts, device):
    import torch
    return tuple(torch.tensor(v, dtype=torch.int32, device=device) for v in packed.align(ids, 0, experts))


def stock(a, bank, routing, repeat, gains):
    """Pinned emulation GEMM only. The caller supplies already quantised BF16 input."""
    import torch
    from vllm.triton_utils import tl

    p = bank.projection(repeat)
    output = a.new_zeros((len(a)*repeat, p.n))
    from vllm.model_executor.layers.fused_moe.experts.ocp_mx_routed_dequant import (
        dedup_routed_experts, dequant_routed_mxfp4,
    )
    from vllm.model_executor.layers.fused_moe.fused_moe import invoke_fused_moe_triton_kernel

    packed._validate(p, a, bank.weight, bank.weight_scale, routing, gains, None, None)
    slots, owners, padded = routing
    if not owners.numel():
        return output
    # Reuse the common alignment. Do not dequantize stale capacity or
    # reserve more distinct expert slots than there are live routes.
    blocks = min(owners.numel(), len(output))
    live = torch.arange(blocks, device=a.device) * 16 < padded
    used, local = dedup_routed_experts(torch.where(live, owners[:blocks], -1), p.experts)
    weights = dequant_routed_mxfp4(bank.weight, bank.weight_scale, used)
    config = dict(BLOCK_SIZE_M=16, BLOCK_SIZE_N=32, BLOCK_SIZE_K=64,
                  GROUP_SIZE_M=4, num_warps=2, num_stages=1, enable_fp_fusion=False)
    invoke_fused_moe_triton_kernel(
        a, weights, output.view(len(a), repeat, p.n), None, None, gains,
        slots[:blocks*16], local, padded, gains is not None, repeat, config, tl.bfloat16,
        use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=False,
        use_int4_w4a16=False, per_channel_quant=False)
    return output


def verify_projection(x, bank, routing, repeat, gains, expected):
    if x.is_cuda:
        equal("stock", stock(quark.prepare(x, bank), bank, routing, repeat, gains), expected)
    for variant in VARIANTS if x.is_cuda else ("direct",):
        y = quark.project(x, bank, routing, repeat, gains=gains, variant=variant)
        equal(variant, y, expected)
    return expected.numel()


def byte_pairs(device):
    """Check both nibbles. Limit MX dot checks to finite normal BF16 operands."""
    import torch

    levels = range(2, 253)
    n = len(levels) * 256
    codes = torch.arange(256, dtype=torch.uint8).repeat(len(levels))
    scales = torch.tensor(list(levels), dtype=torch.uint8).repeat_interleave(256)
    weight = torch.zeros((1, n, 64), dtype=torch.uint8)
    weight[0, :, 0] = codes
    s = scales.view(1, n, 1).repeat(1, 1, 4).to(device)
    bank = quark.Bank(weight.to(device), s)
    scale = torch.tensor([e8m0(i) for i in levels]).repeat_interleave(256)
    x = torch.zeros((2, 128), dtype=torch.bfloat16)
    x[0, 0] = x[1, 1] = 1.
    lut = torch.tensor([e2m1(i) for i in range(16)])
    q = lut[torch.stack((codes % 16, codes // 16)).long()]
    expected = ((q * scale).bfloat16().float() * x[0, 0].float() + 0.).bfloat16()
    return verify_projection(x.to(device), bank, route([0, 0], 1, device), 1, None, expected)


def activation_reference(x):
    """Table search with explicit ties to even, independent of the adapter."""
    import torch

    v = x.float().reshape(len(x), -1, 32)
    fraction, exponent = torch.frexp(v.abs().amax(-1, keepdim=True))
    scale = torch.exp2((exponent - 3 + (fraction >= .875)).clamp_min(-127).float())
    a = v / scale
    levels = torch.tensor([e2m1(i) for i in range(8)], dtype=torch.float32)
    high = torch.searchsorted(levels, a.abs()).clamp(1, len(levels)-1)
    low = high - 1
    left, right = a.abs() - levels[low], levels[high] - a.abs()
    code = torch.where((left < right) | ((left == right) & (low % 2 == 0)), low, high)
    return (torch.copysign(levels[code], a) * scale).reshape_as(x).bfloat16()


def sample_case(row, device):
    """Independent one-hot projection with real scales, plus dense activation quantisation."""
    import torch

    p = row["projection"]
    cpu = ml4.bank(row)
    bank = ml4.bank(row, device) if device != "cpu" else cpu
    ids = [0, -1, -1, 1, 1, 0, -1, -1]*4
    routing = route(ids, 2, device)
    gains = torch.linspace(.125, .875, len(ids), dtype=torch.float32) if p.repeat == 1 else None
    x = torch.zeros((len(ids)//p.repeat, p.k), dtype=torch.bfloat16)
    cols = (0, 1, 15, 16, 31, 32, p.k-2, p.k-1)
    for i in range(len(x)):
        x[i, cols[i % len(cols)]] = (-1)**i * 6
    dense = torch.randn(x.shape, dtype=torch.float32).bfloat16()
    dense[:, :64] = 0
    dense[0, :8] = torch.tensor([-.25, .75, -1.25, 1.75, 2.5, -3.5, 5., 6.])
    dense[0, 32] = 7.
    for a in (x, dense):
        equal("activation QDQ", quark.prepare(a.to(device), bank), activation_reference(a))
    prepared = activation_reference(x).float()
    expected = torch.zeros((len(ids), p.n), dtype=torch.bfloat16)
    for slot, e in enumerate(ids):
        if e < 0:
            continue
        r = slot//p.repeat
        col = cols[r % len(cols)]
        data = cpu.weight[e, :, col//2].tolist()
        scales = cpu.weight_scale[e, :, col//p.group].tolist()
        q = torch.tensor([e2m1((v >> (4*(col % 2))) & 15) for v in data], dtype=torch.float32)
        s = torch.tensor([e8m0(v) for v in scales], dtype=torch.float32)
        w = (q * s).bfloat16()
        values = prepared[r, col] * w.float() + 0.
        if gains is not None:
            values *= gains[slot]
        expected[slot] = values.bfloat16()
    if not expected.any():
        raise ValueError("Empty sample comparison")
    count = verify_projection(x.to(device), bank, routing, p.repeat,
                              gains.to(device) if gains is not None else None, expected)
    if device != "cpu":
        a = quark.prepare(dense.to(device), bank)
        g = gains.to(device) if gains is not None else None
        control = stock(a, bank, routing, p.repeat, g)
        for v in VARIANTS:
            equal("dense "+v, quark.project(a, bank, routing, p.repeat, gains=g, variant=v, prepared=True), control)
    return dict(layer=row["layer"], name=row["name"], rows=p.experts*p.n, words=count,
                qdq_words=2*x.numel(), dense_device_control=device != "cpu")


def full_width(p, device):
    """Exercise endpoint experts and row strides without expanding a whole CPU bank."""
    import torch

    active = [0, 1, 64, 127]
    experts = len(active) if device == "cpu" else p.experts
    local = list(range(experts)) if device == "cpu" else active
    ids = local + local[::-1]
    bank_shape = (experts, p.n, p.k//2)
    w = torch.zeros(bank_shape, dtype=torch.uint8, device=device)
    s = torch.full((experts, p.n, p.k//p.group), 127, dtype=torch.uint8, device=device)
    col = torch.arange(p.n, device=device)
    x = torch.tensor([.5, 1., 1.5, 2., 3., 4., 6., -6.], dtype=torch.bfloat16).repeat(len(ids)//p.repeat, p.k//8)
    x[1::2].neg_()
    x /= 16
    gains = torch.arange(1, 9, dtype=torch.float32)/16 if p.repeat == 1 else None
    expected = torch.empty((len(ids), p.n), dtype=torch.bfloat16)
    for i, (e, original) in enumerate(zip(local, active)):
        j = (13*col + original) % p.k
        code = 10 if i % 2 else 2
        w[e, col, j//2] = (code << ((j % 2)*4)).to(torch.uint8)
        s[e].fill_(127-i)
        for r in (i, len(ids)-1-i):
            v = x[r//p.repeat, j.cpu()].float() * ((-1.)**i * 2.**-i)
            expected[r] = v if gains is None else v * gains[r]
    bank = quark.Bank(w, s)
    words = verify_projection(x.to(device), bank, route(ids, experts, device), p.repeat,
                              gains.to(device) if gains is not None else None, expected)
    return dict(words=words, geometry=vars(p), allocated_experts=experts, logical_experts=active)


def timed(variants, function, reference, change=None):
    """Compare graph replays in rotating order. Fail on any incorrect result."""
    import torch

    graphs, outputs = {}, {}
    for variant in ("stock", *variants):
        equal(variant, function(variant), reference)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            outputs[variant] = function(variant)
        graphs[variant] = graph
    order = list(graphs)
    if change:
        change()
        changed = function("stock")
        if torch.equal(changed, reference):
            raise ValueError("Route change did not exercise different data")
        for variant in order:
            graphs[variant].replay()
            equal(variant+" changed replay", outputs[variant], changed)
        change()
    for variant in order:
        graphs[variant].replay()
        equal(variant+" replay", outputs[variant], reference)
    times = {v: [] for v in order}
    for _ in range(12):
        for v in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[v].replay()
            end.record()
            end.synchronize()
            times[v].append(start.elapsed_time(end))
        order = order[1:] + order[:1]
    if min(min(values) for values in times.values()) <= 0:
        raise ValueError("Invalid GPU event duration")
    return dict(samples_ms=times, median_ms={v: median(t) for v, t in times.items()},
                changed_routes=bool(change))


def benchmark(split):
    """Synthetic single-rank data. Include routing and activation costs in the combined measurement."""
    import torch
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    def random_bank(p):
        w = torch.randint(256, p.weight_shape, dtype=torch.uint8, device="cuda")
        s = torch.randint(118, 122, p.scale_shape, dtype=torch.uint8, device="cuda")
        return quark.Bank(w, s)

    up, down = [random_bank(p) for tp, _, p in ml4.shapes() if tp == split]
    for count in (1, 4, 16, 512):
        torch.manual_seed(SEED + split * 1000 + count)
        x = torch.randn((count, ml4.WIDTH), dtype=torch.bfloat16, device="cuda")
        logits = torch.randn((count, 128), device="cuda")
        logits[0, [0, 127]] = 10.
        if count == 16:
            logits[:, :3] = 10.

        def routing(compact=False):
            values, indices = logits.topk(4, dim=-1)
            gains = values.softmax(-1)
            if compact:
                return indices.int().flatten(), gains
            layout = moe_align_block_size(indices.int(), 16, 128, pad_sorted_ids=True)
            return layout, gains

        def mm(variant, a, bank, layout, repeat, gains):
            if variant == "stock":
                return stock(a, bank, layout, repeat, gains)
            return quark.project(a, bank, layout, repeat, gains=gains, variant=variant, prepared=True)

        layout, gains = routing()
        a = quark.prepare(x, up)
        pairs = stock(a, up, layout, 4, None)
        b = quark.prepare(ml4.activate(pairs), down)
        equal("fused SiLU QDQ", quark.prepare_down(pairs, down), b)
        result = stock(b, down, layout, 1, gains.flatten())

        def combined(variant):
            plan, probs = routing(compact=variant == "packed_one")
            if variant in ("packed_fused", "packed_one"):
                return quark.routed(x, up, down, plan, probs, variant="packed", fuse=True)
            if variant != "stock":
                return quark.routed(x, up, down, plan, probs, variant=variant)
            pair = stock(quark.prepare(x, up), up, plan, 4, None)
            act = quark.prepare(ml4.activate(pair), down)
            y = stock(act, down, plan, 1, probs.flatten())
            return y.view(count, 4, -1).sum(1, dtype=torch.float32).bfloat16()

        combined_variants = (*VARIANTS, "packed_fused")
        if count == 1:
            combined_variants += ("packed_one",)
        reports = dict(
            w13=timed(VARIANTS, lambda v: mm(v, a, up, layout, 4, None), pairs),
            w2=timed(VARIANTS, lambda v: mm(v, b, down, layout, 1, gains.flatten()), result),
            combined=timed(combined_variants, combined,
                           result.view(count, 4, -1).sum(1, dtype=torch.float32).bfloat16(),
                           lambda: logits.neg_()))
        print(split, count, reports["combined"]["median_ms"], flush=True)
        yield dict(split=split, tokens=count, padded=int(layout[2].item()), synthetic=True, **reports)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "gfx90a"), default="cpu")
    parser.add_argument("--benchmark", action="store_true", help="Add graph timings after device correctness")
    args = parser.parse_args()
    if args.output.exists() or not __debug__ or (args.benchmark and args.device == "cpu"):
        parser.error("Use enabled assertions, a fresh result file and gfx90a for --benchmark")
    model = ml4.MODEL
    rows = list(ml4.samples(args.samples))
    devices, installed = [], {}
    device = "cpu"
    if args.device == "gfx90a":
        from .components import gpu
        import triton
        installed = dict(vllm=check_version(), hip=torch.version.hip, triton=triton.__version__)
        _, devices = gpu()
        if len(devices) != 1:
            parser.error("Expose exactly one gfx90a die")
        device = "cuda"
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    report = dict(format="mxfp4", model=model, revision=models()[model]["revision"], runtime_lock=runtime(),
                  control="vllm_routed_dequant_bf16" if devices else "cpu_reference", weight_bytes=models()[model]["weight_bytes"],
                  seed=SEED, devices=devices, device_execution=device == "cuda", torch=torch.__version__,
                  device_runtime=installed,
                  sample_lock=sha(ml4.LOCK), samples=[], full_width=[], benchmarks=[],
                  sources={name: sha(Path(__file__).with_name(name+".py"))
                           for name in ("ml4", "ml4_probe", "quark", "quark_ops",
                                        "reference", "packed", "packed_ops", "packed_cpu")})
    with torch.inference_mode():
        report["byte_pair_words"] = byte_pairs(device)
        print("verified byte pairs", report["byte_pair_words"], flush=True)
        for row in rows:
            report["samples"].append(sample_case(row, device))
            print("verified", report["samples"][-1], flush=True)
        for _, _, p in ml4.shapes():
            report["full_width"].append(full_width(p, device))
            print("verified", report["full_width"][-1], flush=True)
        if args.benchmark:
            report["status"] = "correctness passed, benchmark incomplete"
            save(args.output, report)
            with torch.cuda.stream(torch.cuda.Stream()):
                for split in (16, 1):
                    for case in benchmark(split):
                        report["benchmarks"].append(case)
                        save(args.output, report)
            torch.cuda.synchronize()
    if devices:
        report["peak_allocated"] = torch.cuda.max_memory_allocated()
        report["peak_reserved"] = torch.cuda.max_memory_reserved()
    report["status"] = "passed"
    save(args.output, report)


if __name__ == "__main__":
    main()
