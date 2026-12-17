"""Offline ML4 component checks and optional single-device gfx90a comparisons."""
import argparse
from pathlib import Path
from statistics import median

from . import ml4, modelopt, packed, quark
from .io import save, sha
from .models import models
from .reference import e2m1, e4m3fn, e8m0
from .runtime import check_version, runtime

ADAPTERS = {"mxfp4": quark, "nvfp4": modelopt}
VARIANTS = {quark: ("direct", "lookup"), modelopt: ("direct", "lookup", "packed")}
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


def stock_config(p, tl):
    return dict(N=p.n, K=p.k, block_k_diviable=p.k % 128 == 0, BLOCK_SIZE_M=16,
                BLOCK_SIZE_N=32, BLOCK_SIZE_K=128, GROUP_SIZE_M=4, top_k=p.repeat,
                compute_type=tl.bfloat16, group_size=16)


def launch_stock(kernel, tl, p, a, w, s, outer, gains, routing, output, slots, blocks):
    """Same contiguous strides and launch arguments for CPU replay and the device."""
    if blocks:
        kernel[(blocks * ((p.n + 31)//32),)](
            a, w, output, s, outer, gains, *routing,
            EM=blocks*16, num_valid_tokens=slots, stride_am=p.k, stride_ak=1,
            stride_be=p.n*(p.k//2), stride_bk=1, stride_bn=p.k//2, stride_cm=p.n, stride_cn=1,
            stride_bse=p.n*(p.k//16), stride_bsk=1, stride_bsn=p.k//16,
            MUL_ROUTED_WEIGHT=gains is not None, **stock_config(p, tl),
            num_warps=2, num_stages=1, enable_fp_fusion=False)


def stock(a, bank, routing, repeat, gains):
    """Pinned emulation GEMM only. The caller supplies already quantised BF16 input."""
    import torch
    from vllm.triton_utils import tl

    p = bank.projection(repeat)
    output = a.new_zeros((len(a)*repeat, p.n))
    if isinstance(bank, quark.Bank):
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
    from vllm.model_executor.layers.fused_moe.experts.nvfp4_emulation_moe import (
        fused_moe_nvfp4_emulation_kernel,
    )
    packed._validate(p, a, bank.weight, bank.weight_scale, routing, gains, bank.weight_scale_2, None)
    launch_stock(fused_moe_nvfp4_emulation_kernel, tl, p, a, bank.weight,
                 bank.weight_scale.view(torch.uint8), bank.weight_scale_2, gains,
                 routing, output, len(output), routing[1].numel())
    return output


def verify_projection(x, bank, routing, repeat, gains, expected):
    adapter = quark if isinstance(bank, quark.Bank) else modelopt
    if x.is_cuda:
        equal("stock", stock(adapter.prepare(x, bank), bank, routing, repeat, gains), expected)
    for variant in VARIANTS[adapter] if x.is_cuda else ("direct",):
        y = adapter.project(x, bank, routing, repeat, gains=gains, variant=variant)
        equal(variant, y, expected)
    return expected.numel()


def byte_pairs(device, fmt=ml4.DEFAULT):
    """Check both nibbles. Limit MX dot checks to finite normal BF16 operands."""
    import torch

    mx = fmt == "mxfp4"
    levels = range(2, 253) if mx else range(127)
    n = len(levels) * 256
    codes = torch.arange(256, dtype=torch.uint8).repeat(len(levels))
    scales = torch.tensor(list(levels), dtype=torch.uint8).repeat_interleave(256)
    weight = torch.zeros((1, n, 64), dtype=torch.uint8)
    weight[0, :, 0] = codes
    s = scales.view(1, n, 1).repeat(1, 1, 4 if mx else 8).to(device)
    if mx:
        bank = quark.Bank(weight.to(device), s)
        scale = torch.tensor([e8m0(i) for i in levels]).repeat_interleave(256)
    else:
        bank = modelopt.Bank(weight.to(device), s, torch.tensor([1./32], device=device),
                             torch.tensor([1./16], device=device))
        scale = torch.tensor([e4m3fn(i)/32 for i in levels]).repeat_interleave(256)
    x = torch.zeros((2, 128), dtype=torch.bfloat16)
    x[0, 0] = x[1, 1] = 1. if mx else 6./16
    lut = torch.tensor([e2m1(i) for i in range(16)])
    q = lut[torch.stack((codes % 16, codes // 16)).long()]
    expected = ((q * scale).bfloat16().float() * x[0, 0].float() + 0.).bfloat16()
    return verify_projection(x.to(device), bank, route([0, 0], 1, device), 1, None, expected)


def activation_reference(x, calibration=None):
    """Table search with explicit tie handling, independent of torch's FP8 cast."""
    import torch

    def nearest(a, grid):
        levels = torch.tensor(grid, dtype=torch.float32)
        high = torch.searchsorted(levels, a.abs()).clamp(1, len(grid)-1)
        low = high - 1
        left, right = a.abs() - levels[low], levels[high] - a.abs()
        code = torch.where((left < right) | ((left == right) & (low % 2 == 0)), low, high)
        if calibration is None:
            return torch.copysign(levels[code], a)
        return torch.where(a < 0, -levels[code], levels[code])

    if calibration is None:
        v = x.float().reshape(len(x), -1, 32)
        fraction, exponent = torch.frexp(v.abs().amax(-1, keepdim=True))
        scale = torch.exp2((exponent - 3 + (fraction >= .875)).clamp_min(-127).float())
        q = nearest(v / scale, [e2m1(i) for i in range(8)])
        return (q * scale).reshape_as(x).bfloat16()
    v = x.float().reshape(len(x), -1, 16)
    g = 1. / torch.tensor([calibration], dtype=torch.float32)
    scale = nearest(g * (v.abs().amax(-1, keepdim=True) * (1./6.)), [e4m3fn(i) for i in range(127)])
    q = nearest(v * torch.where(scale == 0, 0., g / scale), [e2m1(i) for i in range(8)])
    return (q * (scale / g)).reshape_as(x).bfloat16()


def sample_case(row, device):
    """Independent one-hot projection with real scales, plus dense activation calibration."""
    import torch

    p = row["projection"]
    mx = p.fmt == "quark_mxfp4"
    adapter = quark if mx else modelopt
    cpu = ml4.bank(row)
    bank = ml4.bank(row, device) if device != "cpu" else cpu
    ids = [0, -1, -1, 1, 1, 0, -1, -1]*4
    routing = route(ids, 2, device)
    gains = torch.linspace(.125, .875, len(ids), dtype=torch.float32) if p.repeat == 1 else None
    x = torch.zeros((len(ids)//p.repeat, p.k), dtype=torch.bfloat16)
    cols = (0, 1, 15, 16, 31, 32, p.k-2, p.k-1)
    for i in range(len(x)):
        x[i, cols[i % len(cols)]] = (-1)**i * 6 * row.get("input_scale", 1.)
    dense = torch.randn(x.shape, dtype=torch.float32).bfloat16()
    dense[:, :64] = 0
    if mx:
        dense[0, :8] = torch.tensor([-.25, .75, -1.25, 1.75, 2.5, -3.5, 5., 6.])
        dense[0, 32] = 7.
    else:
        dense[0, :64:16] = torch.tensor([126., 168., 200., 272.]) * (6*row["input_scale"])
    for a in (x, dense):
        equal("activation QDQ", adapter.prepare(a.to(device), bank), activation_reference(a, row.get("input_scale")))
    prepared = activation_reference(x, row.get("input_scale")).float()
    expected = torch.zeros((len(ids), p.n), dtype=torch.bfloat16)
    for slot, e in enumerate(ids):
        if e < 0:
            continue
        r = slot//p.repeat
        col = cols[r % len(cols)]
        data = cpu.weight[e, :, col//2].tolist()
        scales = cpu.weight_scale[e, :, col//p.group].tolist()
        q = torch.tensor([e2m1((v >> (4*(col % 2))) & 15) for v in data], dtype=torch.float32)
        decode = e8m0 if mx else e4m3fn
        s = torch.tensor([decode(v) for v in scales], dtype=torch.float32)
        w = (q * (s if mx else s * row["globals"][e])).bfloat16()
        values = prepared[r, col] * w.float() + 0.
        if gains is not None:
            values *= gains[slot]
        expected[slot] = values.bfloat16()
    if not expected.any():
        raise ValueError("Empty sample comparison")
    count = verify_projection(x.to(device), bank, routing, p.repeat,
                              gains.to(device) if gains is not None else None, expected)
    if device != "cpu":
        a = adapter.prepare(dense.to(device), bank)
        g = gains.to(device) if gains is not None else None
        control = stock(a, bank, routing, p.repeat, g)
        for v in VARIANTS[adapter]:
            equal("dense "+v, adapter.project(a, bank, routing, p.repeat, gains=g, variant=v, prepared=True), control)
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
    mx = p.fmt == "quark_mxfp4"
    s = torch.full((experts, p.n, p.k//p.group), 127 if mx else 56, dtype=torch.uint8, device=device)
    factors = torch.ones(experts, dtype=torch.float32, device=device)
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
        factors[e] = 2.**-i
        if mx:
            s[e].fill_(127-i)
        for r in (i, len(ids)-1-i):
            v = x[r//p.repeat, j.cpu()].float() * ((-1.)**i * 2.**-i)
            expected[r] = v if gains is None else v * gains[r]
    bank = quark.Bank(w, s) if mx else modelopt.Bank(
        w, s, factors, torch.tensor([1./16], dtype=torch.float32, device=device))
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


def benchmark(split, fmt):
    """Synthetic single-rank data. Include routing and activation costs in the combined measurement."""
    import torch
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    adapter = ADAPTERS[fmt]
    variants = VARIANTS[adapter]

    def random_bank(p):
        w = torch.randint(256, p.weight_shape, dtype=torch.uint8, device="cuda")
        if adapter is quark:
            s = torch.randint(118, 122, p.scale_shape, dtype=torch.uint8, device="cuda")
            return quark.Bank(w, s)
        s = torch.randint(70, 115, p.scale_shape, dtype=torch.uint8, device="cuda")
        g = torch.linspace(.0001, .0002, p.experts, dtype=torch.float32, device="cuda")
        return modelopt.Bank(w, s, g, torch.tensor([.002], dtype=torch.float32, device="cuda"))

    up, down = [random_bank(p) for tp, _, p in ml4.shapes(fmt) if tp == split]
    for count in (1, 4, 16, 512):
        # The two scale layouts consume different amounts of RNG state.
        torch.manual_seed(SEED + split * 1000 + count)
        x = torch.randn((count, ml4.WIDTH), dtype=torch.bfloat16, device="cuda")
        logits = torch.randn((count, 128), device="cuda")
        logits[0, [0, 127]] = 10.
        if count == 16:
            logits[:, :3] = 10.

        def routing():
            values, indices = logits.topk(4, dim=-1)
            gains = values.softmax(-1)
            layout = moe_align_block_size(indices.int(), 16, 128, pad_sorted_ids=True)
            return layout, gains

        def mm(variant, a, bank, layout, repeat, gains):
            if variant == "stock":
                return stock(a, bank, layout, repeat, gains)
            return adapter.project(a, bank, layout, repeat, gains=gains, variant=variant, prepared=True)

        layout, gains = routing()
        a = adapter.prepare(x, up)
        pairs = stock(a, up, layout, 4, None)
        b = adapter.prepare(ml4.activate(pairs), down)
        result = stock(b, down, layout, 1, gains.flatten())

        def combined(variant):
            plan, probs = routing()
            if variant != "stock":
                return adapter.routed(x, up, down, plan, probs, variant=variant)
            pair = stock(adapter.prepare(x, up), up, plan, 4, None)
            act = adapter.prepare(ml4.activate(pair), down)
            y = stock(act, down, plan, 1, probs.flatten())
            return y.view(count, 4, -1).sum(1, dtype=torch.float32).bfloat16()

        reports = dict(
            w13=timed(variants, lambda v: mm(v, a, up, layout, 4, None), pairs),
            w2=timed(variants, lambda v: mm(v, b, down, layout, 1, gains.flatten()), result),
            combined=timed(variants, combined, result.view(count, 4, -1).sum(1, dtype=torch.float32).bfloat16(),
                           lambda: logits.neg_()))
        print(split, count, reports["combined"]["median_ms"], flush=True)
        yield dict(split=split, tokens=count, padded=int(layout[2].item()), synthetic=True, **reports)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--format", choices=ml4.MODELS, default=ml4.DEFAULT)
    parser.add_argument("--device", choices=("cpu", "gfx90a"), default="cpu")
    parser.add_argument("--benchmark", action="store_true", help="Add graph timings after device correctness")
    args = parser.parse_args()
    if args.output.exists() or not __debug__ or (args.benchmark and args.device == "cpu"):
        parser.error("Use enabled assertions, a fresh result file and gfx90a for --benchmark")
    fmt = args.format
    model = ml4.MODELS[fmt]
    rows = list(ml4.samples(args.samples, fmt))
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
    device_control = "vllm_routed_dequant_bf16" if fmt == "mxfp4" else "vllm_nvfp4_emulation"
    report = dict(format=fmt, model=model, revision=models()[model]["revision"], runtime_lock=runtime(),
                  control=device_control if devices else "cpu_reference", weight_bytes=models()[model]["weight_bytes"],
                  seed=SEED, devices=devices, device_execution=device == "cuda", torch=torch.__version__,
                  device_runtime=installed,
                  sample_lock=sha(ml4.LOCKS[fmt]), samples=[], full_width=[], benchmarks=[],
                  sources={name: sha(Path(__file__).with_name(name+".py"))
                           for name in ("ml4", "ml4_probe", "modelopt", "quark", "quark_ops",
                                        "reference", "packed", "packed_ops", "packed_cpu")})
    with torch.inference_mode():
        report["byte_pair_words"] = byte_pairs(device, fmt)
        print("verified byte pairs", report["byte_pair_words"], flush=True)
        for row in rows:
            report["samples"].append(sample_case(row, device))
            print("verified", report["samples"][-1], flush=True)
        for _, _, p in ml4.shapes(fmt):
            report["full_width"].append(full_width(p, device))
            print("verified", report["full_width"][-1], flush=True)
        if args.benchmark:
            report["status"] = "correctness passed, benchmark incomplete"
            save(args.output, report)
            with torch.cuda.stream(torch.cuda.Stream()):
                for split in (16, 1):
                    for case in benchmark(split, fmt):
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
