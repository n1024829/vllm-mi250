"""Measure launch choices for the pinned Mini grouped expert kernel on one gfx90a."""
import argparse
from pathlib import Path
import statistics

from .io import append, save
from .models import MINI, checkpoint_check, models
from .runtime import check_version


def single_sweep(torch, weights, layer, projection, output):
    """Keep control routing, quantisation and reductions fixed while screening tiles."""
    from cdna2_inkling.ops.cdna2 import _grouped_mm, _quantize_rows, project
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.triton_utils import triton
    from .single import launch

    prefix = f"model.llm.layers.{layer}.mlp.experts.{projection}_weight"
    nv = layer == 0
    weight = weights.get_tensor(prefix).view(torch.uint8).cuda()
    scale = weights.get_tensor(prefix + "_scale").view(torch.uint8).cuda()
    amax = weights.get_tensor(prefix + "_amax").cuda() if nv else None
    den = weights.get_tensor(prefix + "_outer_scale_denominator").cuda() if nv else None
    repeat = 8 if projection == "w13" else 1
    experts, n, packed = weight.shape
    k = packed * (2 if nv else 1)
    assert (experts, n, k) == (128, 2304, 2304 if repeat == 8 else 1152)
    expert_map = torch.arange(experts, device="cuda", dtype=torch.int32)
    options = {"grouped": None, "vector-32x64": ("vector", 32, 64)}
    for kind in ("direct", "compact"):
        for bn in (32, 16, 64):
            for bk in (64, 32, 128):
                options[f"{kind}-{bn}x{bk}"] = (kind, bn, bk)
    rejected = {}

    def run(name):
        if name == "grouped":
            _grouped_mm[(8, n // 32)](act, weight, scale, maxima, amax if nv else maxima,
                                      den if nv else maxima, *route, out, 8, k, n, repeat, nv,
                                      16, 32, 64, num_warps=2, num_stages=1, enable_fp_fusion=False)
        else:
            launch(act, weight, scale, maxima, amax, den, ids, out, repeat, *options[name])

    for i in range(12):
        x = torch.randn(8 // repeat, k, device="cuda", dtype=torch.bfloat16)
        logits = torch.randn(1, experts, device="cuda")
        if i == 0:
            logits.zero_()
        ids = logits.argsort(dim=-1, descending=True, stable=True)[:, :8].contiguous()
        if i == 0:
            assert ids.tolist() == [list(range(8))]
        if i == 1:
            ids = torch.tensor([[127, 64, 63, 0, 32, 96, 1, 126]], device="cuda")
        if i == 2:
            x.zero_()
        route = moe_align_block_size(ids.int(), 16, experts, expert_map, pad_sorted_ids=True,
                                     ignore_invalid_experts=True)
        ref = project(x, weight, scale, amax, den, route, 8, repeat)
        assert torch.isfinite(ref).all()
        mixed = torch.cat([x, torch.randn_like(x)])
        both = torch.cat([ids, ids.flip(1)])
        route2 = moe_align_block_size(both.int(), 16, experts, expert_map, pad_sorted_ids=True,
                                      ignore_invalid_experts=True)
        other = project(mixed, weight, scale, amax, den, route2, 16, repeat)
        assert torch.equal(other[:8].view(torch.int16), ref.view(torch.int16))
        act = torch.empty_like(x, dtype=torch.float16 if nv else torch.bfloat16)
        maxima = torch.empty(len(x), device="cuda", dtype=torch.float32)
        _quantize_rows[(len(x),)](x, act, maxima, k, triton.next_power_of_2(k), nv, enable_fp_fusion=False)
        out = torch.empty_like(ref)
        for name in options:
            if name in rejected:
                continue
            out.fill_(float("nan"))
            try:
                run(name)
            except Exception as exc:
                if name == "grouped":
                    raise
                rejected[name] = dict(case=i, error=str(exc)[:2000])
                continue
            mismatch = out.view(torch.int16) != ref.view(torch.int16)
            if mismatch.any():
                rejected[name] = dict(case=i, bits_differ=int(mismatch.sum()), ids=ids.tolist(),
                                      first=mismatch.nonzero()[0].tolist())
                if name == "grouped":
                    raise ValueError("Two-warp grouped kernel differs from serving")
    samples = {name: [] for name in options if name not in rejected}
    order = list(samples)
    print(projection, "rejected", rejected, flush=True)
    for name in order:
        for _ in range(5):
            run(name)
    torch.cuda.synchronize()
    for i in range(20):
        for name in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(10):
                run(name)
            end.record()
            end.synchronize()
            samples[name].append(start.elapsed_time(end) / 10)
        order = order[1:] + order[:1]
    medians = {name: statistics.median(times) for name, times in samples.items()}
    append(output / "components.jsonl", dict(layer=layer, projection=projection, tokens=1, seed=20261212,
           format="nvfp4" if nv else "mxfp8", weight_tensor=prefix, bitwise_cases=12, mixed_batch_cases=12,
           rejected=rejected, samples_ms=samples, median_ms=medians))
    print(layer, projection, sorted(medians.items(), key=lambda pair: pair[1]), flush=True)


def sweep(torch, weights, layer, projection, tokens):
    from cdna2_inkling.ops.cdna2 import _grouped_mm, _quantize_rows, project
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.triton_utils import triton

    prefix = f"model.llm.layers.{layer}.mlp.experts.{projection}_weight"
    nv = layer == 0
    weight = weights.get_tensor(prefix).view(torch.uint8).cuda()
    scale = weights.get_tensor(prefix + "_scale").view(torch.uint8).cuda()
    amax = weights.get_tensor(prefix + "_amax").cuda() if nv else None
    den = weights.get_tensor(prefix + "_outer_scale_denominator").cuda() if nv else None
    experts, n, packed = weight.shape
    k = packed * (2 if nv else 1)
    if (experts, n, k) != (128, 2304, 2304 if projection == "w13" else 1152):
        raise ValueError("Expected the locked Mini projection dimensions")
    repeat = 8 if projection == "w13" else 1
    rows = 8 * tokens
    x = torch.randn(rows // repeat, k, device="cuda", dtype=torch.bfloat16)
    ids = torch.rand(tokens, experts, device="cuda").topk(8).indices.int()
    routing = moe_align_block_size(ids, 16, experts, torch.arange(experts, device="cuda", dtype=torch.int32),
                                   pad_sorted_ids=True, ignore_invalid_experts=True)
    reference = project(x, weight, scale, amax, den, routing, rows, repeat)
    if not torch.isfinite(reference).all().item():
        raise ValueError("Non-finite serving projection")
    activations = torch.empty_like(x, dtype=torch.float16 if nv else torch.bfloat16)
    maxima = torch.empty(len(x), device="cuda", dtype=torch.float32)
    _quantize_rows[(len(x),)](x, activations, maxima, k, triton.next_power_of_2(k), nv, enable_fp_fusion=False)
    out = torch.empty_like(reference)
    active = min(experts, rows)
    grid = (min(routing[1].numel(), active + (rows - active) // 16), n // 32)

    def launch(warps):
        _grouped_mm[grid](activations, weight, scale, maxima, amax if nv else maxima,
                          den if nv else maxima, *routing, out, rows, k, n, repeat, nv,
                          16, 32, 64, num_warps=warps, num_stages=1, enable_fp_fusion=False)

    samples = {}
    for warps in (4, 2, 1):
        out.fill_(float("nan"))
        launch(warps)
        if not torch.equal(out.view(torch.int16), reference.view(torch.int16)):
            if warps == 4:
                raise ValueError("Control does not reproduce serving output")
            continue
        samples[warps] = []
        for _ in range(3):
            launch(warps)
    torch.cuda.synchronize()
    choices = list(samples)
    # Rotate order to avoid always measuring the control first.
    for i in range(12):
        order = i % len(choices)
        for warps in choices[order:] + choices[:order]:
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(5):
                launch(warps)
            end.record()
            end.synchronize()
            samples[warps].append(start.elapsed_time(end) / 5)
    return dict(layer=layer, projection=projection, tokens=tokens, rows=rows, seed=20261212,
                format="nvfp4" if nv else "mxfp8", weight_tensor=prefix,
                equal_warps=choices, samples_ms=samples,
                median_ms={w: statistics.median(v) for w, v in samples.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--single", action="store_true")
    args = parser.parse_args()
    if checkpoint_check(args.checkpoint, hash_weights=True):
        parser.error("Expected the complete pinned Mini checkpoint")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("Use a new output directory")
    from safetensors import safe_open
    from .components import gpu

    torch, devices = gpu()
    if len(devices) != 1:
        raise ValueError("Select one MI210")
    torch.manual_seed(20261212)
    model = models()[MINI]
    path, = [args.checkpoint / f["name"] for f in model["files"] if f["name"].startswith("model-")
             and f["name"].endswith(".safetensors")]
    save(args.output / "config.json", dict(vllm=check_version(), revision=model["revision"],
                                           fixture="official weights, synthetic activations and top-8 routes"))
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        for layer in (0, 20):
            for projection in ("w13", "w2"):
                if args.single:
                    single_sweep(torch, weights, layer, projection, args.output)
                    continue
                for tokens in (1, 2, 16, 512):
                    row = sweep(torch, weights, layer, projection, tokens)
                    append(args.output / "components.jsonl", row)
                    print(layer, projection, tokens, row["median_ms"], flush=True)


if __name__ == "__main__":
    main()
