"""Compare weight loading only, holding grouping and MFMA reductions fixed."""
import argparse
from pathlib import Path
from statistics import median

from .components import gpu
from .io import append, save
from .models import MINI, checkpoint_check, models


def case(torch, tensors, layer, projection, count, seed, schedule=False):
    from cdna2_inkling.ops.cdna2 import _grouped_mm, _quantize_rows, project
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from vllm.triton_utils import triton

    torch.manual_seed(seed)
    nv = layer == 0
    prefix = f"model.llm.layers.{layer}.mlp.experts.{projection}_weight"
    weight = tensors.get_tensor(prefix).view(torch.uint8).cuda()
    scales = tensors.get_tensor(prefix + "_scale").view(torch.uint8).cuda()
    amax = tensors.get_tensor(prefix + "_amax").cuda() if nv else None
    den = tensors.get_tensor(prefix + "_outer_scale_denominator").cuda() if nv else None
    experts, n, packed = weight.shape
    k = packed * (2 if nv else 1)
    repeat = 8 if projection == "w13" else 1
    assert (experts, n, k) == (128, 2304, 2304 if repeat == 8 else 1152)
    rows = count * 8
    x = torch.randn(rows // repeat, k, device="cuda", dtype=torch.bfloat16)
    logits = torch.randn(count, experts, device="cuda")
    if count > 1:
        logits[1].zero_()
    ids = logits.argsort(dim=1, descending=True, stable=True)[:, :8].int().contiguous()
    if count > 1:
        assert ids[1].tolist() == list(range(8))
    route = moe_align_block_size(ids, 16, experts, torch.arange(experts, device="cuda", dtype=torch.int32),
                                 pad_sorted_ids=True, ignore_invalid_experts=True)
    act = torch.empty_like(x, dtype=torch.float16 if nv else torch.bfloat16)
    maxima = x.new_empty(len(x), dtype=torch.float32)
    _quantize_rows[(len(x),)](x, act, maxima, k, triton.next_power_of_2(k), nv, enable_fp_fusion=False)
    out = x.new_empty((rows, n))
    active = min(experts, rows)
    tiles = min(route[1].numel(), active + (rows - active) // 16)

    def launch(loader, bn, bk, stages=1, options=None):
        _grouped_mm[(tiles, n // bn)](act, weight, scales, maxima, amax if nv else maxima,
                                      den if nv else maxima, *route, out, rows, k, n, repeat, nv,
                                      16, bn, bk, LOADER=loader, num_warps=2, num_stages=stages,
                                      enable_fp_fusion=False, **(options or {}))

    launch(0, 32, 64)
    base = out.clone()
    assert torch.isfinite(base).all()
    serving = project(x, weight, scales, amax, den, route, rows, repeat)
    assert torch.equal(serving.view(torch.int16), base.view(torch.int16))
    if count > 1:
        solo = moe_align_block_size(ids[:1], 16, experts, torch.arange(experts, device="cuda", dtype=torch.int32),
                                    pad_sorted_ids=True, ignore_invalid_experts=True)
        alone = project(x[:8 // repeat], weight, scales, amax, den, solo, 8, repeat)
        assert torch.equal(alone.view(torch.int16), base[:8].view(torch.int16))
    variants = {"grouped": (0, 32, 64)}
    for kind, name in ((1, "packed"), (2, "lut")):
        for bn in (32, 16, 64):
            for bk in (64, 32, 128):
                variants[f"{name}-{bn}x{bk}"] = kind, bn, bk
    if schedule:
        # Keep the selected Mini shapes and two warps. Compare compiler
        # settings individually before considering any serving change.
        tile = (2, 32, 128 if nv else 64)
        variants = {"grouped": (0, 32, 64), "selected": tile,
                    "stages-2": (*tile, 2), "stages-3": (*tile, 3),
                    "kpack-2": (*tile, 1, {"kpack": 2})}
        for waves in (2, 3, 4):
            variants[f"waves-{waves}"] = (*tile, 1, {"waves_per_eu": waves})
        if nv and count == 1:
            variants["waves-3-nv16"] = (2, 16, 128, 1, {"waves_per_eu": 3})
    graphs, failures = {}, {}
    inner = 16 if count == 1 else 4 if count <= 16 else 1
    for name, params in variants.items():
        out.fill_(float("nan"))
        try:
            launch(*params)
        except Exception as exc:
            if not schedule or name in ("grouped", "selected"):
                raise
            failures[name] = dict(error=type(exc).__name__, reason=str(exc)[:500])
            continue
        different = out.view(torch.int16) != base.view(torch.int16)
        if different.any():
            failures[name] = dict(elements=int(different.sum()), first=different.nonzero()[0].tolist())
            continue
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(inner):
                launch(*params)
        out.fill_(float("nan"))
        graph.replay()
        assert torch.equal(out.view(torch.int16), base.view(torch.int16))
        graphs[name] = graph

    times = {name: [] for name in graphs}
    order = list(graphs)
    for i in range(12):
        for name in order:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[name].replay()
            end.record()
            end.synchronize()
            times[name].append(start.elapsed_time(end) / inner)
        order = order[1:] + order[:1]
    medians = {k: median(v) for k, v in times.items()}
    print(layer, projection, count, "baseline", medians["grouped"], "best",
          sorted(medians.items(), key=lambda p: p[1])[:4], "failures", failures, flush=True)
    return dict(layer=layer, projection=projection, format="nvfp4" if nv else "mxfp8",
                tokens=count, seed=seed, rejected=failures, graph_repeats=inner, samples_ms=times,
                median_ms=medians, weight_tensor=prefix, solo_vs_batch=count > 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schedule", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if checkpoint_check(args.checkpoint, hash_weights=True) or any(args.output.iterdir()):
        parser.error("Expected pinned Mini checkpoint and empty directory")
    from safetensors import safe_open
    from .bench import build_identity
    torch, devices = gpu()
    assert len(devices) == 1
    model = models()[MINI]
    identity = build_identity()
    if args.schedule and identity["mini_projection"] != "lut-32x128+lut-32x64":
        parser.error("The schedule sweep requires the selected two-warp Mini loader")
    save(args.output / "config.json", dict(revision=model["revision"], schedule=args.schedule, **identity))
    name, = [f["name"] for f in model["files"] if f["name"].startswith("model-")
             and f["name"].endswith(".safetensors")]
    with safe_open(str(args.checkpoint / name), framework="pt", device="cpu") as tensors:
        for layer in (0, 20):
            for projection in ("w13", "w2"):
                for tokens in (1, 2, 16, 512):
                    row = case(torch, tensors, layer, projection, tokens, 20261212, args.schedule)
                    append(args.output / "components.jsonl", row)


if __name__ == "__main__":
    main()
