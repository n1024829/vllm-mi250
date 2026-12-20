"""Isolated Mini verifier component screen. Never installed as a serving path."""

import argparse
from pathlib import Path
from statistics import median

from vllm_cdna2.catalog import MINI, checkpoint_check, checkpoint_identity, models
from vllm_cdna2.io import append, save, sha
from vllm_cdna2.models.inkling2_mini.components import gpu
from vllm_cdna2.models.inkling2_mini.verifier import (
    PATTERNS,
    PLANNED,
    SEED,
    audit,
    expert_arms,
    histogram,
    kernels,
    routes,
)
from vllm_cdna2.runtime import build_identity, check_version


def measure(torch, ns, bank, tokens, pattern, nv):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

    from vllm_cdna2.models.inkling2.backend.ops.cdna2 import _quantize_rows, project

    r = 8 * tokens
    mapping = torch.arange(128, dtype=torch.int32, device="cuda")
    ids = torch.tensor(routes(tokens, pattern), dtype=torch.int32, device="cuda")
    original = ids.clone()
    changed = torch.tensor(
        routes(tokens, "skew" if pattern != "skew" else "spread", SEED + 1), device="cuda", dtype=torch.int32
    )
    plan = tuple(torch.empty(size, device="cuda", dtype=torch.int32) for size in (16 * r, r, 1))
    data, outputs = [], []
    for repeat, k in ((8, 2304), (1, 1152)):
        x = torch.randn((r // repeat, k), device="cuda", dtype=torch.bfloat16)
        act = torch.empty_like(x, dtype=torch.float16 if nv else torch.bfloat16)
        peaks = torch.empty(len(x), device="cuda", dtype=torch.float32)
        _quantize_rows[(len(x),)](x, act, peaks, k, 4096 if repeat == 8 else 2048, nv, enable_fp_fusion=False)
        data.append((x, act, peaks))
        outputs.append(torch.empty((r, 2304), dtype=torch.bfloat16, device="cuda"))

    def aligned():
        return moe_align_block_size(ids, 16, 128, mapping, pad_sorted_ids=True, ignore_invalid_experts=True)

    def reference():
        route = aligned()
        return [
            project(row[0], *params, route, r, repeat)
            for row, params, repeat in zip(data, bank, (8, 1), strict=True)
        ]

    def launch(arm):
        if arm in PLANNED:
            ns["_verify_plan"][(r,)](ids, *plan, R=r, num_warps=1, num_stages=1, enable_fp_fusion=False)
            route = plan
        else:
            route = aligned()
        # Independent W13 and W2 inputs isolate the projections and shared routing cost.
        for idx, (repeat, k) in enumerate(((8, 2304), (1, 1152))):
            _, act, peaks = data[idx]
            weight, scales, amax, den = bank[idx]
            name = "_grouped_mm"
            if arm in ("thin", "thin64"):
                name = "_thin_mm"
            elif arm == ("packed_w13", "packed_w2")[idx]:
                name = "_packed_mm"
            grid = (min(route[1].numel(), r), 2304 // 32)
            ns[name][grid](
                act,
                weight,
                scales,
                peaks,
                amax if nv else peaks,
                den if nv else peaks,
                *route,
                outputs[idx],
                r,
                K=k,
                N=2304,
                REPEAT=repeat,
                NV=nv,
                BM=16,
                BN=32,
                BK=128 if nv and arm != "thin64" else 64,
                LOADER=2,
                num_warps=2,
                num_stages=1,
                enable_fp_fusion=False,
            )

    def check(arm, expected):
        if arm in PLANNED:
            audit(ids.tolist(), plan[0].tolist(), plan[1].tolist(), plan[2].item())
        differences = 0
        for actual, target in zip(outputs, expected, strict=True):
            if not torch.isfinite(target).all():
                raise ValueError("Nonfinite reference projection")
            differences += int((actual.view(torch.int16) != target.view(torch.int16)).sum())
        if differences and arm == "control":
            raise ValueError(f"Control differs from serving for {tokens} rows, {pattern}, nv={nv}")
        return differences

    def poison():
        for out in outputs:
            out.fill_(float("nan"))
        for temp in plan:
            temp.fill_(-3)

    graphs, rejected = {}, {}
    for arm in expert_arms(nv):
        ids.copy_(original)
        expected = reference()
        poison()
        launch(arm)
        if errors := check(arm, expected):
            rejected[arm] = errors
            continue
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch(arm)
        for case in (changed, original):
            ids.copy_(case)
            expected = reference()
            poison()
            graph.replay()
            if errors := check(arm, expected):
                rejected[arm] = errors
                break
        else:
            graphs[arm] = graph
    ids.copy_(original)
    arms = list(graphs)
    samples = {arm: [] for arm in arms}
    for step in range(15):
        shift = step % len(arms)
        for arm in arms[shift:] + arms[:shift]:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            graphs[arm].replay()
            end.record()
            end.synchronize()
            samples[arm].append(start.elapsed_time(end))
    return dict(
        **histogram(ids.tolist()),
        pattern=pattern,
        format="nvfp4" if nv else "mxfp8",
        rejected=rejected,
        samples_ms=samples,
        median_ms={arm: median(s) for arm, s in samples.items()},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    identity = checkpoint_identity(args.checkpoint)
    if any(args.output.iterdir()) or checkpoint_check(args.checkpoint, hash_weights=True):
        parser.error("Expected an empty output directory and verified Mini checkpoint")
    from safetensors import safe_open

    torch, devices = gpu()
    if len(devices) != 1:
        parser.error("Expose one gfx90a device")
    torch.manual_seed(SEED)
    ns = kernels()
    save(
        args.output / "config.json",
        dict(
            seed=SEED,
            vllm=check_version(),
            **build_identity(),
            revision=models()[MINI]["revision"],
            devices=devices,
            fixture="real weights, synthetic routes and inputs",
            source=sha(Path(__file__).with_name("verifier_projections.py")),
            planner=sha(Path(__file__).with_name("verifier_ops.py")),
        ),
    )
    (path,) = args.checkpoint.glob("model-*.safetensors")
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        for layer in (0, 20):
            bank = []
            for proj in ("w13", "w2"):
                key = f"model.llm.layers.{layer}.mlp.experts.{proj}_weight"
                w, s = [
                    weights.get_tensor(key + suffix).view(torch.uint8).cuda() for suffix in ("", "_scale")
                ]
                k = 2304 if proj == "w13" else 1152
                if (
                    tuple(w.shape) != (128, 2304, k // (2 if layer == 0 else 1))
                    or tuple(s.shape) != (128, 2304, k // (16 if layer == 0 else 32))
                    or any(t.data_ptr() % 16 or not t.is_contiguous() for t in (w, s))
                ):
                    raise ValueError(f"Unexpected packed layout for {key}")
                amax = weights.get_tensor(key + "_amax").cuda() if layer == 0 else None
                den = weights.get_tensor(key + "_outer_scale_denominator").cuda() if layer == 0 else None
                bank.append((w, s, amax, den))
            for tokens in (8, 16):
                for pattern in PATTERNS:
                    result = measure(torch, ns, bank, tokens, pattern, layer == 0)
                    append(args.output / "components.jsonl", result)
                    print(layer, tokens, pattern, result["median_ms"], flush=True)
    if checkpoint_identity(args.checkpoint) != identity:
        raise ValueError("Mini snapshot changed during measurement")
    save(
        args.output / "complete.json",
        dict(
            cases=4 * len(PATTERNS),
            checkpoint_verified=True,
            config=sha(args.output / "config.json"),
            data=sha(args.output / "components.jsonl"),
        ),
    )


if __name__ == "__main__":
    main()
