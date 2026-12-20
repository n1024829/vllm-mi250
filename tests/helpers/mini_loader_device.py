"""Future MI210 component screen. No serving, qualification or synthetic bypass."""
import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
from statistics import median

from scripts.mini_loader import Loaders, OPS, PIN, VARIANTS, compare, oracle, parameters, routes, select, units


def inspect_launch(compiled, mode, *, grouped):
    """Check the binary actually returned by the dispatch, including denorm mode."""
    asm = compiled.asm["amdgcn"]
    obj = compiled.asm["hsaco"]
    name = "_grouped_mm_" + mode if grouped else "_decode"
    if (not re.search(r"\.name:\s+" + re.escape(name) + r"\b", asm)
            or not obj.startswith(b"\x7fELF") or "gfx90a" not in asm
            or not re.search(r"\.wavefront_size:\s+64\b", asm)
            or not re.search(r"\.amdhsa_float_denorm_mode_16_64\s+3\b", asm)
            or (grouped and "v_mfma" not in asm)):
        raise ValueError(f"Missing or wrong dispatch, target or denormal mode for {name}")
    return dict(name=name, mode=mode, denorm=3, binary_sha256=sha256(obj).hexdigest(),
                assembly_sha256=sha256(asm.encode()).hexdigest())


def dequant(torch, envs):
    import numpy as np

    raw = np.tile(np.arange(256, dtype=np.uint8), 256).reshape(-1, 32, 64)
    scales = np.repeat(np.arange(256, dtype=np.uint8), 32).reshape(-1, 32, 8)
    expected = oracle(raw, scales)
    packed = torch.from_numpy(raw).cuda()
    scale = torch.from_numpy(scales).cuda()
    result = {}
    for mode, env in envs.items():
        words = torch.full(expected.shape, float("inf"), dtype=torch.float16, device="cuda")
        obj = env["_decode"][(len(expected),)](packed, scale, words, BN=32, BK=128, NV=True,
                                               LOADER=2 if mode == "control" else 3,
                                               num_warps=2, num_stages=1, enable_fp_fusion=False)
        dispatch = inspect_launch(obj, mode, grouped=False)
        observed = words.cpu().numpy()
        compare(observed, expected)
        if mode == "control":
            control = observed
        elif compare(observed, control) != 0:
            raise ValueError(f"{mode} device operand word mismatch")
        result[mode] = dict(dispatch=dispatch, exact_words=observed.size, sha256=sha256(observed).hexdigest())
    return result


def statistics(samples):
    expected = set(samples)
    if "control" not in expected or len(expected) > 2 or not expected <= set(VARIANTS):
        raise ValueError("Malformed component pairing")
    for times in samples.values():
        if len(times) != 20 or not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError("Incomplete or invalid component samples")
    result = dict(samples_ms=samples, medians_ms={k: median(v) for k, v in samples.items()})
    if len(expected) == 2:
        candidate, = expected - {"control"}
        ratios = [a/b for a, b in zip(samples["control"], samples[candidate], strict=True)]
        result.update(paired_speed_ratio=median(ratios), paired_mad=median(abs(r-median(ratios)) for r in ratios),
                      by_launch_order=[median(ratios[::2]), median(ratios[1::2])])
    return result


def event_blocks(torch, calls):
    # Retain inputs. Exclude validation and selection from event intervals.
    samples = {name: [] for name in calls}
    for i in range(4):
        for name in list(calls)[::1 if i % 2 == 0 else -1]:
            calls[name]()
    torch.cuda.synchronize()
    for i in range(20):
        for name in list(calls)[::1 if i % 2 == 0 else -1]:
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for _ in range(10):
                calls[name]()
            stop.record()
            stop.synchronize()
            samples[name].append(start.elapsed_time(stop) / 10)
    return statistics(samples)


def component(torch, ops, envs, config, tensors, repeat, nv, rows, pattern, timed):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from scripts.fusion_compile import text_section

    requested = config.w13 if repeat == 8 else config.w2
    expected = requested if nv and rows in (64, 128) else "control"
    weight, scale, amax, den = tensors
    k = 2304 if repeat == 8 else 1152
    if ((weight.shape, scale.shape) != ((128, 2304, k//(2 if nv else 1)), (128, 2304, k//(16 if nv else 32)))
            or not weight.is_contiguous() or not scale.is_contiguous()):
        raise ValueError("Unexpected checkpoint dimensions")
    torch.manual_seed(8411)
    x = torch.randn((rows//repeat, k), device="cuda", dtype=torch.bfloat16)
    ids = torch.tensor(routes(pattern, rows), dtype=torch.int32, device="cuda").reshape(-1, 8)
    route = moe_align_block_size(ids, 16, 128, torch.arange(128, dtype=torch.int32, device="cuda"),
                                 pad_sorted_ids=True, ignore_invalid_experts=True)
    reference = ops.project(x, *tensors, route, rows, repeat)
    if not torch.isfinite(reference).all():
        raise ValueError("Nonfinite reference")
    act = torch.empty_like(x, dtype=torch.float16 if nv else torch.bfloat16)
    mx = torch.empty(len(x), dtype=torch.float32, device="cuda")
    ops._quantize_rows[(len(x),)](x, act, mx, k, 4096 if repeat == 8 else 2048, nv, enable_fp_fusion=False)
    out = torch.empty_like(reference)
    args = (act, weight, scale, mx, amax if nv else mx, den if nv else mx, *route, out)
    selected = select(config, repeat, nv, rows, k, 2304, args)
    if selected != expected:
        raise ValueError(f"Silent fallback or wrong selection for {repeat}, {rows}, {nv}")
    report = dict(projection="w13" if repeat == 8 else "w2", format="nvfp4" if nv else "mxfp8",
                  rows=rows, pattern=pattern, requested=requested, selected=selected,
                  addresses_mod16=[x.data_ptr() % 16 for x in args], launches={})
    calls = {}
    for mode in dict.fromkeys(("control", selected)):
        constants, opts = parameters(mode, repeat, nv, rows)
        kernel = envs[mode]["_grouped_mm"]
        grid = (min(route[1].numel(), rows), 72)

        def launch(kernel=kernel, constants=constants, opts=opts):
            return kernel[grid](*args, rows, **constants, **opts)

        out.fill_(float("nan"))
        obj = launch()
        binary = inspect_launch(obj, mode, grouped=True)
        binary["text_sha256"] = sha256(text_section(obj.asm["hsaco"])).hexdigest()
        mismatch = out.view(torch.int16) != reference.view(torch.int16)
        if mismatch.any():
            slot, col = mismatch.nonzero()[0].tolist()
            raise ValueError(dict(mode=mode, slot=slot, column=col, case=report,
                                  expected=reference.view(torch.int16)[slot, col].item(),
                                  actual=out.view(torch.int16)[slot, col].item()))
        if mode != "control" and binary["text_sha256"] == report["launches"]["control"]["text_sha256"]:
            raise ValueError("Candidate reused control machine code")
        report["launches"][mode] = dict(**binary, options=opts, constants=constants, grid=grid,
                                          exact_words=out.numel(), output_sha256=sha256(out.view(torch.int16).cpu().numpy()).hexdigest())
        calls[mode] = launch
    if timed:
        report["timing"] = event_blocks(torch, calls)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--capture", action="store_true", help="Arithmetic and trace only. Never report timings.")
    for key in ("checkpoint", "site", "output"):
        cli.add_argument("--"+key, type=Path, required=True)
    for key in ("w13", "w2"):
        cli.add_argument("--"+key, choices=VARIANTS, default="control")
    args = cli.parse_args()
    if not args.execute or not __debug__ or os.environ.get("TRITON_INTERPRET", "0") != "0":
        cli.error("Require explicit --execute, assertions on and real device mode")
    from cdna2 import fusion
    from cdna2.models import MINI, checkpoint_check, models
    from cdna2.runtime import check_version
    identity = fusion.verify(args.site, "control", args.site)
    if sha256((args.site / OPS).read_bytes()).hexdigest() != PIN or checkpoint_check(args.checkpoint, hash_weights=True):
        cli.error("Require pinned Mini control and hash-verified checkpoint")
    from cdna2.components import gpu
    from cdna2_inkling.ops import cdna2 as ops
    from safetensors import safe_open
    import triton

    if Path(ops.__file__).resolve() != (args.site / OPS).resolve():
        cli.error("Wrong staged plugin import")
    torch, devices = gpu()
    if len(devices) != 1 or "MI210" not in devices[0]["name"]:
        cli.error("Require one MI210")
    args.output.mkdir(parents=True, exist_ok=False)
    config = Loaders(args.w13, args.w2)
    envs = {m: units(args.site, args.output, m, labelled=True)
            for m in dict.fromkeys(("control", config.w13, config.w2))}
    model = models()[MINI]
    path, = [args.checkpoint / f["name"] for f in model["files"] if f["name"].startswith("model-")
             and f["name"].endswith(".safetensors")]
    report = dict(component_only=True, qualifies=False, capture=args.capture, seed=8411, site=identity,
                  source_sha256=PIN, revision=model["revision"], vllm=check_version(), triton=triton.__version__,
                  devices=devices, operands=dequant(torch, envs), checks=[], timings=[])
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        for timed in ((False,) if args.capture else (False, True)):
            for nv in (True, False):
                for repeat in (8, 1):
                    key = "model.llm.layers.{}.mlp.experts.{}_weight".format(0 if nv else 20, "w13" if repeat == 8 else "w2")
                    w, s = [weights.get_tensor(key+suffix).view(torch.uint8).cuda() for suffix in ("", "_scale")]
                    peaks = [weights.get_tensor(key+suffix).cuda() if nv else None
                             for suffix in ("_amax", "_outer_scale_denominator")]
                    for rows in (8, 64, 128):
                        for pattern in (("repeated", "skewed", "dispersed") if rows > 8 else ("repeated",)):
                            case = component(torch, ops, envs, config, (w, s, *peaks), repeat, nv, rows, pattern, timed)
                            report["timings" if timed else "checks"].append(case)
    if len(report["checks"]) != 28 or len(report["timings"]) != (0 if args.capture else 28):
        raise ValueError("Incomplete component matrix")
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
