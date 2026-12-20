"""Manual MI210-only comparison of the CPU-screened grouped expert decoders."""
import argparse
from hashlib import sha256
import os
from pathlib import Path

from cdna2.io import save
from cdna2.models import checkpoint_check, checkpoint_identity
from scripts import expert_candidates as candidate, expert_trial as trial, mini_loader
from scripts.mini_loader_device import inspect_launch


def digest_words(torch, tensor):
    return sha256(tensor.view(torch.int16).cpu().numpy()).hexdigest()


def decode(torch, env, mode, fmt, raw, scales):
    nv = fmt == "nvfp4"
    k = 128 if nv else 64
    out = torch.full((len(raw), 32, k), float("inf"), dtype=torch.float16 if nv else torch.bfloat16,
                     device="cuda")
    obj = env[mode]["decode"][(len(raw),)](raw, scales, out, BN=32, BK=k, NV=nv,
                                           LOADER=3 if mode == "packed16" else 2,
                                           num_warps=2, num_stages=1, enable_fp_fusion=False)
    return out, obj


def probes(torch, env):
    import numpy as np

    result = {}
    for fmt in trial.LAYERS:
        for name, raw, scales, expected, pairs in candidate.fixtures(fmt):
            allowed = candidate.eligible(fmt, raw, scales)
            modes = trial.modes(fmt, 64) if allowed else ["control"]
            trial.require(allowed == (name == "direct"), "Wrong fallback decision")
            w, s = torch.from_numpy(raw).cuda(), torch.from_numpy(scales).cuda()
            for mode in modes:
                out, obj = decode(torch, env, mode, fmt, w, s)
                got = out.view(torch.int16).cpu().numpy().view(np.uint16)
                candidate.compare_words(fmt, got, expected)
                record = inspect_launch(obj, mode, grouped=False)
                result[f"{fmt}/{name}/{mode}"] = dict(**record, output=sha256(got).hexdigest(), pairs=pairs)
    return result


def host_bank(torch, weights, fmt, layer, repeat):
    nv = fmt == "nvfp4"
    projection, k = ("w13", 2304) if repeat == 8 else ("w2", 1152)
    key = f"model.llm.layers.{layer}.mlp.experts.{projection}_weight"
    raw, scales = [weights.get_tensor(key + suffix).view(torch.uint8) for suffix in ("", "_scale")]
    trial.require(raw.shape == (128, 2304, k // (2 if nv else 1))
                  and scales.shape == (128, 2304, k // (16 if nv else 32)), "Unexpected Mini shape")
    # Read once before transfer. No per-token scan or unchecked fast path.
    trial.require(candidate.eligible(fmt, raw.numpy(), scales.numpy()), "Unexpected fallback in pinned bank")
    peaks = [weights.get_tensor(key + suffix) if nv else None
             for suffix in ("_amax", "_outer_scale_denominator")]
    if nv:
        for t, shape in zip(peaks, ((128,), (1,)), strict=True):
            trial.require(t.shape == shape and t.dtype == torch.float32 and torch.isfinite(t).all().item()
                          and (t > 0).all().item(), "Invalid outer factors")
    return raw, scales, *peaks


def load_bank(torch, env, weights, fmt, layer, repeat):
    nv = fmt == "nvfp4"
    w, s, *peaks = [t.cuda() if t is not None else None
                    for t in host_bank(torch, weights, fmt, layer, repeat)]
    codes = w.view(-1, 32, 64)
    groups = s.view(-1, 32, 8 if nv else 2)
    modes = trial.modes(fmt, 64)
    total = 0
    digest = sha256()
    for start in range(0, len(codes), 4096):
        sl = slice(start, start + 4096)
        for mode in modes:
            out, obj = decode(torch, env, mode, fmt, codes[sl], groups[sl])
            if start == 0:
                inspect_launch(obj, mode, grouped=False)
            if mode == "control":
                control = out.view(torch.int16)
                total += out.numel()
                trial.require(torch.isfinite(out).all().item(), "Nonfinite reference operand")
                digest.update(control.cpu().numpy())
            elif not torch.equal(control, out.view(torch.int16)):
                where = (control != out.view(torch.int16)).nonzero()[0].tolist()
                raise ValueError(dict(layer=layer, repeat=repeat, mode=mode, first_tile=start, offset=where))
    return (w, s, *peaks), dict(words=total, arms=modes, eligible=True, sha256=digest.hexdigest())


def check_buffers(case, args):
    rows, repeat, fmt = (case[key] for key in ("rows", "repeat", "format"))
    nv, k = fmt == "nvfp4", 2304 if repeat == 8 else 1152
    m = rows // repeat
    shapes = [(m, k), (128, 2304, k // (2 if nv else 1)), (128, 2304, k // (16 if nv else 32)),
              (m,), (128 if nv else m,), (1 if nv else m,), None, None, (1,), (rows, 2304)]
    types = ["float16" if nv else "bfloat16", "uint8", "uint8", "float32", "float32", "float32",
             "int32", "int32", "int32", "bfloat16"]
    for i, (t, shape, dtype) in enumerate(zip(args, shapes, types, strict=True)):
        if (not t.is_contiguous() or t.device != args[0].device or not t.data_ptr() or t.data_ptr() % 16
                or str(t.dtype).split(".")[-1] != dtype or (shape is not None and t.shape != shape)
                or (shape is None and (len(t.shape) != 1 or t.shape[0] < rows * (16 if i == 6 else 1)))):
            raise ValueError(f"Unexpected launch buffer {i}")


def launchers(env, case, args):
    rows, repeat, fmt = (case[key] for key in ("rows", "repeat", "format"))
    check_buffers(case, args)
    grid = (rows, 72)
    for mode in case["arms"]:
        cfg, options = trial.params(fmt, repeat, rows, mode)
        fn = env[mode]["grouped"][grid]

        def run(fn=fn, cfg=cfg, options=options):
            return fn(*args, rows, **cfg, **options)

        yield mode, run, dict(constants=cfg, options=options, grid=list(grid))


def compare(torch, ops, env, case, banks):
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size
    from scripts.fusion_compile import text_section

    rows, repeat, fmt = (case[key] for key in ("rows", "repeat", "format"))
    nv, k = fmt == "nvfp4", 2304 if repeat == 8 else 1152
    torch.manual_seed(trial.SEED)
    x = torch.randn((rows // repeat, k), device="cuda", dtype=torch.bfloat16)
    act = torch.empty_like(x, dtype=torch.float16 if nv else torch.bfloat16)
    mx = torch.empty(len(x), dtype=torch.float32, device="cuda")
    ops._quantize_rows[(len(x),)](x, act, mx, k, 4096 if repeat == 8 else 2048, nv, enable_fp_fusion=False)
    ids = torch.tensor(mini_loader.routes(case["pattern"], rows), device="cuda", dtype=torch.int32).view(-1, 8)
    mapping = torch.arange(128, dtype=torch.int32, device="cuda")
    data = dict(case=case, layers=[], timing={})
    calls = []
    for layer in case["layers"]:
        tensors = banks[layer, repeat]
        w, s, amax, den = tensors
        record = dict(layer=layer, steps=[])
        for step, routes in enumerate((ids, 127 - ids, ids)):
            route = moe_align_block_size(routes, 16, 128, mapping,
                                         pad_sorted_ids=True, ignore_invalid_experts=True)
            reference = ops.project(x, *tensors, route, rows, repeat)
            trial.require(torch.isfinite(reference).all().item(), "Nonfinite staged projection")
            check = dict(reference=digest_words(torch, reference), arms={})
            out = torch.empty_like(reference)
            args = (act, w, s, mx, amax if nv else mx, den if nv else mx, *route, out)
            retained = {}
            for mode, run, launch in launchers(env, case, args):
                out.fill_(float("nan"))
                obj = run()
                binary = inspect_launch(obj, mode, grouped=True)
                mismatch = out.view(torch.int16) != reference.view(torch.int16)
                if mismatch.any():
                    slot, column = mismatch.nonzero()[0].tolist()
                    raise ValueError(dict(case=case, layer=layer, step=step, mode=mode, slot=slot, column=column,
                                          expected=reference.view(torch.int16)[slot, column].item(),
                                          actual=out.view(torch.int16)[slot, column].item()))
                check["arms"][mode] = dict(**binary, **launch, words=out.numel(), output=digest_words(torch, out),
                                           text_sha256=sha256(text_section(obj.asm["hsaco"])).hexdigest())
                retained[mode] = run
            record["steps"].append(check)
            if step == 2:
                calls.append(retained)
        data["layers"].append(record)
    trial.check_case(case, data, capture=True)
    return data, calls


def measure(torch, calls, baseline, pick, rotating):
    """Use the same bank sequence for both members of each alternating pair."""
    series = {baseline: [], pick: []}
    for bank in calls:
        bank[baseline]()
        bank[pick]()
    torch.cuda.synchronize()
    for block in range(20):
        for name in list(series)[::1 if block % 2 == 0 else -1]:
            launches = [calls[(10 * block + i) % 4 if rotating else 0][name] for i in range(10)]
            start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
            start.record()
            for run in launches:
                run()
            stop.record()
            stop.synchronize()
            series[name].append(start.elapsed_time(stop) / 10)
    return trial.statistics(series[baseline], series[pick])


def execute(args, plan):
    from cdna2.components import gpu
    from cdna2.runtime import check_version
    from cdna2_inkling.ops import cdna2 as ops
    from safetensors import safe_open
    import triton

    trial.require(Path(ops.__file__).resolve() == (args.site / mini_loader.OPS).resolve()
                  and triton.__version__ == "3.9.0", "Wrong staged import or Triton")
    torch, devices = gpu()
    trial.require(len(devices) == 1 and "MI210" in devices[0]["name"], "Require one MI210")
    env = {mode: candidate.units(text, args.output / (mode + ".py"), mode)
           for mode, text in trial.sources(args.site).items()}
    report = dict(plan=plan, capture=args.capture, device_execution=True, qualifies=False,
                  triton=triton.__version__, vllm=check_version(), devices=devices,
                  probes=probes(torch, env), banks={}, results=[])
    banks, calls = {}, []
    with safe_open(str(args.checkpoint / plan["checkpoint"]), framework="pt", device="cpu") as weights:
        for fmt, layers in trial.LAYERS.items():
            for layer in layers:
                for repeat in (8, 1):
                    tensors, summary = load_bank(torch, env, weights, fmt, layer, repeat)
                    trial.require(summary["sha256"] == plan["decoded_sha256"][f"{layer}/{repeat}"],
                                  f"CPU operand mismatch for layer {layer}, repeat {repeat}")
                    banks[layer, repeat] = tensors
                    report["banks"][f"{layer}/{repeat}"] = summary
    for case in plan["cases"]:
        data, run = compare(torch, ops, env, case, banks)
        report["results"].append(data)
        calls.append(run)
    # A different bank, format or projection must never start timing after a failed check.
    trial.verify(plan, dict(report, capture=True), capture=True)
    if not args.capture:
        for result, launch in zip(report["results"], calls, strict=True):
            case = result["case"]
            for key in trial.pairs(case):
                baseline, policy = key.split("/")
                result["timing"][key] = measure(torch, launch, baseline, case["arms"][-1], policy == "rotating")
    trial.verify(plan, report, args.capture)
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--execute", action="store_true", required=True)
    cli.add_argument("--capture", action="store_true")
    for name in ("site", "checkpoint", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    if not __debug__ or os.environ.get("TRITON_INTERPRET", "0") != "0":
        cli.error("Require assertions and hardware mode")
    plan = trial.plan(args.site)
    identity = checkpoint_identity(args.checkpoint)
    trial.require(not checkpoint_check(args.checkpoint, hash_weights=True), "Require hash-verified Mini checkpoint")
    args.output.mkdir(parents=True, exist_ok=False)
    report = execute(args, plan)
    trial.require(identity == checkpoint_identity(args.checkpoint), "Mini changed during comparison")
    save(args.output / "summary.json", report)


if __name__ == "__main__":
    main()
