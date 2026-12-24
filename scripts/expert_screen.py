"""R1.8 synthetic projection screen. Run as python -m scripts.expert_screen."""

import argparse
import json
import math
import os
import re
import statistics
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Case:
    fmt: str
    part: str
    n: int
    k: int
    repeat: int
    routes: int

    @property
    def widths(self):
        return (8, 16, 32) if self.fmt == "mxfp4" else (16, 32)

    @property
    def rows(self):
        common = (1, 2, 4, 8, 16, 17, 32, 64, 128, 256, 512)
        return common + (504,) if self.fmt == "mxfp4" else common + (768, 1024, 4096)


def cases(model):
    if model == "nano":
        return (Case("mxfp4", "w1", 4096, 768, 10, 10), Case("mxfp4", "w2", 768, 4096, 1, 10))
    if model != "mini":
        raise ValueError(model)
    return tuple(
        Case(fmt, part, 2304, k, repeat, 8)
        for fmt in ("nvfp4", "mxfp8")
        for part, k, repeat in (("w13", 2304, 8), ("w2", 1152, 1))
    )


def spec(case, width, rows):
    """One source of launch constants for offline and device runs. Zero means control."""
    if width not in (0, *case.widths) or rows not in case.rows:
        raise ValueError("Unsupported projection case")
    opts = dict(num_stages=1, enable_fp_fusion=False)
    const = dict(K=case.k, N=case.n, REPEAT=case.repeat)
    if case.fmt == "mxfp4":
        sig = dict(X="*bf16", W="*u8", S="*u8", Ids="*i32", Y="*bf16")
        const.update(B=width or 16, TILED=bool(width), STORAGE=32 if width else 0)
        opts.update(num_warps=1)
    else:
        nv = case.fmt == "nvfp4"
        sig = dict(
            A="*fp16" if nv else "*bf16",
            W="*u8",
            S="*u8",
            RowMax="*fp32",
            WeightMax="*fp32",
            Den="*fp32",
            Sorted="*i32",
            Experts="*i32",
            Padded="*i32",
            Out="*bf16",
            R="i32",
        )
        const.update(NV=nv, BM=16, BN=width or 32, BK=128 if nv else 64, LOADER=3 if width else 2)
        opts.update(num_warps=2)
        if rows * case.routes == 8:
            opts.update(waves_per_eu=3)
    return sig, const, opts


def kernel(model):
    if model == "mini":
        from tests.helpers.mini_adaptive import grouped_kernel

        return grouped_kernel()
    from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four

    if "STORAGE" not in _expert_four.arg_names:
        raise RuntimeError("Include M2.24 in the tested wheel")
    return _expert_four


def compile_cases(model):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    fn = kernel(model)
    for c in cases(model):
        for width in (0, *c.widths):
            for rows in (1, 8) if model == "mini" else (1,):
                sig, const, opts = spec(c, width, rows)
                for aligned in (False, True):
                    attrs = (
                        {
                            (i,): [["tt.divisibility", 16]]
                            for i, t in enumerate(sig.values())
                            if t.startswith("*")
                        }
                        if aligned
                        else {}
                    )
                    binary = triton.compile(
                        ASTSource(fn=fn, signature=sig, constexprs=const, attrs=attrs),
                        target=GPUTarget("hip", "gfx90a", 64),
                        options=opts,
                    )
                    asm = binary.asm["amdgcn"]
                    stats = {k: int(v) for k, v in re.findall(r"\.(\w+_count):\s+(\d+)", asm)}
                    if not binary.asm["hsaco"] or (model == "mini" and "v_mfma" not in asm):
                        raise RuntimeError("Missing code object or Mini matrix instructions")
                    clean = all(stats.get(k) == 0 for k in ("vgpr_spill_count", "sgpr_spill_count"))
                    yield dict(
                        case=asdict(c),
                        width=width,
                        aligned=aligned,
                        options=opts,
                        stats=stats,
                        spill_free=clean,
                        triton=triton.__version__,
                    )


def paired(control, trial, measure, verify, rounds=5):
    """One warmed matched pair, verified before either order and after restoration."""
    if rounds < 5:
        raise ValueError("At least five trials per order")
    verify()
    results = {}
    for order in ("AB", "BA"):
        samples = {"A": [], "B": []}
        for _ in range(rounds):
            for key in order:
                ms = measure(control if key == "A" else trial)
                if not math.isfinite(ms) or ms <= 0:
                    raise ValueError("Invalid timing")
                samples[key].append(ms)
        results[order] = {
            key: dict(median=statistics.median(values), low=min(values), high=max(values))
            for key, values in samples.items()
        }
    verify()
    return results


def fixture(c, rows, seed, fn, device="cuda"):
    """Control and candidate intentionally coexist for measurement only."""
    import torch

    from vllm_cdna2.kernels.common.nvfp4.packed import Projection, align

    nano = c.fmt == "mxfp4"
    p = Projection(c.fmt, 512 if nano else 128, c.n, c.k, c.repeat)
    gen = torch.Generator().manual_seed(seed)
    w = torch.randint(256, p.weight_shape, dtype=torch.uint8, generator=gen)
    if c.fmt == "mxfp8":
        w.bitwise_and_(0xBF)  # keep finite E4M3 codes
    base = 56 if c.fmt == "nvfp4" else 127
    s = torch.randint(base - 3, base + 4, p.scale_shape, dtype=torch.uint8, generator=gen)
    count = rows * c.routes
    ids = torch.stack([torch.randperm(p.experts, generator=gen)[: c.routes] for _ in range(rows)]).int()
    x = torch.randn((count // c.repeat, c.k), generator=gen).to(
        device, dtype=torch.float16 if c.fmt == "nvfp4" else torch.bfloat16
    )
    raw = w.to(device), s.to(device)
    if nano:
        from vllm_cdna2.models.mistral5_nano.weights import tile_expert

        bank = tuple(
            torch.stack([tile_expert(t, 32, scales=i == 1) for t in a]).to(device)
            for i, a in enumerate((w, s))
        )
        route = (ids.to(device),)
        blocks = count
    else:
        from tests.helpers.expert_layout import tile

        tiled = torch.from_numpy(tile(p, w.numpy(), s.numpy())).to(device)
        bank = tiled, tiled
        slots, owners, padded = align(ids.flatten().tolist(), 0, p.experts)
        route = (
            torch.full((len(x),), 1536.0, device=device),
            torch.ones(p.experts, device=device),
            torch.ones(1, device=device),
            *(torch.tensor(a, device=device, dtype=torch.int32) for a in (slots, owners, padded)),
        )
        blocks = len(owners)

    def launch(width, out):
        _, const, opts = spec(c, width, rows)
        grid = (blocks, c.n // (width or (16 if nano else 32)))
        data = bank if width else raw
        args = (x, *data, *route, out) if nano else (x, *data, *route, out, count)

        def run():
            fn[grid](*args, **const, **opts)

        return run

    return launch


def check_equivalent(a, b, ref, out):
    import torch

    ref.fill_(float("nan"))
    out.fill_(float("nan"))
    a()
    b()
    if not torch.isfinite(ref).all() or not torch.equal(ref.view(torch.int16), out.view(torch.int16)):
        raise RuntimeError("Projection mismatch or nonfinite result")
    ref.fill_(float("nan"))
    a()
    if not torch.equal(ref.view(torch.int16), out.view(torch.int16)):
        raise RuntimeError("Control rollback mismatch")


def benchmark(model, requested):
    import torch

    if not os.getenv("SLURM_JOB_ID") or not torch.version.hip or os.getenv("TRITON_INTERPRET") == "1":
        raise RuntimeError("Requires an allocated ROCm Slurm job")
    gpu = torch.cuda.get_device_properties(0)
    if gpu.gcnArchName.split(":")[0] != "gfx90a":
        raise RuntimeError("Expected gfx90a")
    fn = kernel(model)
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))

    def measure(run):
        start.record()
        run()
        end.record()
        end.synchronize()
        return start.elapsed_time(end)

    for c in cases(model):
        for rows in requested or c.rows:
            ref = torch.empty((rows * c.routes, c.n), device="cuda", dtype=torch.bfloat16)
            out = torch.empty_like(ref)
            for seed in (2201, 2202):
                run = fixture(c, rows, seed, fn)
                a = run(0, ref)
                for width in c.widths:
                    b = run(width, out)
                    check_equivalent(a, b, ref, out)
                if seed == 2202:
                    for width in c.widths:
                        b = run(width, out)
                        timing = paired(a, b, measure, lambda a=a, b=b: check_equivalent(a, b, ref, out))
                        yield dict(
                            case=asdict(c),
                            rows=rows,
                            width=width,
                            ms=timing,
                            job=os.environ["SLURM_JOB_ID"],
                            gpu=gpu.name,
                            hip=torch.version.hip,
                            torch=torch.__version__,
                        )
                del a, b, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("nano", "mini"))
    parser.add_argument("--mode", choices=("plan", "compile", "bench"), default="plan")
    parser.add_argument("--rows", type=int, nargs="+")
    args = parser.parse_args()
    if args.rows and (args.mode != "bench" or not set(args.rows) <= set(cases(args.model)[0].rows)):
        parser.error("Use listed row counts with --mode bench")
    if args.mode == "plan":
        results = (dict(case=asdict(c), widths=c.widths, rows=c.rows) for c in cases(args.model))
    elif args.mode == "compile":
        results = compile_cases(args.model)
    else:
        results = benchmark(args.model, args.rows)
    for result in results:
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
