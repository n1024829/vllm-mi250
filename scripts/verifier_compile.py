"""Compile the Mini verifier screen for gfx90a without opening a GPU device."""
import argparse
from pathlib import Path

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2.io import save, sha
from cdna2.linear_timing import launches, shapes
from cdna2.verifier import kernels
from prefill_compile import inspect


def run(site, dest, rotation=False):
    dest.mkdir(parents=True)
    ns = kernels(site, dest)
    target = GPUTarget("hip", "gfx90a", 64)
    rows = {}

    def emit(label, name, args, params, warps, divisible=()):
        if label in rows:
            return
        fn = ns[name]
        sig = dict(zip((a for a in fn.arg_names if a not in params), args, strict=True))
        attrs = {(i,): [["tt.divisibility", 16]] for i, a in enumerate(fn.arg_names)
                 if sig.get(a, "").startswith("*") or a in divisible}
        opts = dict(num_warps=warps, num_stages=1, enable_fp_fusion=False)
        if name == "_k_group_sum_kernel":
            opts = {}  # serving uses Triton's defaults
        src = ASTSource(fn, signature=sig, constexprs=params, attrs=attrs)
        obj = triton.compile(src, target=target, options=opts)
        stats = inspect(obj, dest / label)
        if name.endswith("_mm") and not stats["instructions"]:
            raise ValueError(f"No matrix instructions for {label}")
        rows[label] = dict(name=name, constants=params, signature=sig, options=opts, stats=stats,
                           sha256=sha(dest / (label + ".hsaco")))

    fp, bf, i = "*fp32", "*bf16", "*i32"
    for r in (64, 128):
        emit(f"plan{r}", "_verify_plan", [i]*4, dict(R=r), 1)
    for nv in (True, False):
        for repeat, k in ((8, 2304), (1, 1152)):
            args = ["*fp16" if nv else bf, "*u8", "*u8", fp, fp, fp, i, i, i, bf, "i32"]
            params = dict(K=k, N=2304, REPEAT=repeat, NV=nv, BM=16, BN=32, BK=128 if nv else 64, LOADER=2)
            tag = ("nv" if nv else "mx") + ("13" if repeat == 8 else "2")
            for kind in (("grouped", "thin", "packed") if nv else ("grouped", "thin")):
                emit(f"{tag}_{kind}", f"_{kind}_mm", args, params, 2, ("R",))
                if rows[f"{tag}_{kind}"]["stats"]["instructions"] != rows[f"{tag}_grouped"]["stats"]["instructions"]:
                    raise ValueError("Review changed matrix instructions")
            if nv:
                emit(f"{tag}_thin64", "_thin_mm", args, dict(params, BK=64), 2, ("R",))
                if rows[f"{tag}_thin64"]["stats"]["instructions"] != rows[f"{tag}_grouped"]["stats"]["instructions"]:
                    raise ValueError("Review narrower matrix instructions")
    print("Expert code objects", len(rows), flush=True)
    for tokens in ((1, 5, 8, 10, 16) if rotation else (8, 16)):
        for streams, n, k, fp32 in shapes():
            out = fp if fp32 else bf
            for bn, warps, split in launches(streams, n):
                label = f"linear_{tokens}_{n}_{k}_{bn}_{warps}_{int(split)}"
                params = dict(N=n, K=k, BM=16, BN=bn)
                fn = "_grouped_linear_kernel" if streams else "_k_group_kernel"
                params.update(dict(BK=64) if streams else dict(SPLIT=split))
                signature = [bf, bf, fp if split else out, "i32"]
                if tokens == 1:
                    params["T" if streams else "M"] = 1
                    signature.pop()
                emit(label, fn, signature, params, warps,
                     ("T", "M") if tokens == 16 else ())
                if split:
                    emit(f"sum_{int(fp32)}", "_k_group_sum_kernel", [fp, out, "i32"],
                         dict(GROUPS=3, BLOCK=1024), 4, ("MN",))
    spilled = [k for k, v in rows.items() if any(v["stats"][f] for f in
               ("vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size", "scratch"))]
    save(dest / "summary.json", dict(compiler=triton.__version__, target="gfx90a:64", device_execution=False,
                                      kernels=rows, spills_or_scratch=spilled))
    print(len(rows), "code objects,", len(spilled), "with spills or scratch")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--rotation", action="store_true")
    run(**vars(parser.parse_args()))
