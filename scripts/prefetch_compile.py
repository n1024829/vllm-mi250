"""Offline gfx90a screen. Save machine code and reject spills before device timing."""

import argparse
from pathlib import Path
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2.io import save, sha
from cdna2.linear_timing import shapes
from scripts.mini_kv_probe import params
from scripts.prefetch_variants import load
from prefill_compile import inspect


def dense_shape(tokens, streams, n):
    if streams:
        return (
            (16, 16, 1, False)
            if tokens == 1 and n == 64
            else (16 if tokens <= 128 else 32, 32 if n <= 64 else 64, 4, False)
        )
    if tokens == 1:
        return (16, 32, 2, False) if n == 8600 else (16, 16, 2 if n == 32 else 1, n != 6552)
    return (16, 32, 4, True) if tokens <= 16 else (32, 64, 4, True)


def compile_all(site, dest):
    if triton.__version__ != "3.9.0":
        raise ValueError("Expected offline Triton 3.9.0")
    dest.mkdir(parents=True)
    ns = load(site, dest)
    rows = {}
    result = dict(
        cpu_only=True,
        target="gfx90a",
        compiler=triton.__version__,
        generated=sha(dest / "components.py"),
        objects=rows,
        complete=False,
    )

    def emit(label, name, types, config, warps=2, stages=1, aligned=(), attention=False, **extra):
        fn = ns[name]
        sig = dict(zip((a for a in fn.arg_names if a not in config), types, strict=True))
        attrs = {
            (idx,): [["tt.divisibility", 16]]
            for idx, a in enumerate(fn.arg_names)
            if sig.get(a, "").startswith("*") or a in aligned
        }
        opts = dict(num_warps=warps, num_stages=stages, enable_fp_fusion=attention, **extra)
        src = ASTSource(fn, signature=sig, constexprs=config, attrs=attrs)
        obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=opts)
        stats = inspect(obj, dest / label)
        asm = obj.asm["amdgcn"]
        stats["occupancy"] = int(re.search(r"; Occupancy:\s+(\d+)", asm)[1])
        stats["barriers"] = len(re.findall(r"^\s*s_barrier\b", asm, re.M))
        stats["vm_waits"] = len(re.findall(r"^\s*s_waitcnt.*vmcnt", asm, re.M))
        stats["prefetch_ir"] = obj.asm["ttgir"].count("async_copy_global_to_local")
        if name != "_pair_plan" and not stats["mfma"]:
            raise ValueError("Missing matrix instructions in " + label)
        spill = any(
            stats[k]
            for k in ("vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size", "scratch")
        )
        rows[label] = dict(
            name=name,
            signature=sig,
            options=opts,
            constants=config,
            aligned=list(aligned),
            stats=stats,
            spill=spill,
            object_sha256=sha(dest / (label + ".hsaco")),
        )
        print(label, stats["vgpr_count"], stats["shared"], stats["occupancy"], spill, flush=True)
        if len(rows) % 10 == 0:
            save(dest / "summary.json", result)

    bf, fp, i = "*bf16", "*fp32", "*i32"
    for blocks in (248, 376):
        emit("plan_" + str(blocks), "_pair_plan", [i] * 3, dict(Blocks=blocks), 4)
    for nv in (True, False):
        for repeat, k in ((8, 2304), (1, 1152)):
            tag = ("nv" if nv else "mx") + ("13" if repeat == 8 else "2")
            sig = ["*fp16" if nv else bf, "*u8", "*u8", fp, fp, fp, i, i, i, bf, "i32"]
            cfg = dict(K=k, N=2304, REPEAT=repeat, NV=nv, BM=16, BN=32, BK=128 if nv else 64, LOADER=2)
            for mode in ("single", "pair"):
                for loader in ("lut", "int") if nv else ("lut",):
                    base = "_" + mode + "_" + loader
                    for stage in (1, 2, 3, 0):
                        label = tag + base + ("_next" if not stage else "_s" + str(stage))
                        emit(
                            label,
                            base + ("_next" if not stage else ""),
                            ([i] if mode == "pair" else []) + sig,
                            cfg,
                            stages=stage or 1,
                            aligned=("R",),
                        )
                        if mode == "single":
                            # trim/direct four do not have 16-divisible routed row counts at C1.
                            emit(
                                label + "_tail",
                                base + ("_next" if not stage else ""),
                                sig,
                                cfg,
                                stages=stage or 1,
                            )
    for tokens in (1, 8, 16, 512):
        for streams, n, k, fp32 in shapes():
            bm, bn, warps, split = dense_shape(tokens, streams, n)
            cfg = dict(N=n, K=k, BM=bm, BN=bn)
            cfg.update(dict(BK=64) if streams else dict(SPLIT=split))
            sig = [bf, bf, fp if split or fp32 else bf, "i32"]
            if tokens == 1:
                cfg["T" if streams else "M"] = 1
                sig.pop()
            for stage in (1, 2, 3):
                emit(
                    f"dense_{tokens}_{streams}_{n}_{k}_s{stage}",
                    "_grouped_linear_kernel" if streams else "_k_group_kernel",
                    sig,
                    cfg,
                    warps,
                    stage,
                    ("M", "T") if tokens >= 16 else (),
                )
    for window in (-1, 1023):
        for q in (4, 16):
            cfg = dict(params(32, q), WINDOW=window)
            for tag, fn in (("base", "_rel_attention_kernel"), ("page", "_ahead_page"), ("kv", "_ahead_kv")):
                for warps in (4, 8):
                    emit(
                        f"attn_{window}_{q}_{warps}_{tag}",
                        fn,
                        [bf] * 4 + [fp, fp, i, i, i, "fp32"] + ["i32"] * 16,
                        cfg,
                        warps,
                        aligned=(
                            "stride_qt",
                            "stride_qh",
                            "stride_bt",
                            "stride_bh",
                            "stride_ot",
                            "stride_oh",
                        ),
                        attention=True,
                    )
    result["complete"] = True
    save(dest / "summary.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("site", type=Path)
    cli.add_argument("dest", type=Path)
    compile_all(**vars(cli.parse_args()))
