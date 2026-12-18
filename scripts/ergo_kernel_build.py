"""Compile the isolated Ergo candidates and their controls without a GPU."""
import argparse
import hashlib
import os
from pathlib import Path
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2 import ergo_fusion as base, ergo_kernel_ops as ops, packed, packed_ops
from cdna2.io import save, sha
from fusion_compile import text_section


TARGET = GPUTarget("hip", "gfx90a", 64)


def loop_counts(asm, bk):
    """Normalise emitted vector instructions for a two-wave 16x32 tile.

    LLVM may lay out loop blocks before the header. Count the entire span,
    excluding prologue and epilogue, and verify the amount of matrix work.
    """
    body = asm.split(".Lfunc_end0:")[0].splitlines()
    marks = [i for i, line in enumerate(body) if "in Loop:" in line or "This Inner Loop Header" in line]
    if not marks:
        raise ValueError("Review the gfx90a loop layout")
    end = next(i for i in range(marks[-1]+1, len(body)) if body[i].startswith(".LBB"))
    ops = [line.strip().split()[0] for line in body[marks[0]:end] if line.lstrip().startswith("v_")]
    factor = 128 // bk
    mfma = sum(op.startswith("v_mfma_f32_16x16x16bf16") for op in ops) * factor
    if 128 % bk or mfma != 8:
        raise ValueError("Unexpected BF16 matrix instruction count")
    return dict(vector_ops_per_128=len(ops)*factor, bf16_mfma_per_128=mfma)


def vector_loop(asm, rows, warps):
    lines = asm.split(".Lfunc_end0:")[0].splitlines()
    start, = [i for i, line in enumerate(lines) if "This Inner Loop Header" in line]
    header = lines[start].split(":")[0]
    end = next(i for i in range(start+1, len(lines))
               if lines[i].strip().endswith(header) and "s_cbranch" in lines[i])
    ops = [line.strip().split()[0] for line in lines[start:end] if line.lstrip().startswith("v_")]
    # LLVM unrolls by different amounts. Each FP32 accumulation adds one
    # product, packed add contributes two, per lane of each wave.
    adds = sum(2 if op == "v_pk_add_f32" else int(op.startswith("v_add_f32")) for op in ops)
    k, remainder = divmod(adds * 64 * warps, rows)
    if remainder or k not in (128, 256, 512):
        raise ValueError("Review matvec unroll")
    return dict(loop_vector_ops=len(ops), loop_k=k, vector_ops_per_128=len(ops)*128/k,
                wave_ops_per_8x128=len(ops)*warps*8*128/(k*rows),
                barriers_per_128=sum(
                    line.strip().startswith("s_barrier") for line in lines[start:end])*128/k,
                fp16_conversions=sum("cvt_f32_f16" in op for op in ops))


def inspect(obj, path, kind, const):
    for ext in ("ttir", "ttgir", "llir", "amdgcn", "hsaco"):
        raw = obj.asm[ext]
        path.with_suffix("." + ext).write_bytes(raw if isinstance(raw, bytes) else raw.encode())
    asm, ir, blob = (obj.asm[key] for key in ("amdgcn", "ttir", "hsaco"))
    if (not blob.startswith(b"\x7fELF\x02\x01") or int.from_bytes(blob[18:20], "little") != 224
            or obj.metadata.target != TARGET or "gfx90a" not in asm):
        raise ValueError("Expected gfx90a ELF")
    code = text_section(blob)
    fields = ("wavefront_size", "vgpr_count", "sgpr_count", "agpr_count", "vgpr_spill_count",
              "sgpr_spill_count", "private_segment_fixed_size")
    stats = {f: int(re.search(r"\." + f + r":\s+(\d+)", asm)[1]) for f in fields}
    stats.update(text_sha256=hashlib.sha256(code).hexdigest(), text_bytes=len(code),
                 shared=obj.metadata.shared, scratch_ops=len(re.findall(r"\bscratch_\w+", asm)),
                 wide=len(re.findall(r"arith\.(muli|shli)[^\n]*:\s*i64", ir)))
    stats["spill_free"] = not any(stats[k] for k in ("scratch_ops", "vgpr_spill_count", "sgpr_spill_count",
                                                     "private_segment_fixed_size"))
    if stats["wavefront_size"] != 64 or "atomic_" in asm:
        raise ValueError(f"Review codegen for {path}: {stats}")
    if kind in ("group", "vec"):
        if not stats["wide"]:
            raise ValueError("Missing wide address calculation")
        if const.get("RELU2") and not re.search(
                r"(%\w+) = arith.truncf [^\n]*bf16[^\n]*\n\s*%\w+ = arith.extf \1 ", ir):
            raise ValueError(f"Missing BF16 intermediate in {path}")
        if const.get("MODE") == "integer" and re.search(r"\bv_\w+_f16\b", asm):
            raise ValueError("Unexpected FP16 dependency")
        stats.update(vector_loop(asm, const["ROWS"], obj.metadata.num_warps)
                     if kind == "vec" else loop_counts(asm, const["BK"]))
    return stats


def build(output):
    output.mkdir(parents=True, exist_ok=False)
    manifest = {}
    bf, fp, u8, i = "*bf16", "*fp32", "*u8", "*i32"
    vec = [bf, u8, u8, i, bf]
    group = [bf, u8, u8, i, i, i, bf, "i32"]
    merge = [bf, bf, fp, fp, i, fp]

    def emit(label, kind, fn, types, const, alignment, warps):
        sig = dict(zip((a for a in fn.arg_names if a not in const), types, strict=True))
        attrs = {(idx,): [["tt.divisibility", alignment]] for idx, a in enumerate(fn.arg_names)
                 if alignment > 1 and sig.get(a, "").startswith("*")}
        options = dict(num_warps=warps, enable_fp_fusion=False)
        if kind == "group":
            options["num_stages"] = 1
        obj = triton.compile(ASTSource(fn, signature=sig, constexprs=const, attrs=attrs),
                             target=TARGET, options=options)
        stats = inspect(obj, output / label, kind, const)
        manifest[label] = dict(kind=kind, kernel=fn.fn.__name__, signature=sig, alignment=alignment,
                               options=options, parameters=const, stats=stats)
        print(label, stats.get("vector_ops_per_128"), stats["vgpr_count"], stats["shared"], flush=True)

    for stage in ("up", "relu2", "down"):
        down = stage == "down"
        k, n = (4096, 8192) if down else (8192, 4096)
        common = dict(K=k, N=n, DOWN=down, RELU2=stage == "relu2")
        p = packed.Projection("mxfp4", 256, n, k, 1 if down else 8)
        for alignment in (1, 8, 16):
            prefix = f"{stage}-a{alignment}-"
            emit(prefix+"vec-base", "vec", base.routed, vec, dict(common, ROWS=8), alignment, 4)
            if stage != "relu2":
                schedule = p.schedule(aligned=alignment == 16)
                params = dict(schedule, RowMax=None, WeightMax=None, Den=None)
                emit(prefix+"group-base", "group", packed_ops.grouped_mm, group, params, alignment, 2)
            for mode in ("integer", "folded"):
                args = dict(common, MODE=mode)
                for rows, warps in ((8, 4), (4, 2), (4, 4)):
                    emit(prefix+f"vec-{mode}-{rows}x{warps}", "vec", ops.routed, vec,
                         dict(args, ROWS=rows), alignment, warps)
                for bk in (64, 128):
                    emit(prefix+f"group-{mode}-{bk}", "group", ops.grouped, group,
                         dict(args, BK=bk), alignment, 2)
    for alignment in (1, 8, 16):
        prefix = f"merge-a{alignment}-"
        emit(prefix+"rolled", "merge", base.merge, merge+[bf], dict(WIDTH=8192, ORDERED=False), alignment, 4)
        emit(prefix+"inverse", "merge", ops.inverse, [bf, bf, fp], dict(WIDTH=8192), alignment, 4)
        for tile in (512, 1024, 2048):
            emit(prefix+str(tile), "merge", ops.apply, merge+[fp, bf],
                 dict(WIDTH=8192, TILE=tile), alignment, 4)
    save(output / "manifest.json", dict(target="hip:gfx90a:64", triton=triton.__version__,
         device_execution=False, measured_speedup=None, kernels=manifest, compiler=sha(__file__),
         sources={m.__name__: sha(m.__file__) for m in (base, ops, packed, packed_ops)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if os.environ.get("TRITON_INTERPRET") != "0" or triton.__version__ != "3.9.0" or not __debug__:
        parser.error("Use Triton 3.9.0, TRITON_INTERPRET=0 and enable assertions")
    build(args.output)
