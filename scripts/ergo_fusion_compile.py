"""Offline gfx90a resource comparison for Ergo. No device or serving calls."""
import argparse
import hashlib
from pathlib import Path
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2 import ergo_fusion as candidate, triton_ops as old
from cdna2.io import save, sha
from fusion_compile import text_section


def compile_all(output):
    if triton.__version__ != "3.9.0":
        raise ValueError("Recheck reduction lowering for the new compiler")
    output.mkdir(parents=True, exist_ok=False)
    target = GPUTarget("hip", "gfx90a", 64)
    bf, fp, u8, ids = "*bf16", "*fp32", "*u8", "*i32"
    projection = [bf, u8, u8, ids, bf]
    merge = [bf, bf, fp, fp, ids, fp, bf]
    records = []

    def emit(case, kernel, dtypes, **constants):
        signature = dict(zip((k for k in kernel.arg_names if k not in constants), dtypes, strict=True))
        options = dict(num_warps=4, enable_fp_fusion=kernel is old.grouped_matvec)
        ir = ASTSource(kernel, signature=signature, constexprs=constants)
        obj = triton.compile(ir, target=target, options=options)
        asm, ttir, blob = (obj.asm[k] for k in ("amdgcn", "ttir", "hsaco"))
        if (not blob.startswith(b"\x7fELF") or obj.metadata.target != target or "gfx90a" not in asm
                or int.from_bytes(blob[18:20], "little") != 224):
            raise ValueError("Unexpected target")
        if kernel in (candidate.routed, old.grouped_matvec) and not re.search(
                r"arith\.(muli|shli)[^\n]*:\s*i64", ttir):
            raise ValueError("Check wide expert offsets")
        if constants.get("RELU2") and not re.search(r"arith.truncf [^\n]*bf16", ttir):
            raise ValueError("Missing BF16 cast")
        shifts = [int(n) for n in re.findall(r"row_shr:(\d+)", asm)]
        broadcasts = [int(n) for n in re.findall(r"row_bcast:(\d+)", asm)]
        if case.startswith("128-base") and (shifts[:4] != [8, 4, 2, 1] or broadcasts[:2] != [15, 31]):
            raise ValueError(f"Review 128-wide DPP hypothesis for {case}")
        code = text_section(blob)
        stats = {key: int(re.search(r"\." + key + r":\s+(\d+)", asm)[1])
                 for key in ("sgpr_count", "vgpr_count", "agpr_count", "sgpr_spill_count", "vgpr_spill_count",
                             "private_segment_fixed_size", "wavefront_size")}
        if stats["wavefront_size"] != 64:
            raise ValueError("Expected wave64")
        (output / (case + ".hsaco")).write_bytes(blob)
        (output / (case + ".amdgcn")).write_text(asm)
        records.append(dict(case=case, kernel=kernel.__name__, signature=signature, options=options,
                            constants=constants, bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest(),
                            text_bytes=len(code), text_sha256=hashlib.sha256(code).hexdigest(),
                            shared=obj.metadata.shared, shifts=shifts, broadcasts=broadcasts, **stats))
        print(case, stats["vgpr_count"], stats["vgpr_spill_count"], len(code), flush=True)

    for width, mid in ((128, 128), (8192, 4096)):
        for name, down, fused in (("up", False, False), ("relu2", False, True), ("down", True, False)):
            k, n = (mid, width) if down else (width, mid)
            emit(f"{width}-base-{name}", old.grouped_matvec, projection, K=k, N=n, ACTIVE=8,
                 ROW_GROUP=1, GROUP=32, FMT="mxfp4", BLOCK=256, SLOTTED=down, RELU2=fused)
            emit(f"{width}-routed-{name}", candidate.routed, projection, K=k, N=n, ROWS=8,
                 DOWN=down, RELU2=fused)
        for fused in (False, True):
            emit(f"{width}-shared-{'relu2' if fused else 'linear'}", candidate.shared,
                 [bf, bf, bf], WIDTH=width, TILE=128, RELU2=fused)
        emit(f"{width}-base-merge", old.ergo_merge, merge, WIDTH=width, TOP=8, EPS=1e-12)
        emit(f"{width}-ordered-merge", candidate.merge, merge, WIDTH=width, ORDERED=True)
        emit(f"{width}-rolled-merge", candidate.merge, merge, WIDTH=width, ORDERED=False)
    save(output / "manifest.json", dict(device_execution=False, measured_speedup=None,
         target="gfx90a", triton=triton.__version__, objects=records, compiler_sha256=sha(__file__),
         baseline_sha256=sha(old.__file__), candidate_sha256=sha(candidate.__file__)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    compile_all(cli.parse_args().output)
