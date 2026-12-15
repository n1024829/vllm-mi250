"""Compile Tiny Ergo CPU-order kernels for gfx90a and check the FP32 roundings."""
import argparse
import hashlib
from pathlib import Path
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2 import ergo_exact_ops as candidate, ergo_fusion as old
from cdna2.io import save, sha
from fusion_compile import text_section


def compile_all(output):
    if triton.__version__ != "3.9.0":
        raise ValueError("Recheck compiler arithmetic")
    output.mkdir(parents=True)
    target = GPUTarget("hip", "gfx90a", 64)
    bf, fp, u8, ids = "*bf16", "*fp32", "*u8", "*i32"
    records = []

    def emit(name, kernel, types, **constants):
        signature = dict(zip((k for k in kernel.arg_names if k not in constants), types, strict=True))
        options = dict(num_warps=4, enable_fp_fusion=False, num_stages=1)
        obj = triton.compile(ASTSource(kernel, signature=signature, constexprs=constants),
                             target=target, options=options)
        asm, ttir, blob = (obj.asm[k] for k in ("amdgcn", "ttir", "hsaco"))
        if (not blob.startswith(b"\x7fELF") or obj.metadata.target != target or "gfx90a" not in asm
                or int.from_bytes(blob[18:20], "little") != 224):
            raise ValueError("Unexpected target")
        for suffix, value in (("hsaco", blob), ("ttir", ttir.encode()), ("amdgcn", asm.encode())):
            (output / f"{name}.{suffix}").write_bytes(value)
        if "math.fma" in ttir or re.search(r"\bv_(?:fma|mac)_f32\b", asm):
            raise ValueError(f"Unexpected fused FP32 arithmetic in {name}")
        if kernel in (candidate.merge, candidate.root_probe):
            if not (re.search(r"math\.sqrt [^\n]*f64", ttir)
                    and re.search(r"arith\.divf [^\n]*f64", ttir)
                    and re.search(r"arith\.truncf [^\n]*f64[^\n]*f32", ttir)
                    and re.search(r"v_rsq_f64.*?v_fma_f64.*?v_cvt_f32_f64.*?v_cvt_f64_f32"
                                  r".*?v_div_scale_f64.*?v_div_fixup_f64.*?v_cvt_f32_f64", asm, re.S)):
                raise ValueError(f"Check split root and reciprocal for {name}")
        if constants.get("RELU2") and not re.search(r"arith.truncf [^\n]*bf16", ttir):
            raise ValueError("Review BF16 boundary")
        code = text_section(blob)
        stats = {key: int(re.search(r"\." + key + r":\s+(\d+)", asm)[1])
                 for key in ("sgpr_count", "vgpr_count", "sgpr_spill_count", "vgpr_spill_count",
                             "private_segment_fixed_size", "wavefront_size")}
        if stats["wavefront_size"] != 64:
            raise ValueError("Expected wave64")
        records.append(dict(name=name, signature=signature, options=options, constants=constants,
                            sha256=hashlib.sha256(blob).hexdigest(), shared=obj.metadata.shared,
                            text_bytes=len(code), text_sha256=hashlib.sha256(code).hexdigest(), **stats))
        print(name, stats["vgpr_count"], stats["vgpr_spill_count"], stats["sgpr_spill_count"], len(code),
              flush=True)

    emit("root", candidate.root_probe, [fp, fp], BLOCK=128)
    emit("merge", candidate.merge, [bf, bf, fp, fp, ids, fp, bf, bf, bf, bf])
    for rows in (16, 32, 64, 128):
        for name, down, fused in (("up", False, False), ("relu2", False, True), ("down", True, False)):
            emit(f"routed-{name}-{rows}", candidate.routed, [bf, u8, u8, ids, bf], ROWS=rows, DOWN=down, RELU2=fused)
    for fused in (False, True):
        emit("shared-relu2" if fused else "shared-linear", candidate.shared, [bf, bf, bf],
             ROWS=32, RELU2=fused)
    save(output / "manifest.json", dict(device_execution=False, measured_speedup=None,
         target="gfx90a", triton=triton.__version__, objects=records, compiler_sha256=sha(__file__),
         dependency_sha256=sha(old.__file__), candidate_sha256=sha(candidate.__file__)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    compile_all(cli.parse_args().output)
