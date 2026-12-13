"""Offline staged Mini kernel loading and gfx90a resource audit (Triton 3.9)."""
import argparse
import hashlib
import struct
import ast
from pathlib import Path
import platform
import re

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2.fusion import verify
from cdna2.io import save, sha


def load(builds, variant, compact=False):
    if triton.__version__ != "3.9.0":
        raise RuntimeError("Expected cached Triton 3.9.0")
    site = builds / variant / "site"
    identity = verify(site, variant, builds / "control/site")
    ns = dict(__name__="offline_" + variant, triton=triton, tl=tl)
    hashes = {}
    files = {name: site / name for name in ("cdna2/fusion_ops.py", "cdna2_inkling/ops/cdna2.py")}
    if compact:
        if variant not in ("A", "activation"):
            raise ValueError("Compact table screen needs activation")
        files["scripts/fusion_compact.py"] = Path(__file__).with_name("fusion_compact.py")
    for name, source in files.items():
        path = source.resolve()
        hashes[name] = sha(path)
        tree = ast.parse(path.read_text(encoding="utf8"))
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and any(ast.unparse(d) == "triton.jit" for d in n.decorator_list)]
        exec(compile(tree, str(path), "exec"), ns)
    return ns, dict(site=identity, sources=hashes)


def text_section(blob):
    """Read ELF64 .text directly, independent of debug paths and build IDs."""
    offset, = struct.unpack_from("<Q", blob, 40)
    stride, count, strings = struct.unpack_from("<HHH", blob, 58)
    def section(i):
        return struct.unpack_from("<I20xQQ", blob, offset + stride*i)
    _, names, _ = section(strings)
    for i in range(count):
        key, start, size = section(i)
        if blob[names+key:names+key+6] == b".text\0" and 0 < size <= len(blob)-start:
            return blob[start:start+size]
    raise ValueError("Missing executable code")


def inspect(obj, dest, name):
    for ext in ("ttir", "ttgir", "llir", "amdgcn", "hsaco"):
        raw = obj.asm[ext]
        dest.with_suffix("." + ext).write_bytes(raw if isinstance(raw, bytes) else raw.encode())
    asm, ir, blob = (obj.asm[x] for x in ("amdgcn", "ttir", "hsaco"))
    if (blob[:6] != b"\x7fELF\x02\x01" or int.from_bytes(blob[18:20], "little") != 224
            or "gfx90a" not in asm or obj.metadata.target != GPUTarget("hip", "gfx90a", 64)):
        raise ValueError("Expected AMDGPU ELF for gfx90a wave64")

    def field(label):
        m = re.search(r"\." + label + r":\s+(\d+)", asm)
        return int(m[1]) if m else None

    stats = {k: field(k) for k in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count",
                                    "private_segment_fixed_size", "group_segment_fixed_size", "wavefront_size")}
    code = text_section(blob)
    stats.update(text_sha256=hashlib.sha256(code).hexdigest(), text_bytes=len(code),
                 vector_ops=len(re.findall(r"^\s*v_\w+", asm, re.M)),
                 waits=len(re.findall(r"^\s*s_waitcnt\b", asm, re.M)),
                 loads=len(re.findall(r"^\s*(?:buffer|flat|global)_load_\w+", asm, re.M)),
                 shared=obj.metadata.shared, scratch_ops=len(re.findall(r"\bscratch_\w+", asm)),
                 f64_div=asm.count("v_div_scale_f64"), fp32_add=asm.count("v_add_f32"),
                 packed_fp32_add=asm.count("v_pk_add_f32"),
                 bf16_ir=len(re.findall(r"arith.truncf[^\n]*bf16", ir)),
                 mul64=len(re.findall(r"arith.muli[^\n]*:\s*i64", ir)),
                 atomics=asm.count("atomic_"), fma_ir=ir.count("math.fma"))
    if (not stats["mul64"] or stats["atomics"] or stats["wavefront_size"] != 64
            or (name.startswith("_mini") and (not stats["bf16_ir"] or stats["fma_ir"]))):
        raise ValueError(f"Review arithmetic/offsets for {dest}: {stats}")
    if name == "_mini_prepare":
        rounded = re.search(r"(%\w+) = arith.truncf [^\n]*to tensor<2048xbf16>", ir)
        if not rounded or f"arith.extf {rounded[1]} " not in ir:
            raise ValueError("Missing BF16 boundary before quantization")
    if name == "_mini_sum8" and not (stats["fp32_add"] or stats["packed_fp32_add"]):
        raise ValueError("Missing FP32 sum")
    return stats


def compile_all(builds, out):
    out.mkdir(parents=True)
    records = []
    report = dict(triton=triton.__version__, python=platform.python_version(), target="hip:gfx90a:64",
                  device_execution=False, measured_occupancy=None, kernels=records, builds={})
    bf, fp, i = "*bf16", "*fp32", "*i32"
    for variant in ("A", "activation", "B", "control", "A-compact", "activation-compact"):
        compact = variant.endswith("-compact")
        arm = variant.removesuffix("-compact")
        ns, report["builds"][variant] = load(builds, arm, compact=compact)

        def emit(name, args, constants, warps, selected=True, aligned_rows=False, **extra):
            fn = ns[name]
            signature = dict(zip((a for a in fn.arg_names if a not in constants), args, strict=True))
            options = dict(num_warps=warps, enable_fp_fusion=False, **extra)
            attrs = {(idx,): [["tt.divisibility", 16]] for idx, a in enumerate(fn.arg_names)
                     if signature.get(a, "").startswith("*") or (a == "R" and aligned_rows)}
            src = ASTSource(fn, signature=signature, constexprs=constants, attrs=attrs)
            obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=options)
            dest = out / f"{len(records):02}{name}"
            stats = inspect(obj, dest, name)
            if name == "_mini_prepare" and constants["NV"] and not stats["f64_div"]:
                raise ValueError("Lost NVFP4 FP64 reciprocal chain")
            records.append(dict(variant=variant, name=name, selected=selected and not compact, options=options,
                                constants=constants, signature=signature, aligned_rows=aligned_rows,
                                stats=stats, stages=obj.metadata.num_stages, prefix=dest.name,
                                hashes={p.suffix[1:]: sha(p) for p in sorted(out.glob(dest.name + ".*"))}))
            print(dest.name, constants, warps, stats, flush=True)
            save(out / "summary.json", report)

        if arm == "A":
            for nv in (True, False):
                for warps in ((2, 4, 8) if compact else (1, 2, 4, 8)):
                    emit("_mini_prepare", [i, fp, fp, "*fp16" if nv else bf, fp],
                         dict(K=1152, B=2048, NV=nv), warps, warps == 4, num_stages=1)
        elif arm == "activation":
            for warps in (1, 2, 4, 8):
                emit("_mini_activate", [i, fp, fp, bf], dict(K=1152, B=2048), warps, warps == 4, num_stages=1)
        elif variant == "B":
            for block, warps in ((64, 1), (128, 1), (128, 2), (256, 1), (256, 2), (256, 4)):
                emit("_mini_sum8", [bf, bf], dict(H=2304, BLOCK=block), warps, (block, warps) == (256, 1),
                     num_stages=1)
        else:
            for nv in (True, False):
                x = "*fp16" if nv else bf
                for repeat, k in ((8, 2304), (1, 1152)):
                    emit("_quantize_rows", [bf, x, fp], dict(K=k, B=triton.next_power_of_2(k), NV=nv), 4)
                    # Decode R=8, odd prefill R%16=8 and aligned prefill.
                    for decode, aligned in ((True, False), (False, False), (False, True)):
                        emit("_grouped_mm", [x, "*u8", "*u8", fp, fp, fp, i, i, i, bf, "i32"],
                             dict(K=k, N=2304, REPEAT=repeat, NV=nv, BM=16, BN=32,
                                  BK=128 if nv else 64, LOADER=2),
                             2, aligned_rows=aligned, num_stages=1, **({"waves_per_eu": 3} if decode else {}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    compile_all(args.builds, args.output)
