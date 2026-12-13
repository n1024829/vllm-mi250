"""Compile the exact staged kernels on a CPU with cached Triton 3.9.0."""
import argparse
import ast
import hashlib
from pathlib import Path
import re

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2.io import save, sha
from fusion_compile import text_section
from prefill_stage import verify


def kernels(builds, arm):
    if triton.__version__ != "3.9.0":
        raise ValueError("Require the pinned Triton compiler")
    ns = dict(__name__="offline_" + arm, triton=triton, tl=tl)
    for name in ("cdna2", "linear"):
        path = (builds / arm / "site/cdna2_inkling/ops" / (name + ".py")).resolve()
        tree = ast.parse(path.read_text(encoding="utf8"))
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and any(ast.unparse(d) == "triton.jit" for d in n.decorator_list)]
        exec(compile(tree, str(path), "exec"), ns)
    return ns


def counts(asm):
    return {key: len(re.findall(r"^\s*(?:" + pattern + r")\w*", asm, re.M)) for key, pattern in (
        ("loads", "(?:buffer|flat|global)_load"), ("conversions", "v_cvt|v_pk_cvt"),
        ("mfma", "v_mfma"), ("scratch", "scratch_"), ("wait", "s_waitcnt"))}


def inspect(obj, path):
    asm = obj.asm["amdgcn"]
    blob = obj.asm["hsaco"]
    if (obj.metadata.target != GPUTarget("hip", "gfx90a", 64) or "gfx90a" not in asm
            or blob[:6] != b"\x7fELF\x02\x01" or int.from_bytes(blob[18:20], "little") != 224):
        raise ValueError("Wrong offline target")
    for ext in ("amdgcn", "ttir", "ttgir", "llir", "hsaco"):
        raw = obj.asm[ext]
        path.with_suffix("." + ext).write_bytes(raw if isinstance(raw, bytes) else raw.encode())
    stats = counts(asm)
    for field in ("vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count",
                  "private_segment_fixed_size", "group_segment_fixed_size", "wavefront_size"):
        stats[field] = int(re.search(r"\." + field + r":\s+(\d+)", asm)[1])
    stats["text_sha256"] = hashlib.sha256(text_section(blob)).hexdigest()
    stats["shared"] = obj.metadata.shared
    stats["instructions"] = sorted(set(re.findall(r"\bv_mfma\w+", asm)))
    stats["loops"] = [counts(block) for block in re.split(r"^\.LBB\d+_\d+:", asm, flags=re.M)
                      if "v_mfma" in block]
    stats["dots"] = obj.asm["ttir"].count("tt.dot ")
    if stats["wavefront_size"] != 64 or "atomic_" in asm:
        raise ValueError("Unexpected code generation")
    return stats


def run(builds, dest):
    report = dict(sites=verify(builds), target="hip:gfx90a:64", device_execution=False,
                  compiler=triton.__version__, kernels={})
    dest.mkdir(parents=True)
    ns = {arm: kernels(builds, arm) for arm in report["sites"]}
    fp, bf, i = "*fp32", "*bf16", "*i32"

    def emit(label, arm, name, args, constants, warps, aligned=False, **extra):
        fn = ns[arm][name]
        sig = dict(zip((a for a in fn.arg_names if a not in constants), args, strict=True))
        opts = dict(num_warps=warps, num_stages=1, enable_fp_fusion=False, **extra)
        attrs = {(idx,): [["tt.divisibility", 16]] for idx, a in enumerate(fn.arg_names)
                 if sig.get(a, "").startswith("*") or (a in ("R", "M", "MN") and aligned)}
        src = ASTSource(fn, signature=sig, constexprs=constants, attrs=attrs)
        obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=opts)
        stats = inspect(obj, dest / label)
        print(label, stats["vgpr_count"], stats["sgpr_count"], stats["shared"], stats["scratch"],
              stats["instructions"], stats["loops"], flush=True)
        report["kernels"][label] = dict(arm=arm, name=name, options=opts, constants=constants,
                                        signature=sig, aligned=aligned, stats=stats,
                                        hsaco=sha(dest / (label + ".hsaco")))
        save(dest / "summary.json", report)
        return stats

    for blocks in (248, 375, 376):
        emit("plan" + str(blocks), "pair", "_pair_plan", [i, i, i], dict(Blocks=blocks), 4)
    for nv in (True, False):
        for repeat, k in ((8, 2304), (1, 1152)):
            shape = ("nv" if nv else "mx") + ("13" if repeat == 8 else "2")
            sig = ["*fp16" if nv else bf, "*u8", "*u8", fp, fp, fp, i, i, i, bf, "i32"]
            const = dict(K=k, N=2304, REPEAT=repeat, NV=nv, BM=16, BN=32, BK=128 if nv else 64, LOADER=2)
            for aligned in (True, False):
                key = shape + ("even" if aligned else "odd")
                base = emit(key, "control", "_grouped_mm", sig, const, 2, aligned)
                pair = emit(key + "pair", "pair", "_paired_mm", [i] + sig, const, 2, aligned)
                if not base["instructions"] or base["instructions"] != pair["instructions"]:
                    raise ValueError("MFMA change")
            for arm in ns:
                d = emit(shape + "decode" + arm, arm, "_grouped_mm", sig, const, 2, waves_per_eu=3)
                if arm == "control":
                    original = d
                elif d["text_sha256"] != original["text_sha256"]:
                    raise ValueError("Decode executable changed")
    for n, k in ((8600, 2304), (6552, 2304), (2304, 3072)):
        for split in (True, False):
            emit(f"linear{n}split{int(split)}", "control", "_k_group_kernel",
                 [bf, bf, fp if split else bf, "i32"],
                 dict(N=n, K=k, BM=32, BN=64, SPLIT=split), 4, True)
    emit("sum", "control", "_k_group_sum_kernel", [fp, bf, "i32"], dict(GROUPS=3, BLOCK=1024), 4, True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    run(args.builds, args.dest)
