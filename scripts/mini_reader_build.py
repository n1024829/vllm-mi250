"""Offline-only extraction of Mini's pre-migration reader and gfx90a code generation."""

import argparse
import ast
import hashlib
import json
import linecache
import re
import subprocess
from importlib.metadata import distributions

BASE = "9aefc3d0e7c9b8ec497bd8c2406138d0fb639452"
ARMS = {"control": None, "q8": 16, "kq16": 16, "kq32": 32}


def extract(name):
    path = "plugin/profiles/mini_parity/ops/attention.py"
    source = subprocess.check_output(["git", "show", f"{BASE}:{path}"]).decode()
    (node,) = [n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name]
    return "\n".join(source.splitlines()[node.decorator_list[0].lineno - 1 : node.end_lineno]) + "\n"


def reconstruct(source, arm, heads):
    """Apply the archived scripts/mini_reader.py::specialize edits to the target only."""
    size = ARMS[arm]
    strides = {}
    if size:
        strides = dict(
            stride_qt=3072,
            stride_qh=128,
            stride_bt=30720,
            stride_bh=1280,
            stride_kb=65536,
            stride_kp=256,
            stride_kh=8192,
            stride_ot=heads * 128,
            stride_oh=128,
        )
        for key in strides:
            source = source.replace(f"    {key},", f"    {key}: tl.constexpr,")
    if arm.startswith("kq"):
        for old, new in (
            ("rows // BLOCK_H", "rows % BLOCK_Q"),
            ("rows % BLOCK_H", "rows // BLOCK_Q"),
            ("tl.dot(q, tl.trans(k))", "tl.trans(tl.dot(k, tl.trans(q)))"),
        ):
            if old not in source:
                raise ValueError(old)
            source = source.replace(old, new)
    # The historical alternative PV path was guarded by BLOCK_Q == 16,
    # dead in both KQ arms. Preserve the original dot for all probes.
    return source.replace("def _rel_attention_kernel(", f"def _reader_{arm}("), strides


def check_codegen(row):
    """Require the measured instruction family and resource bounds for this pinned recipe."""
    arm = row["arm"]
    shape = "32x32x8" if arm in ("control", "kq32") else "16x16x16"
    count = {"control": 48, "q8": 48, "kq16": 32, "kq32": 24}[arm]
    if row["ops"] != [f"v_mfma_f32_{shape}bf16_1k"] or row["mfma"] != count:
        raise ValueError(f"Unexpected BF16 MFMA for {arm}")
    if row["lds"] != 16384 or row["wavefront_size"] != 64:
        raise ValueError(f"Unexpected LDS or wave size for {arm}")
    if row["vgpr_spill_count"] or row["private_segment_fixed_size"]:
        raise ValueError(f"VGPR spills or scratch in {arm}")
    if arm != "control" and row["sgpr_spill_count"]:
        raise ValueError(f"SGPR spills in {arm}")


def build(source, arm, heads, aligned):
    import triton
    import triton.language as tl
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    code, strides = reconstruct(source, arm, heads)
    name = f"_reader_{arm}"
    path = f"<{name}_{heads}>"
    linecache.cache[path] = (len(code), None, code.splitlines(True), path)
    ns = dict(triton=triton, tl=tl, __name__=name)
    exec(compile(code, path, "exec"), ns)
    fn = ns[name]
    const = dict(
        GROUP=3,
        D=128,
        PAGE=32,
        E_PAD=1280,
        WINDOW=-1,
        DRAFT=False,
        SPLIT=True,
        BLOCK_Q=16 if arm == "control" else 8,
        BLOCK_H=4,
        BLOCK_N=64,
        **strides,
    )
    types = ["*bf16"] * 4 + ["*fp32"] * 2 + ["*i32"] * 3 + ["fp32"] + ["i32"] * (16 - len(strides))
    sig = dict(zip((a for a in fn.arg_names if a not in const), types, strict=True))
    attrs = {
        (i,): [["tt.divisibility", 16]]
        for i, a in enumerate(fn.arg_names)
        if sig.get(a, "").startswith("*")
        or (aligned and a in sig and a.startswith("stride_") and a not in ("stride_lh", "stride_table"))
    }
    options = dict(num_warps=4, num_stages=1, enable_fp_fusion=True)
    if ARMS[arm]:
        options["matrix_instr_nonkdim"] = ARMS[arm]
    target = GPUTarget("hip", "gfx90a", 64)
    obj = triton.compile(
        ASTSource(fn, signature=sig, constexprs=const, attrs=attrs), target=target, options=options
    )
    asm, blob = obj.asm["amdgcn"], obj.asm["hsaco"]
    if (
        obj.metadata.target != target
        or "gfx90a" not in asm
        or blob[:6] != b"\x7fELF\x02\x01"
        or int.from_bytes(blob[16:18], "little") != 3
        or int.from_bytes(blob[18:20], "little") != 224
    ):
        raise ValueError("Wrong target")
    stats = {
        field: int(re.search(r"\." + field + r":\s+(\d+)", asm)[1])
        for field in (
            "vgpr_count",
            "sgpr_count",
            "vgpr_spill_count",
            "sgpr_spill_count",
            "private_segment_fixed_size",
            "group_segment_fixed_size",
            "wavefront_size",
        )
    }
    instructions = re.findall(r"\bv_mfma\w+", asm)
    return dict(
        arm=arm,
        heads=heads,
        aligned=aligned,
        **stats,
        mfma=len(instructions),
        ops=sorted(set(instructions)),
        compiler_ids=re.findall(r'!"((?:LLVM|Triton) version [^"]+)"', obj.asm["llir"]),
        lds=obj.metadata.shared,
        sha256=hashlib.sha256(blob).hexdigest(),
    )


def main():
    import triton

    if triton.__version__ != "3.9.0":
        raise ValueError("Expected Triton 3.9.0")
    print(
        json.dumps(
            dict(
                version=triton.__version__,
                distributions={
                    d.name: d.version for d in distributions() if "triton" in (d.name or "").lower()
                },
                target="hip:gfx90a:64",
                source=BASE,
                device=False,
            )
        )
    )
    source = extract("_rel_attention_kernel")
    for arm in ARMS:
        for heads in (24, 12) if ARMS[arm] else (24,):
            for aligned in (False, True):
                row = build(source, arm, heads, aligned)
                print(json.dumps(row), flush=True)
                check_codegen(row)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
