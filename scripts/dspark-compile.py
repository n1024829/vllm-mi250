"""Fingerprint the local sources and compile Mini draft kernels offline. No device driver."""

import argparse
import ast
import hashlib
import os
import struct
from pathlib import Path

import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2.compat import check_release
from cdna2.io import save, sha
from cdna2.runtime import runtime, verified_site
from cdna2.stage import BACKEND, check_tree


def sources(tree, site, *, parity=False):
    check_release(tree)
    fingerprint = verified_site(site)
    amd = site / "cdna2_inkling"
    paths = [amd / "ops" / f"{module}.py" for module in ("dspark", "norm", "attention")]
    baseline = check_tree(BACKEND, "stock")
    if parity:
        # Only the named, locked target patch may differ in this diagnostic.
        candidate = check_tree(amd, "mini-parity")
        baseline["ops/attention.py"] = candidate["ops/attention.py"]
    for file in [*paths, amd / "dspark.py"]:
        if file.read_text(encoding="utf-8") != baseline[file.relative_to(amd).as_posix()]:
            raise ValueError(f"Staged source differs from vendored AMD input: {file}")
    paths.extend(
        tree / "vllm/v1" / p
        for p in (
            "worker/gpu/cp_utils.py",
            "worker/gpu/spec_decode/dflash/speculator.py",
            "attention/ops/triton_reshape_and_cache_flash.py",
        )
    )
    env = {"__name__": "dspark_offline", "tl": tl, "triton": triton, "tldevice": tldevice}
    for file in paths:
        module = ast.parse(file.read_text(encoding="utf-8"))
        module.body = [
            fn
            for fn in module.body
            if isinstance(fn, ast.FunctionDef)
            and any(ast.unparse(d).startswith("triton.jit") for d in fn.decorator_list)
        ]
        exec(compile(module, str(file.resolve()), "exec"), env)
    return env, dict(
        vllm=runtime()["vllm_commit"],
        site=fingerprint,
        triton=triton.__version__,
        files={str(p): sha(p) for p in paths},
    )


def executable_hash(blob):
    """Hash only ELF64 executable sections, independent of debug paths and line numbers."""
    if blob[:6] != b"\x7fELF\x02\x01":
        raise ValueError("Expected little-endian ELF64")
    table = struct.unpack_from("<Q", blob, 40)[0]
    size, count = struct.unpack_from("<HH", blob, 58)
    sections = []
    for i in range(count):
        _, kind, flags, _, start, n = struct.unpack_from("<IIQQQQ", blob, table + i * size)
        if kind == 1 and flags & 4 and n:
            if start + n > len(blob):
                raise ValueError("Truncated executable section")
            sections.append(hashlib.sha256(blob[start:start+n]).hexdigest())
    if not sections:
        raise ValueError("Missing executable program bits")
    return sections


def compile_all(env):
    results = []

    def emit(name, args, warps=4, stages=None, fusion=True, **constants):
        fn = env[name]
        names = fn.arg_names
        if name == "_split_combine_kernel" and "RAW" in names:
            constants["RAW"] = False
        dynamic = [key for key in names if key not in constants]
        if len(dynamic) != len(args) or not constants.keys() <= set(names):
            raise ValueError(f"Check signature {name}: {names}")
        sig = dict(zip(dynamic, args, strict=True))
        opts = dict(num_warps=warps, enable_fp_fusion=fusion)
        if stages is not None:
            opts["num_stages"] = stages
        src = ASTSource(fn=fn, signature=sig, constexprs=constants)
        obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=opts)
        blob = obj.asm["hsaco"]
        if not blob.startswith(b"\x7fELF") or "gfx90a" not in obj.asm["amdgcn"]:
            raise ValueError("Expected gfx90a ELF")
        results.append(
            dict(
                name=name,
                signature=sig,
                options=opts,
                constants=constants,
                bytes=len(blob),
                executable_sha256=executable_hash(blob),
                sha256=hashlib.sha256(blob).hexdigest(),
            )
        )
        print(name, constants, flush=True)

    bf, fp, i, j = "*bf16", "*fp32", "*i32", "*i64"
    emit(
        "_mix_rmsnorm_kernel",
        [bf] * 4,
        warps=8,
        ROW_STRIDE=9216,
        TAP_STRIDE=2304,
        HIDDEN_STRIDE=1,
        TAPS=4,
        HIDDEN=2304,
        EPS=1e-6,
        BLOCK=4096,
    )
    for norm in (False, True):
        emit(
            "_qk_norm_rope_kernel",
            [bf, bf, bf, fp, j, "i32", "i32"],
            NHQ=24 if norm else 0,
            D=128,
            EPS=1e-6 if norm else 0.0,
            NORM=norm,
        )
    emit("_silu_and_mul_kernel", [bf, bf, "i32"], N=9216, BLOCK=1024)
    emit("_markov_gate_kernel", [fp, bf, bf, bf], RANK=256)
    emit("_add_softcap_kernel", [bf, bf, bf, "i32", "i32", "fp32", "i32"], BLOCK=1024)
    for n, block in ((128, 128), (2304, 4096)):
        for dtype in [bf, fp] if n == 2304 else [bf]:
            emit(
                "_rms_norm_kernel", [dtype, bf, bf, "i32", "fp32"], warps=max(1, block // 512), N=n, BLOCK=block
            )
    for page in (16, 64):
        emit(
            "reshape_and_cache_kernel_flash",
            [bf] * 4 + [j, fp, fp] + ["i64"] * 7,
            warps=8,
            stages=4,
            num_heads=8,
            head_size=128,
            block_size=page,
            x=1,
            USE_HEAD_MAJOR_LAYOUT=False,
            INTERLEAVED_V_PACK_FACTOR=0,
            FP8_KV_CACHE=False,
            TILE_SIZE=1024,
        )
        for window in (-1, 1031):
            for split in (False, True):
                output = fp if split else bf
                emit(
                    "_rel_attention_kernel",
                    [bf] * 4 + [output, output, i, i, i, "fp32"] + ["i32"] * 16,
                    stages=1,
                    GROUP=3,
                    D=128,
                    PAGE=page,
                    E_PAD=128,
                    WINDOW=window,
                    DRAFT=True,
                    SPLIT=split,
                    BLOCK_Q=8,
                    BLOCK_H=4,
                    BLOCK_N=64,
                )
    for size in (4, 64):
        emit(
            "_split_combine_kernel",
            [fp, fp, bf, bf, bf, i] + ["i32"] * 6,
            warps=1,
            fusion=False,
            H=24,
            D=128,
            GATED=False,
            BLOCK_S=size,
        )
    emit(
        "_prepare_dflash_inputs_kernel",
        [i, j, "*i1", i, i, j, j, j, j, j, j, fp, j, j, i, i, i, i, i, i, fp, j, i] + ["i32"] * 11,
        SAMPLE_FROM_ANCHOR=False,
        PAD_SLOT_ID=-1,
        CP_SIZE=1,
        CP_INTERLEAVE=1,
        BLOCK_SIZE=128,
        NUM_PAD_PROGRAMS=32,
    )
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--site", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--parity", action="store_true", help="Require the locked Mini parity backend")
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a fresh output")
    env, report = sources(args.source, args.site, parity=args.parity)
    if os.environ.get("TRITON_INTERPRET") == "1":
        from dspark_interpret import interpret

        report.update(interpreter=interpret(env))
    else:
        report.update(kernels=compile_all(env), target="gfx90a")
    save(args.output, dict(report, device_execution=False))


if __name__ == "__main__":
    main()
