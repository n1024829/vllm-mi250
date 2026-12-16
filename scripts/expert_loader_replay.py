"""Replay Mini's grouped weight reads on verified Small and Ergo rows, CPU only."""
import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import numpy as np
import triton
import triton.language as tl

from cdna2 import sample_checks
from cdna2.backend import stock_sources
from cdna2.io import digest, read, save
from cdna2.models import DATA, ROOT, model_shape
from cdna2.packed import Projection
from cdna2.reference import decode
from cdna2.stage import adapt_packed, projection_spec, tune_mini_experts
from fusion_reference import bf


# Last revision with both additional MXFP8 sample sets. Read JSON only.
ARCHIVE = "199135cf577166273a6747b266b4e15479299521"
OPS = "ops/cdna2.py"


def samples(directory, historical):
    def verified(cap):
        models = sample_checks.models()
        rows = list(sample_checks.prefixes(directory, cap, include_data=True))
        for row in rows:
            shape = model_shape(models[row["model"]])
            down = row["tensor"].endswith(("w2_weight", "down_proj"))
            assert shape["topk"] == 8 and row["expert"] == 0
            assert row["columns"] == (shape["intermediate"] if down else shape["hidden"])
            up = shape["intermediate"] * (1 if shape["shared_intermediate"] else 2)
            row.update(n=shape["hidden"] if down else up, repeat=1 if down else shape["topk"],
                       experts=shape["experts"])
        return rows

    if not historical:
        return verified(2290984)
    # Keep the old data and the active model registry separate. Apply the
    # current manifest, row, support tensor and fingerprint checks to both.
    with tempfile.TemporaryDirectory() as temp:
        for name in ("models.lock.json", "headers.lock.json", "probes.lock.json"):
            data = subprocess.check_output(["git", "cat-file", "blob", f"{ARCHIVE}:cdna2/data/{name}"], cwd=ROOT)
            (Path(temp) / name).write_bytes(data)
        models = {m["id"]: m for m in read(Path(temp) / "models.lock.json")["models"]}
        with patch.object(sample_checks, "DATA", Path(temp)), patch.object(sample_checks, "models", lambda: models):
            return verified(4240848)


def sources():
    spec = projection_spec("lut-32x128+lut-32x64")
    mini = adapt_packed(tune_mini_experts(stock_sources()[OPS]), spec, 3)
    if digest(mini) != read(DATA / "backend.lock.json")["measured"][OPS]:
        raise ValueError("Grouped loader differs from the measured Mini source")

    # Component experiment only. In the MX path, keep the 32-wide E8M0
    # scaling and BF16 dot operand, swapping only the value decoder and
    # packed stride. Both scalar and LUT branches come from the same source.
    start = mini.index("                pair = tl.join(raw & 15, raw >> 4)")
    end = mini.index("                scale = _e4m3(s)", start)
    mx = mini.index("                if LOADER == 2:", end)
    store = mini.index("                w = tl.reshape(tl.reshape(q, (BN, BK // 32", mx)
    fp4 = mini[:mx] + mini[start:end] + mini[store:]
    pack = "pack: tl.constexpr = 2 if NV else 1"
    if fp4.count(pack) != 1:
        raise ValueError("Review MXFP4 packing")
    guarded = "tl.static_assert(not NV and (LOADER == 1 or LOADER == 2))\n    pack: tl.constexpr = 2"
    return {"mini": mini, "mxfp4": fp4.replace(pack, guarded)}


def kernel(source, path, name="_grouped_mm"):
    path.write_text(source, encoding="utf8")
    tree = ast.parse(source)
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef)
                 and any(ast.unparse(d) == "triton.jit" for d in f.decorator_list)]
    env = dict(__name__=path.stem, triton=triton, tl=tl)
    exec(compile(tree, str(path), "exec"), env)
    return env[name]


def constants(row, loader):
    fmt, k, count = row["format"], row["columns"], row["rows"]
    if isinstance(loader, str):
        return Projection(fmt, row["experts"], row["n"], k, row["repeat"]).schedule(loader)
    bk = 128 if fmt == "nvfp4" and loader == 2 else 64
    assert k % bk == 0 and 0 < count <= row["n"] and row["n"] % 32 == 0
    assert fmt in ("nvfp4", "mxfp8", "mxfp4") and (fmt != "mxfp4" or loader in (1, 2))
    return dict(K=k, N=row["n"], REPEAT=row["repeat"], NV=fmt == "nvfp4", BM=16, BN=32, BK=bk, LOADER=loader)


def compile_case(fn, row, loader):
    """Compile matched two-warp cases with 16-byte pointer alignment."""
    return compile_projection(fn, constants(row, loader), aligned=True)


def compile_projection(fn, params, *, aligned):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from fusion_compile import inspect

    nv = params.get("NV", params.get("FMT") == "nvfp4")
    types = ["*fp16" if nv else "*bf16", "*u8", "*u8", "*fp32", "*fp32", "*fp32",
             "*i32", "*i32", "*i32", "*bf16", "i32"]
    if "FMT" in params and not nv:
        params = dict(params, RowMax=None, WeightMax=None, Den=None)
        del types[3:6]
    signature = dict(zip((a for a in fn.arg_names if a not in params), types, strict=True))
    attrs = {(idx,): [["tt.divisibility", 16]] for idx, arg in enumerate(fn.arg_names)
             if aligned and signature.get(arg, "").startswith("*")}
    source = ASTSource(fn, signature=signature, constexprs=params, attrs=attrs)
    options = dict(num_warps=2, num_stages=1, enable_fp_fusion=False)
    obj = triton.compile(source, target=GPUTarget("hip", "gfx90a", 64), options=options)
    with tempfile.TemporaryDirectory() as temp:
        stats = inspect(obj, Path(temp) / "grouped", fn.fn.__name__)
    if "v_mfma_" not in obj.asm["amdgcn"]:
        raise ValueError("Expected gfx90a matrix instructions")
    return dict(params=params, options=options, alignment=16 if aligned else None, stats=stats)


def replay(fn, row, loader):
    """Capture every weight operand before the dot, including signed zeros."""
    from fusion_interpret import buf, cast, dot, ti

    params = constants(row, loader)
    k, n, repeat, bk = params["K"], params["N"], params["REPEAT"], params["BK"]
    fmt, count, nv = row["format"], row["rows"], row["format"] == "nvfp4"
    tiles = (count + 31) // 32

    def padded(data):
        raw = np.frombuffer(data, np.uint8).reshape(count, -1)
        return buf(np.pad(raw, ((0, tiles * 32 - count), (0, 0))))

    # NVFP4's row/weight outer factors follow the dot. Make their product
    # one here and use the scalar decoder with the same neutral outer.
    ref = decode(row["packed"], row["scales"], n=count, k=k, fmt=fmt)
    expected = np.asarray(ref, np.float16).view(np.uint16) if nv else bf(ref)
    slots = np.arange(8, dtype=np.int32) * 9
    cols = [0, 1, 15, 16, 31, 32, k - 2, k - 1]
    x = np.zeros((64 // repeat, k), np.float16 if nv else np.uint16)
    x[slots // repeat, cols] = 1 if nv else 0x3f80
    out = buf(np.full((64, n), 0x7fc0, np.uint16), True)
    rows = np.full(16, 64, np.int32)
    rows[:8] = slots
    blocks = []

    def capture(builder, a, b, d, precision, imprecise):
        assert b.dtype.scalar == (tl.float16 if nv else tl.bfloat16)
        blocks.append(b.data.T.copy().view(np.uint16))
        return dot(builder, a, b, d, precision, imprecise)

    with patch.object(ti.InterpreterBuilder, "cast_impl", cast), patch.object(
            ti.InterpreterBuilder, "create_dot", capture):
        factors = (buf(np.full(len(x), 1536., np.float32)), buf(np.ones(1, np.float32)),
                   buf(np.ones(1, np.float32))) if nv or "NV" in params else (None, None, None)
        fn[(1, tiles)](
            buf(x, not nv), padded(row["packed"]), padded(row["scales"]),
            *factors, buf(rows), buf(np.zeros(1, np.int32)),
            buf(np.array([16], np.int32)), out, 64, **params)
    weights = np.stack(blocks).reshape(tiles, k // bk, 32, bk).transpose(0, 2, 1, 3).reshape(-1, k)
    np.testing.assert_array_equal(weights[:count], expected)
    target = bf(np.asarray(ref)[:, cols].T)
    target[(target & 0x7fff) == 0] = 0  # dot accumulates from positive zero
    np.testing.assert_array_equal(out.a[slots, :count], target)
    assert (out.a[np.setdiff1d(np.arange(64), slots)] == 0x7fc0).all()
    assert (out.a[:, tiles * 32:] == 0x7fc0).all()
    return dict(loader=loader, bk=bk, operand_words=expected.size, output_words=target.size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--historical", action="store_true", help="Use the five-source December archive")
    parser.add_argument("--compile", action="store_true", help="Cross-compile for gfx90a instead of replaying")
    parser.add_argument("--verifier", action="store_true", help="Also test Mini's experimental packed NVFP4 kernel")
    parser.add_argument("--shared", action="store_true", help="Check the standalone grouped backend too")
    args = parser.parse_args()
    if not __debug__ or triton.__version__ != "3.9.0" or args.output.exists():
        parser.error("Use Triton 3.9.0 and a fresh output path")
    if os.environ.get("TRITON_INTERPRET") != ("0" if args.compile else "1"):
        parser.error("Set TRITON_INTERPRET=0 for --compile or 1 for CPU replay")
    check = compile_case if args.compile else replay
    src = sources()
    if args.shared:
        from cdna2 import packed_ops
        src["shared"] = Path(packed_ops.__file__).read_text(encoding="utf8")
    cases = []
    with tempfile.TemporaryDirectory() as temp:
        kernels = {key: kernel(s, Path(temp) / (key + ".py")) for key, s in src.items() if key != "shared"}
        if args.verifier:
            from cdna2.verifier import projection_sources
            src["verifier"] = projection_sources(src["mini"])
            kernels["verifier"] = kernel(src["verifier"], Path(temp) / "verifier.py", "_packed_mm")
        for row in samples(args.samples, args.historical):
            key = "mxfp4" if row["format"] == "mxfp4" else "mini"
            result = {field: row[field] for field in ("model", "revision", "tensor", "format", "rows", "columns")}
            result["control"] = check(kernels[key], row, 1 if key == "mxfp4" else 0)
            result["candidate"] = check(kernels[key], row, 2)
            if args.verifier and row["format"] == "nvfp4":
                result["packed"] = check(kernels["verifier"], row, 2)
            if args.shared:
                variants = ["direct", "lookup"] + (["packed"] if row["format"] == "nvfp4" else [])
                result["shared"] = {v: check(packed_ops.grouped_mm, row, v) for v in variants}
            cases.append(result)
            print(json.dumps(result), flush=True)
    save(args.output, dict(cases=cases, triton=triton.__version__, device_execution=False, mode=check.__name__,
                           archive=ARCHIVE if args.historical else None,
                           source_digests={k: digest(v) for k, v in src.items()}))


if __name__ == "__main__":
    main()
