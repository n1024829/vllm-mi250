"""Only offline gfx90a compilation and CPU interpreter replay, no device access."""
import argparse
import ast
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton
import triton.language as tl

from cdna2.io import save, sha
from cdna2.models import checkpoint_check
from prefill_compile import inspect, kernels
from scripts.mini100_sites import PICK, prepare


def load(builds):
    ns = kernels(builds, "combined")
    source = (builds/"combined/site"/PICK).resolve()
    tree = ast.parse(source.read_bytes())
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef)
                 and f.name in ("_pick_tile", "_pick_finish")]
    exec(compile(tree, str(source), "exec"), ns)
    return ns


def compile_all(ns, dest):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    stats = {}
    def emit(label, fn, args, const, warps):
        signature = dict(zip((a for a in fn.arg_names if a not in const), args, strict=True))
        src = ASTSource(fn, signature=signature, constexprs=const,
                        attrs={(i,): [["tt.divisibility", 16]] for i in range(len(args))})
        obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64),
                             options=dict(num_warps=warps, num_stages=1, enable_fp_fusion=False))
        row = stats[label] = inspect(obj, dest/label)
        assert not any(row[k] for k in ("vgpr_spill_count", "sgpr_spill_count",
                                        "private_segment_fixed_size", "scratch"))
        print(label, row["vgpr_count"], row["sgpr_count"], row["shared"], flush=True)
    args = ["*fp16", "*u8", "*u8"] + ["*fp32"]*3 + ["*i32"]*3 + ["*bf16", "i32"]
    shape = dict(K=2304, N=2304, REPEAT=8, NV=True, BM=16, BN=32, BK=128, LOADER=2)
    emit("packed", ns["_packed_mm"], args, shape, 2)
    emit("activated", ns["_activated_w13"], ["*fp32"]*2+args, shape, 2)
    assert stats["activated"]["instructions"] == stats["packed"]["instructions"] != []
    for n in (200058, 201024):
        emit(f"tile{n}", ns["_pick_tile"], ["*bf16", "*i32"], dict(N=n, V=200058, B=1024), 4)
        emit(f"finish{n}", ns["_pick_finish"], ["*bf16", "*i32", "*i64"], dict(N=n, T=196, B=256), 1)
    return stats


def check_pick(ns, rng):
    from prefill_interpret import buf, bf, unpack
    total = 0
    for valid, n in ((1, 16), (1024, 1024), (1025, 1030), (200058, 201024), (200058, 200058)):
        t = triton.cdiv(valid, 1024)
        for rows in (1, 2, 3, 4):
            x = rng.standard_normal((rows, n), dtype=np.float32)
            x[:, valid:] = np.inf
            x[0, valid-1] = 50
            if rows > 1:
                x[1, :valid] = np.nan
            if rows > 2:
                x[2, min(17, valid-1)] = x[2, valid-1] = np.inf
            if rows > 3:
                x[3, :valid] = -np.inf
                x[3, 0] = np.nan
            words = bf(x)
            values = unpack(words[:, :valid])
            values[np.isnan(values)] = -np.inf
            expected = values.argmax(1)
            ids = np.full((rows, t), -1, np.int32)
            result = np.full(rows+1, -1, np.int64)
            ns["_pick_tile"][(t,rows)](buf(words, True), buf(ids), n, valid, 1024)
            assert ((ids >= 0) & (ids < valid)).all()
            ns["_pick_finish"][(rows,)](buf(words, True), buf(ids), buf(result), n, t,
                                         triton.next_power_of_2(t))
            np.testing.assert_array_equal(result[:-1], expected)
            assert result[-1] == -1
            total += rows
    return total


def replay(ns, checkpoint):
    import triton.runtime.interpreter as ti
    from prefill_interpret import aligned, buf, dot, reference, weights, cast, bf, unpack, quantize
    from fusion_reference import activate
    rng = np.random.default_rng(100)
    errors = checkpoint_check(checkpoint, hash_weights=True)
    if errors:
        raise ValueError(errors)
    words = 0
    with (patch.object(ti.InterpreterBuilder, "cast_impl", cast),
          patch.object(ti.InterpreterBuilder, "create_dot", dot),
          np.errstate(invalid="ignore", divide="ignore", over="ignore")):
        picks = check_pick(ns, rng)
        print("argmax rows", picks, flush=True)
        x = unpack(np.arange(65536, dtype=np.uint16))
        table = np.stack([(4*np.tanh(x/4)) * (1/(1+np.exp(-x))), 25*np.tanh(x*np.float32(1/25))])
        for tokens, column in ((8,0), (16,1120), (24,2272), (32,0)):
            ids = np.array([np.roll([0,2,7,17,63,91,126,127 if i%5 else 73], i%8)
                            for i in range(tokens)], np.int32)
            route = aligned(ids)
            bank = weights(checkpoint, True, "w13", column)
            gamma = rng.random(ids.shape, dtype=np.float32)
            gamma[0, :2] = [0, 1]
            bits, peaks = quantize(unpack(bf(rng.standard_normal((tokens,2304), dtype=np.float32))), True)
            act = bits.view(np.float16)
            pairs = reference(ids, act.astype(np.float32), peaks, bank, True, 8)
            expect = bf(activate(pairs, gamma))
            for fn, target, extra in (("_packed_mm", pairs, []), ("_activated_w13", expect, [gamma, table])):
                out = np.full((ids.size+1, target.shape[1]), 0x7fff, np.uint16)
                w, s, maxima, den = bank
                ns[fn][(len(route[1]),1)](*map(buf, [*extra, act, w, s, peaks, maxima, den, *route]),
                    buf(out, True), ids.size, K=2304, N=32, REPEAT=8, NV=True, BM=16, BN=32, BK=128, LOADER=2)
                np.testing.assert_array_equal(out[:-1], target)
                assert (out[-1] == 0x7fff).all()
            words += expect.size
            print("verified tokens", tokens, flush=True)
    return dict(activated_words=words, argmax_rows=picks)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("checkpoint", type=Path)
    args = cli.parse_args()
    if not __debug__ or triton.__version__ != "3.9.0":
        raise RuntimeError("Need assertions and offline Triton 3.9.0")
    sites = prepare(args.builds)
    ns = load(args.builds)
    args.out.mkdir(parents=True)
    data = replay(ns, args.checkpoint) if os.environ["TRITON_INTERPRET"] == "1" else compile_all(ns, args.out)
    save(args.out/"summary.json", dict(sites=sites, device_execution=False, results=data,
                                       compiler=triton.__version__, source=sha(Path(__file__))))
