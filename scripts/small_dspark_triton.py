"""Offline gfx90a compilation and CPU interpretation for Small DSpark TP8."""
import argparse
from importlib import import_module
import os
from pathlib import Path
import re

import numpy as np
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2 import small_dspark_ops as pair
from cdna2.io import save, sha
from dspark_interpret import Buffer


def compile_all(ns, directory):
    records = []

    def emit(fn, args, warps=4, fusion=True, **constants):
        sig = dict(zip([k for k in fn.arg_names if k not in constants], args, strict=True))
        opts = dict(num_warps=warps, num_stages=1, enable_fp_fusion=fusion)
        target = GPUTarget("hip", "gfx90a", 64)
        obj = triton.compile(ASTSource(fn, signature=sig, constexprs=constants),
                             target=target, options=opts)
        asm = obj.asm["amdgcn"]
        blob = obj.asm["hsaco"]
        if obj.metadata.target != target or "gfx90a" not in asm or blob[:4] != b"\x7fELF":
            raise ValueError("Invalid AMD code object")
        path = directory / f"{len(records):02d}-{fn.__name__}.hsaco"
        path.write_bytes(blob)
        stats = {k: int(re.search(r"\."+k+r":\s+(\d+)", asm)[1])
                 for k in ["vgpr_count", "sgpr_count", "vgpr_spill_count", "sgpr_spill_count"]}
        records.append(dict(kernel=fn.__name__, options=opts, constants=constants, signature=sig,
                            file=path.name, sha256=sha(path), stats=stats))
        print(path.name, stats, flush=True)

    bf, fp, i, j = "*bf16", "*fp32", "*i32", "*i64"
    emit(pair._winner_tiles, [bf, i, "i32", "i32"], WIDTH=25128, BLOCK=1024)
    emit(pair._winner_pairs, [i, i], 1, N=25, BLOCK=32, FINAL=False)
    emit(pair._winner_pairs, [i, j], 1, N=8, BLOCK=8, FINAL=True)
    emit(ns["_mix_rmsnorm_kernel"], [bf]*4, 8, ROW_STRIDE=36864, TAP_STRIDE=4608,
         HIDDEN_STRIDE=1, TAPS=8, HIDDEN=4608, EPS=1e-6, BLOCK=8192)
    emit(ns["_markov_gate_kernel"], [fp, bf, bf, bf], RANK=256)
    emit(ns["_add_softcap_kernel"], [bf, bf, bf, "i32", "i32", "fp32", "i32"], BLOCK=1024)
    emit(ns["_silu_and_mul_kernel"], [bf, bf, "i32"], N=2304, BLOCK=1024)
    for norm in (False, True):
        emit(ns["_qk_norm_rope_kernel"], [bf, bf, bf, fp, j, "i32", "i32"],
             NHQ=6 if norm else 0, D=128, EPS=1e-6 if norm else 0., NORM=norm)
    for window in (-1, 1031):
        for split in (False, True):
            output = fp if split else bf
            for warps, tile in ((4, 64), (8, 64), (4, 32), (8, 32)):
                emit(ns["_rel_attention_kernel"], [bf]*4 + [output, output, i, i, i, "fp32"] + ["i32"]*16,
                     warps, GROUP=6, D=128, PAGE=256, E_PAD=128, WINDOW=window, DRAFT=True,
                     SPLIT=split, BLOCK_Q=8, BLOCK_H=8, BLOCK_N=tile)
    for size, warps in ((4, 1), (64, 1), (64, 2), (64, 4), (16, 1), (16, 2)):
        emit(ns["_split_combine_kernel"], [fp, fp, bf, bf, bf, i]+["i32"]*6, warps, False,
             H=6, D=128, GATED=False, BLOCK_S=size)
    return records


def winners():
    rows, width, valid = 16, 25128, 200058
    x = np.random.default_rng(82).normal(size=(rows, width*8)).astype(np.float32)
    x[:, valid:] = 1.e8
    for i in range(1, 8):
        x[i-1, i*width-1:i*width+1] = 100
    x[7, valid-1] = 101
    x[8] = np.nan
    x[9, :valid] = -np.inf
    x[10, 12] = np.inf
    x[11, 7] = np.nan
    # Feed exactly representable BF16 values in FP32 interpreter buffers.
    x.view(np.uint32)[:] &= np.uint32(0xffff0000)
    expected = np.where(np.isnan(x[:, :valid]), -np.inf, x[:, :valid]).argmax(1)
    local = []
    for rank in range(8):
        scratch = np.empty((rows, 25, 2), np.int32)
        out = np.empty((rows, 2), np.int32)
        shard = x[:, rank*width:(rank+1)*width].copy()
        pair._winner_tiles[(25, rows)](Buffer(shard), Buffer(scratch), min(valid-rank*width, width),
                                      rank*width, width, 1024)
        pair._winner_pairs[(rows,)](Buffer(scratch), Buffer(out), 25, 32, False)
        local.append(out)
    for order in (local, local[::-1]):
        gathered = np.concatenate(order, axis=1)
        result = np.empty(rows, np.int64)
        pair._winner_pairs[(rows,)](Buffer(gathered), Buffer(result), 8, 8, True)
        np.testing.assert_array_equal(expected, result)
    return dict(rows=rows, orders=2, ids=expected.tolist())


def attention(ns, window, splits, tile, combine):
    # Context length 1,025. A large first value discriminates global from local.
    length, rows, heads, d, page = 1033, 8, 6, 128, 256
    table = np.array([3, 1, 5, 4, 2], np.int32)
    t = np.arange(length)
    q = np.zeros((rows, heads, d), np.float32)
    q[:, :, 0] = np.arange(1, rows+1)[:, None]
    k = np.zeros((6, page, d), np.float32)
    v = np.zeros_like(k)
    key = np.sin(t).astype(np.float32)
    val = np.where(t == 0, 1024, (t % 7)-3).astype(np.float32)
    k[table[t//page], t % page, 0] = key
    v[table[t//page], t % page, 0] = val
    v[0] = 1.e6
    seq, offsets = np.array([length], np.int32), np.array([0, rows], np.int32)
    out = np.full_like(q, np.nan)
    partials = np.full((splits, rows, heads, d), np.nan, np.float32) if splits > 1 else out
    lse = np.full((heads, splits*rows), np.nan, np.float32)
    ns["_rel_attention_kernel"][(splits, 1, 1)](
        *map(Buffer, (q, k, v, q, partials, lse, table, seq, offsets)),
        np.log2(np.e).item()/d**.5, splits, rows, heads*d, d, page*d, d, d, page*d, d, d,
        heads*d, d, heads*d, d, splits*rows, 5, GROUP=heads, D=d, PAGE=page, E_PAD=128,
        WINDOW=window, DRAFT=True, SPLIT=splits>1, BLOCK_Q=8, BLOCK_H=8, BLOCK_N=tile)
    if splits > 1:
        ns["_split_combine_kernel"][(rows, heads)](
            *map(Buffer, (partials, lse, out, out, out, offsets)), 1, splits, rows, splits*rows,
            heads*d, heads, H=heads, D=d, GATED=False, BLOCK_S=combine)
    start = 0 if window < 0 else length-1-window
    weights = np.exp(q[..., :1].astype(np.float64) * key[start:]/d**.5)
    ref = np.zeros_like(q)
    ref[:, :, 0] = (weights @ val[start:]) / weights.sum(-1)
    np.testing.assert_allclose(out, ref, atol=2.e-5, rtol=2.e-5, equal_nan=False)
    return dict(window=window, splits=splits, tile=tile, combine=combine if splits>1 else None,
                max_abs=float(np.max(np.abs(out-ref))))


def interpret(ns):
    rng = np.random.default_rng(63)
    x = rng.normal(size=(3, 8, 4608)).astype(np.float32)
    w = rng.normal(size=4608).astype(np.float32)
    a = (np.arange(1, 9)/36).astype(np.float32)
    out = np.full((3, 4608), np.nan, np.float32)
    ns["_mix_rmsnorm_kernel"][(3,)](*map(Buffer, (x, a, w, out)), 36864, 4608, 1, 8, 4608, 1.e-6, 8192)
    mixed = np.sum(x.astype(np.float64) * a[None, :, None], 1)
    expected = w*mixed/np.sqrt(np.mean(mixed**2, axis=1, keepdims=True)+1.e-6)
    np.testing.assert_allclose(expected, out, rtol=2.e-6, atol=1.e-6, equal_nan=False)
    return dict(dtype="float32", max_mix_abs=float(np.max(np.abs(expected-out))), selection=winners(),
                attention=[attention(ns, w, n, tile, combine)
                           for w in [-1, 1031] for tile in (64, 32)
                           for n, combine in [(1, 4), (4, 4), (17, 64), (17, 16)]])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("site", type=Path)
    cli.add_argument("directory", type=Path)
    args = cli.parse_args()
    if triton.__version__ != "3.9.0":
        cli.error("Review the Triton version")
    args.directory.mkdir(exist_ok=False, parents=True)
    ns, pin = import_module("dspark-compile").sources(args.source, args.site)
    interpreted = os.getenv("TRITON_INTERPRET") == "1"
    records = interpret(ns) if interpreted else compile_all(ns, args.directory)
    save(args.directory/"report.json", dict(interpret=interpreted, device=False, sources=pin,
         candidate_sha256=sha(Path(pair.__file__)), records=records))
