"""Compile and interpret the staged prefix reader without a GPU."""
import argparse
import ast
from importlib import import_module
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton
import triton.language as tl

from cdna2.io import read, save, sha
from cdna2.runtime import verified_site
from dspark_interpret import Buffer
from prefill_compile import inspect
from scripts.mini_kv_probe import params
from scripts.mini_prefix_reader import ATTN
from scripts.mini_reader import kq_strides


def load(root):
    path = (root/"site"/ATTN).resolve()
    ns = dict(__name__="prefix_reader", triton=triton, tl=tl)
    tree = ast.parse(path.read_bytes())
    names = {"_reader_prefix", "_prefix_private", "_rel_attention_kernel", "_split_combine_kernel", "_sigmoid"}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    assert len(tree.body) == len(names)
    exec(compile(tree, str(path), "exec"), ns)
    return ns


def compile_all(ns, out):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    fn = ns["_reader_prefix"]
    target = GPUTarget("hip", "gfx90a", 64)
    types = ["*bf16"]*4 + ["*fp32"]*2 + ["*i32"]*3 + ["fp32"] + ["i32"]*3
    results = {}
    for n, heads in ((2, 24), (4, 12)):
        const = dict(params(32, 8), **kq_strides(32, heads), READERS=n, num_tokens=8*n,
                     stride_vb=32*8*256, stride_vp=256, stride_vh=32*256)
        sig = dict(zip((a for a in fn.arg_names if a not in const), types, strict=True))
        attrs = {(i,): [["tt.divisibility", 16]] for i in range(9)}
        source = ASTSource(fn, signature=sig, constexprs=const, attrs=attrs)
        opts = dict(num_warps=8, num_stages=1, matrix_instr_nonkdim=16, enable_fp_fusion=True)
        obj = triton.compile(source, target=target, options=opts)
        label = f"prefix{n}"
        stats = inspect(obj, out/label)
        print(label, stats, flush=True)
        assert stats["dots"] == 4 and stats["mfma"] > 0
        assert stats["instructions"] == ["v_mfma_f32_16x16x16bf16_1k"]
        assert not any(stats[k] for k in ("sgpr_spill_count", "vgpr_spill_count", "scratch",
                                          "private_segment_fixed_size"))
        results[label] = dict(stats=stats, constants=const, options=opts, sha256=sha(out/(label+".hsaco")))
    return results


def run_counted(p, kernel, q, k, v, *args, **kwargs):
    """Count logical 64x128 K and V loads, including masked private tails."""
    counts = [0, 0]
    load = p.ti.InterpreterBuilder.create_masked_load

    def counted(self, ptr, mask, *extra):
        if ptr.data.shape == (64, 128):
            address = int(ptr.data[0, 0])
            for i, buf in enumerate((k, v)):
                if buf.data_ptr() <= address < buf.data_ptr()+buf.a.nbytes:
                    counts[i] += 1
        return load(self, ptr, mask, *extra)

    with patch.object(p.ti.InterpreterBuilder, "create_masked_load", counted):
        kernel(q, k, v, *args, **kwargs)
    return counts


def merge(ns, p, parts, mass, cu, gate, sink):
    tiles, nt, h, d = parts.a.shape
    n = len(cu.a)-1
    raw = Buffer(np.full((nt, h, d), np.nan, np.float32))
    lse = Buffer(np.full((h, nt), np.nan, np.float32))
    out = p.bf(np.full((nt, h, d), 42.))
    combine = ns["_split_combine_kernel"][(nt, h)]
    combine(parts, mass, lse, lse, raw, cu, n, tiles, nt, tiles*nt, nt, h*d,
            H=h, D=d, GATED=False, RAW=True, BLOCK_S=64)
    combine(parts, mass, gate, sink, out, cu, n, tiles, nt, tiles*nt, h*d, h,
            H=h, D=d, GATED=True, RAW=False, BLOCK_S=64)
    return raw, lse, out


def differential(ns, p, n, case, seed):
    # C4 normally launches twice with 12 of the 24 query heads per call.
    # Offset the second slice while retaining the full physical strides.
    rng = np.random.default_rng(seed)
    nt, d, columns, tiles = 8*n, 128, 16, 67
    h = (24 if n == 2 else 12) if case == "full" else 3
    offset = 12 if n == 4 and case == "full" else 0
    lengths = [8]*n
    past = [320+7*j for j in range(n)]
    splits = 2
    if case == "ragged":
        lengths = [8, 1, 3, 7][:n]
    if case == "empty":
        lengths[0] = 0
    if case == "short":
        past = [0, 62, 124, 185][:n]
    if case == "shear":
        # Different bias origins. Live rows cross both tile and page boundaries.
        past = [1272, 1278, 1343, 1405][:n]
        columns = 46
    if case == "full":
        splits = 13 if n == 2 else 128
    pages = rng.permutation(n*columns).reshape(n, columns)
    if case not in ("private", "short"):
        width = 38 if case == "shear" else 10
        shared = pages[0, :width].copy()
        if case in ("first", "second"):
            # Only one reader differs, on just one page in the middle.
            col = 4 + int(case == "second")
            mismatch = pages[-1, col]
        pages[:, :width] = shared
        if case in ("first", "second"):
            pages[-1, col] = mismatch
    if case == "empty":
        pages[0] = -1
    seq = p.buf(np.add(past, lengths))
    cu = p.buf(np.cumsum([0]+lengths))
    table = p.buf(pages)

    def sample(shape, skip=0):
        buf = p.bf(rng.standard_normal(shape, dtype=np.float32)*.4)
        buf.a = buf.a.reshape(-1)[skip:]
        return buf

    q = sample((nt, 24, d), offset*d)
    bias = sample((nt, 24, 1280), offset*1280)
    if case == "masked":
        # Suppress one entire historical tile on just one query/head.
        start = 1280 - ((past[0]+8+127)//128)*128
        bias.a[start:start+64] = 0xff80
    k, v = (sample((n*columns, 8, 32, 256), offset//3*32*256) for _ in range(2))
    gate, sink = sample((nt, h, d)), sample((nt, h))

    def launch(grouped):
        parts = Buffer(np.full((tiles, nt, h, d), np.nan, np.float32))
        mass = Buffer(np.full((h, tiles, nt), -np.inf, np.float32))
        name = "_reader_prefix" if grouped else "_rel_attention_kernel"
        grid = (splits, h//3, 1 if grouped else n)
        counts = run_counted(p, ns[name][grid], q, k, v, bias, parts, mass, table, seq, cu,
                             1.4426950408889634/d**.5, splits, nt, 24*d, d,
                             *([32*8*256, 256, 32*256]*2), 24*1280, 1280, h*d, d, tiles*nt, columns,
                             **params(32, 8 if grouped else 16), **(dict(READERS=n) if grouped else {}))
        live = np.isfinite(mass.a.transpose(1, 2, 0))
        expected = h*sum((start+t)//64+1 for start, m in zip(past, lengths) for t in range(m))
        assert live.sum() == expected - int(case == "masked")
        assert np.isfinite(parts.a[live]).all() and np.isnan(parts.a[~live]).all()
        raw, lse, out = merge(ns, p, parts, mass, cu, gate, sink)
        end = sum(lengths)
        assert np.isfinite(raw.a[:end]).all() and np.isfinite(lse.a[:, :end]).all()
        assert np.isnan(raw.a[end:]).all() and np.isfinite(p.restore(out)).all() and not out.a[end:].any()
        return counts, [x.a.tobytes() for x in (parts, mass, raw, lse, out)]

    baseline, ref = launch(False)
    actual, result = launch(True)
    assert result == ref, (case, n, [i for i in range(5) if result[i] != ref[i]])
    reads = sum((int(seq.a[j])+63)//64 for j in range(n) if lengths[j])
    # Mismatch on tile 2 also stops sharing tile 4 of the same physical split.
    common = dict(private=0, short=0, empty=0, first=3, second=3, shear=19).get(case, 5)
    assert baseline == [reads*(h//3)]*2, baseline
    assert actual == [(reads-common*(n-1))*(h//3)]*2, (case, n, actual, baseline)
    return dict(case=case, readers=n, lengths=lengths, seed=seed, heads=h, offset=offset,
                reference_kv_tiles=baseline[0], grouped_kv_tiles=actual[0], compared_bytes=sum(map(len, ref)))


def long_history(ns, p, n):
    """Every split and tile of one KV head. Uniform scores give an independent oracle."""
    nt, h, d, columns, tiles = n*8, 3, 128, 8217, 4109
    splits = 13 if n == 2 else 128
    total = 8192 + 2*n
    table = np.full((n, columns), -1, np.int32)
    table[:, :8192] = np.random.default_rng(42).permutation(8192)
    table[:, 8192:8194] = np.arange(8192, total).reshape(n, 2)
    values = (np.arange(total) % 31 + 1).astype(np.float32)
    values[8192:] = 50+np.arange(2*n)
    k = Buffer(np.zeros((total, 32, d), np.uint16))
    v = Buffer(np.broadcast_to(p.bf(values).a[:, None, None], k.a.shape).copy())
    k.dtype = v.dtype = "bfloat16"
    tail = np.array([32, 45, 41, 53][:n])
    q, bias = p.bf(np.zeros((nt, h, d))), p.bf(np.zeros((nt, h, 1280)))
    parts = Buffer(np.full((tiles, nt, h, d), np.nan, np.float32))
    mass = Buffer(np.full((h, tiles, nt), -np.inf, np.float32))
    cu = p.buf(np.arange(n+1)*8)
    counts = run_counted(p, ns["_reader_prefix"][(splits, 1, 1)], q, k, v, bias, parts, mass,
                         p.buf(table), p.buf(262144+tail+8), cu,
                         1.4426950408889634/d**.5, splits, nt, h*d, d, *([32*d, d, d]*2),
                         h*1280, 1280, h*d, d, tiles*nt, columns, **params(32, 8), READERS=n)
    assert counts == [4096+n]*2, counts
    expected = values[table[0, :8192]].reshape(-1, 2).mean(axis=1)
    assert (parts.a[:4096] == expected[:, None, None, None]).all()
    assert (mass.a[:, :4096] == 6).all()
    a, b = values[table[:, 8192:8194]].T
    size = np.repeat(tail, 8)+1+np.arange(nt)%8
    mean = (32*np.repeat(a, 8)+(size-32)*np.repeat(b, 8))/size
    np.testing.assert_allclose(parts.a[4096], np.broadcast_to(mean[:, None, None], (nt, h, d)), rtol=1e-6)
    np.testing.assert_allclose(mass.a[:, 4096], np.broadcast_to(np.log2(size), (h, nt)), rtol=1e-6)
    assert np.isnan(parts.a[4097:]).all() and np.isneginf(mass.a[:, 4097:]).all()
    # With zero gate and sink logits, the sink adds one unit to the
    # denominator and sigmoid(gate) scales the final output by one half.
    raw, lse, out = merge(ns, p, parts, mass, cu, q, p.bf(np.zeros((nt, h))))
    weight = 262144+size
    total_v = 32*values[:8192].sum() + size*mean
    expected_raw = np.broadcast_to((total_v/weight)[:, None, None], (nt, h, d))
    np.testing.assert_allclose(raw.a, expected_raw, rtol=1e-6)
    np.testing.assert_allclose(lse.a, np.broadcast_to(np.log(weight), (h, nt)), rtol=1e-6)
    expected_out = np.broadcast_to((.5*total_v/(weight+1))[:, None, None], (nt, h, d))
    np.testing.assert_array_equal(out.a, p.bf(expected_out).a)
    return dict(case="256k", readers=n, splits=splits, suffixes=tail.tolist(), kv_heads=1,
                grouped_kv_tiles=counts[0], checked_output_words=4097*nt*h*d)


def replay(ns, long_only):
    p = import_module("parity-interpret")
    results = []
    with p.shim:
        cases = ("shear", "masked", "shared", "first", "second", "private", "short", "ragged", "empty", "full")
        for case in (("256k",) if long_only else cases):
            for n in (2, 4):
                result = long_history(ns, p, n) if long_only else differential(ns, p, n, case, 121900+len(results))
                results.append(result)
                print(results[-1], flush=True)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--long", action="store_true")
    args = cli.parse_args()
    if not __debug__ or triton.__version__ != "3.9.0":
        raise ValueError("Require Triton 3.9.0 with assertions enabled")
    site = verified_site(args.root/"site")
    manifest = read(args.root/"build.json")
    assert manifest["reader_arm"] == "prefix" and site == manifest["site_hash"]
    args.out.mkdir(parents=True)
    env = load(args.root)
    report = dict(site=site, compiler=triton.__version__, device_execution=False, source=sha(__file__))
    if os.environ["TRITON_INTERPRET"] == "1":
        report["cases"] = replay(env, args.long)
    else:
        report["objects"] = compile_all(env, args.out)
    save(args.out/"summary.json", report)
