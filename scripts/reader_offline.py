"""Offline gfx90a objects and differential Triton replay for the exact reader wheels."""
import argparse
import ast
from importlib import import_module
import os
import re
from pathlib import Path

import triton
import triton.language as tl

from cdna2.io import read, save, sha
from cdna2.runtime import verified_site
from prefill_compile import inspect, kernels
from scripts import mini_reader
from scripts.mi210.reader_sites import ADJACENT, ARMS, ATTN, query_tile
from scripts.mini_kv_probe import params


def load(root, arm):
    path = (root/arm/"site"/ATTN).resolve()
    ns = dict(__name__="reader_"+arm, triton=triton, tl=tl)
    tree = ast.parse(path.read_bytes())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                 and n.name in ("_reader_"+arm, "_rel_attention_kernel", "_split_combine_kernel", "_sigmoid")]
    exec(compile(tree, str(path), "exec"), ns)
    return ns


def compile_all(root, out):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    compiled = {}

    def emit(fn, label, types, const, warps, fusion, aligned=True, **options):
        sig = dict(zip((a for a in fn.arg_names if a not in const), types, strict=True))
        attrs = {(i,): [["tt.divisibility", 16]] for i, key in enumerate(fn.arg_names)
                 if sig.get(key, "").startswith("*") or (aligned and key in sig and (key == "R" or
                 (key.startswith("stride_") and key not in ("stride_lh", "stride_table"))))}
        src = ASTSource(fn, signature=sig, constexprs=const, attrs=attrs)
        obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64),
                             options=dict(num_warps=warps, num_stages=1, enable_fp_fusion=fusion, **options))
        stats = inspect(obj, out/label)
        print(label, stats["vgpr_count"], stats["sgpr_spill_count"], stats["scratch"], stats["mfma"], flush=True)
        stats["occupancy"] = int(re.search(r"; Occupancy:\s+(\d+)", obj.asm["amdgcn"])[1])
        if "matrix_instr_nonkdim" in options:
            mini_reader.check_reader(stats, const["BLOCK_Q"], options["matrix_instr_nonkdim"],
                                     original_qk8=label.startswith("q8local_"))
        # Retain scalar spills in the older arms for comparison.
        assert not stats["scratch"] and not stats["vgpr_spill_count"] and not stats["private_segment_fixed_size"]
        if "combine" not in label:
            assert stats["mfma"]
        compiled[label] = dict(stats=stats, sha256=sha(out/(label+".hsaco")), constants=const,
                               aligned=aligned, warps=warps, options=options)

    bf, fp, i = "*bf16", "*fp32", "*i32"
    for arm in ARMS:
        ns = load(root, arm)
        cfg = params(32, query_tile(arm))
        pages = arm in mini_reader.KQ or arm == "q8local"
        for heads in ((24, 12) if pages else (24,)):
            strides = mini_reader.STRIDES if arm == "mfma16" else {}
            if pages:
                strides = mini_reader.kq_strides(32, heads)
            options = dict(matrix_instr_nonkdim=mini_reader.KQ.get(arm, 16)) if strides else {}
            for aligned in (False, True):
                label = f"{arm}_{int(aligned)}" + ("_c4" if heads == 12 else "")
                emit(ns["_reader_"+arm], label,
                     [bf]*4+[fp, fp, i, i, i, "fp32"]+["i32"]*(16-len(strides)),
                     dict(cfg, **strides), 4, True, aligned, **options)
    for raw in (False, True):
        emit(ns["_split_combine_kernel"], f"combine_{int(raw)}",
             [fp, fp]+[fp if raw else bf]*3+[i]+["i32"]*6,
             dict(H=12 if raw else 24, D=128, GATED=not raw, RAW=raw, BLOCK_S=64), 1, False, False)
    for repeat, k in ((8, 2304), (1, 1152)):
        emit(kernels(root, "wide")["_wide_mm"], f"wide_mm_{repeat}",
             ["*fp16", "*u8", "*u8", fp, fp, fp, i, i, i, bf, "i32"],
             dict(K=k, N=2304, REPEAT=repeat, NV=True, BM=16, BN=64, BK=128, LOADER=2), 2, False)
    return compiled


def replay(root):
    import numpy as np
    from dspark_interpret import Buffer
    p = import_module("parity-interpret")
    env = {a: load(root, a) for a in ARMS}
    cases = []
    # Non-contiguous shared pages with different private tails. One empty lane,
    # an unaligned last key and fully private pages exercise masking and isolation.
    for n, shared, ragged in [(1, False, False), (2, False, False), (2, False, True),
                              (4, True, False), (4, False, True), (4, False, False)]:
        rng = np.random.default_rng(181200+n)
        nt, heads, h, d, e = n*8, 2, 6, 128, 1280
        lengths = [8]*n if not ragged else [8, 1, 7, 0][:n]
        cu = p.buf(np.cumsum([0]+lengths))
        seq = p.buf([129+9*j+m for j, m in enumerate(lengths)])
        pages = rng.permutation(n*6).reshape(n, 6)
        if shared:
            pages[:, :4] = pages[0, :4]
        table = p.buf(pages)
        def sample(*shape):
            return p.bf(rng.standard_normal(shape, dtype=np.float32)*.25)
        q, bias = sample(nt, h, d), sample(nt, h, e)
        k, v = [sample(n*6, 32, heads, d) for _ in range(2)]
        gate, sink = sample(nt, h, d), sample(nt, h)
        tiles, splits = 67, 5

        def launch(arm):
            ns = env[arm or "control"]
            reader = ns["_reader_"+arm if arm else "_rel_attention_kernel"]
            grid = (n, splits, heads) if arm in ADJACENT else (splits, heads, n)
            parts = Buffer(np.full((tiles, nt, h, d), np.nan if arm == "empty" else 0., np.float32))
            mass = Buffer(np.full((h, tiles, nt), -np.inf, np.float32))
            reader[grid](q, k, v, bias, parts, mass, table, seq, cu, 1.4426950408889634/d**.5,
                         splits, nt, h*d, d, *([32*heads*d, heads*d, d]*2), h*e, e, h*d, d,
                         tiles*nt, 6, **params(32, query_tile(arm)))
            live = np.isfinite(mass.a.transpose(1, 2, 0))
            assert live.sum() == h*sum((int(seq.a[j])-m+t)//64+1 for j,m in enumerate(lengths) for t in range(m))
            assert np.isfinite(parts.a[live]).all()
            if arm == "empty":
                assert np.isnan(parts.a[~live]).all()
            raw = Buffer(np.full((nt, h, d), np.nan, np.float32))
            lse = Buffer(np.full((h, nt), np.nan, np.float32))
            out = p.bf(np.full((nt, h, d), 42.))
            combine = ns["_split_combine_kernel"][(nt, h)]
            combine(parts, mass, lse, lse, raw, cu, n, tiles, nt, tiles*nt, nt, h*d,
                    H=h, D=d, GATED=False, RAW=True, BLOCK_S=64)
            combine(parts, mass, gate, sink, out, cu, n, tiles, nt, tiles*nt, h*d, h,
                    H=h, D=d, GATED=True, RAW=False, BLOCK_S=64)
            end = sum(lengths)
            assert np.isfinite(raw.a[:end]).all() and np.isfinite(lse.a[:, :end]).all()
            assert np.isnan(raw.a[end:]).all() and np.isfinite(p.restore(out)).all() and not out.a[end:].any()
            return [a.tobytes() for a in (parts.a[live], mass.a, raw.a, lse.a, out.a)]

        with p.shim:
            ref = launch(None)
            for arm in ARMS:
                assert launch(arm) == ref, arm
        cases.append(dict(clients=n, shared=shared, lengths=lengths, bytes_per_arm=sum(map(len, ref))))
        print(cases[-1], flush=True)
    return cases


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sites", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not __debug__ or triton.__version__ != "3.9.0":
        raise RuntimeError("Require interpreter adapters for Triton 3.9.0 with checks enabled")
    identities = {a: verified_site(args.sites/a/"site") for a in ARMS}
    assert identities == read(args.sites/"plan.json")["sites"]
    report = dict(device_execution=False, sites=identities, compiler=triton.__version__, source=sha(__file__))
    args.out.mkdir(parents=True)
    if os.environ["TRITON_INTERPRET"] == "1":
        report["replay"] = replay(args.sites)
    else:
        report["objects"] = compile_all(args.sites, args.out)
    save(args.out/"summary.json", report)
