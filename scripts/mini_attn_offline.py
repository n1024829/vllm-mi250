"""Compile and differentially replay the staged Mini attention kernels offline."""
import argparse
from importlib import import_module
import os
from pathlib import Path

import numpy as np
import triton

from cdna2.io import save, sha
from scripts import mini_reader
from scripts.mini_attn_stage import _flat_capacity, prepare
from scripts.mini_kv_probe import params
from scripts.mini_kv_stage import kernel_source
from scripts.prefetch_variants import section


def load(root, out):
    site = root / "combined/site"
    module = (site / "cdna2_inkling/ops/attention.py").read_text(encoding="utf8")
    source = kernel_source(site)
    for name in ("_query_tile_prefix", "_flat_rel_attention_kernel"):
        source += "\n" + section(module, name)
    sources = {"kernels": source}
    for arm in ("mfma16", "kq"):
        tuned = (root / arm / "site/cdna2_inkling/ops/attention.py").read_text(encoding="utf8")
        for name in ("_query_tile_prefix", "_split_combine_kernel"):
            if section(module, name) != section(tuned, name):
                raise ValueError(f"Changed shared kernel {name}")
        variant = "import triton\nimport triton.language as tl\n"
        for name in (f"_{arm}_rel_attention_kernel", "_flat_rel_attention_kernel"):
            variant += "\n" + section(tuned, name)
        sources[arm] = variant
    kernels = {}
    for label, code in sources.items():
        path = out / (label+".py")
        path.write_text(code, encoding="utf8", newline="\n")
        ns = dict(__name__=label)
        exec(compile(code, str(path.resolve()), "exec"), ns)
        kernels[label] = ns
    return kernels


def compile_cases(kernels, out):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from prefill_compile import inspect
    cases = {}

    def emit(name, label, types, const, *, arm="kernels", aligned=False, **opts):
        fn = kernels[arm][name]
        sig = dict(zip((a for a in fn.arg_names if a not in const), types, strict=True))
        attrs = {(i,): [["tt.divisibility", 16]] for i, key in enumerate(fn.arg_names)
                 if sig.get(key, "").startswith("*") or (aligned and key in sig
                 and key.startswith("stride_") and key not in ("stride_lh", "stride_table"))}
        src = ASTSource(fn, signature=sig, constexprs=const, attrs=attrs)
        obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=opts)
        stats = inspect(obj, out / label)
        if arm != "kernels":
            mini_reader.check_reader(stats, const["BLOCK_Q"], opts["matrix_instr_nonkdim"])
        if stats["scratch"] or stats["private_segment_fixed_size"] or stats["vgpr_spill_count"]:
            raise ValueError((label, stats))
        if name != "_query_tile_prefix" and not stats["mfma"]:
            raise ValueError(label)
        if opts.get("matrix_instr_nonkdim") == 16 and not any("16x16" in s for s in stats["instructions"]):
            raise ValueError("Missing 16x16 MFMA")
        cases[label] = dict(stats=stats, options=opts, constants=const, aligned=aligned,
                            sha256=sha(out/(label+".hsaco")))
        print(label, stats["vgpr_count"], stats["sgpr_spill_count"], stats["mfma"], flush=True)

    bf, i, j, fp = "*bf16", "*i32", "*i64", "*fp32"
    for bits in (1, 2, 4, 8):
        emit("_query_tile_prefix", f"prefix_{bits}", [i, i, "i32"],
             dict(BLOCK=1 << bits, BLOCK_Q=16), num_warps=1, enable_fp_fusion=True)
    for local in (True, False):
        for page in (16, 32, 64):
            for arm, block_q, matrix in (("kq", 4, 16), ("kq", 8, 32), ("kq", 16, 32),
                                         ("mfma16", 16, 16), ("kernels", 16, None)):
                strides = mini_reader.kq_strides(page) if arm == "kq" else mini_reader.STRIDES if matrix else {}
                reader = [bf]*4 + [fp, fp, i, i, i, "fp32"] + ["i32"]*(16-len(strides))
                cfg = dict(params(page, block_q), WINDOW=1023 if local else -1, **strides)
                opts = dict(num_warps=4, num_stages=1, enable_fp_fusion=True, arm=arm)
                if matrix:
                    opts["matrix_instr_nonkdim"] = matrix
                tag = {"kq": f"kq{block_q}_", "mfma16": "mfma16_", "kernels": ""}[arm]
                for aligned in (False, True):
                    prefix = tag + ("aligned_" if aligned else "")
                    name = f"_{arm}_rel_attention_kernel" if matrix else "_rel_attention_kernel"
                    emit(name, f"{prefix}dense_{local}_{page}", reader, cfg, aligned=aligned, **opts)
                    if block_q != 16:
                        continue  # Only rectangular batches can take the short tiles.
                    for bits in (1, 2, 4, 8):
                        emit("_flat_rel_attention_kernel", f"{prefix}flat_{local}_{page}_{bits}",
                             reader + [i, "i32"], dict(cfg, SEARCH=bits), aligned=aligned, **opts)
        prologue = [bf]*9 + [j, j, i, j, i, i] + ["i32"]*17 + ["fp32"]*4
        prologue += [bf]*4 + ([] if local else [fp]) + [bf]*3 + [i, i, "i32", "i32", "fp32"]
        cfg = dict(W=4, D=128, DYNAMIC=not local, BT=4, HQ=24, D_REL=16, E=1024,
                   SHIFT_W=1536, HAS_TAU=not local, BLOCK_HQ=32, QR_TOKENS=1)
        if local:
            cfg["tau_ptr"] = None
        for tile, inst in ((256, 0), (128, 16), (256, 16)):
            opts = dict(matrix_instr_nonkdim=inst) if inst else {}
            emit("_attn_prologue_kernel", f"prologue_{local}_{tile}_{inst}", prologue,
                 dict(cfg, BLOCK_E=tile), num_warps=4, enable_fp_fusion=False, **opts)
    return cases


def replay(kernels):
    from dspark_interpret import Buffer
    p = import_module("parity-interpret")
    ns = kernels["kernels"]
    rng = np.random.default_rng(71396)
    cases = []

    def sample(*shape):
        return p.bf(rng.standard_normal(shape, dtype=np.float32)*.25)

    def mixed(lengths, splits, page, local):
        n, h, d, e = len(lengths), 3, 128, 1280
        nt = sum(lengths) + 2
        cu = p.buf(np.cumsum([0]+lengths))
        seq = p.buf([m + (1030 if local else 35) + j for j, m in enumerate(lengths)])
        pages = (int(seq.a.max())+page-1)//page
        table = p.buf(rng.permutation(n*pages).reshape(n, pages))
        q, bias = sample(nt, h, d), sample(nt, h, e)
        k, v = [sample(n*pages, page, 1, d) for _ in range(2)]
        gate, sinks = sample(nt, h, d), sample(nt, h)
        tiles = min(17 if local else 1000, (pages*page+63)//64)
        dense = n*((max(lengths)+15)//16)
        cap = _flat_capacity(nt, n, max(lengths), 16, 3, 128)
        bits = (n-1).bit_length()
        units = p.buf([-1]*(n+1))
        live = [(m+15)//16 for m in lengths]
        if cap:
            ns["_query_tile_prefix"][(1,)](cu, units, n, BLOCK_Q=16, BLOCK=1 << bits)
            np.testing.assert_array_equal(units.a, np.cumsum([0]+live))
            assert units.a[-1] <= cap < dense
        else:
            assert len(set(lengths)) == 1

        short_q = 4 if max(lengths) <= 4 else 8 if max(lengths) <= 8 else 16
        assert dense == n*((max(lengths)+short_q-1)//short_q)

        def run(flat, arm):
            parts = Buffer(np.zeros((tiles, nt, h, d), np.float32))
            masses = Buffer(np.full((h, tiles, nt), -np.inf, np.float32))
            grid = (cap*splits, 1, 1) if flat else (dense//n*splits, 1, n)
            name = "_rel_attention_kernel" if arm == "kernels" else f"_{arm}_rel_attention_kernel"
            reader = kernels[arm]["_flat_rel_attention_kernel" if flat else name]
            block_q = short_q if arm == "kq" else 16
            extra = (units, n, bits) if flat else ()
            reader[grid](q, k, v, bias, parts, masses, table, seq, cu, 1.4426950408889634/d**.5,
                         splits, nt, h*d, d, *([page*d, d, d]*2), h*e, e, h*d, d, tiles*nt, pages,
                         *extra, **dict(params(page, block_q), WINDOW=1023 if local else -1))
            out = p.bf(np.full((nt, h, d), 42.))
            ns["_split_combine_kernel"][(nt, h)](
                parts, masses, gate, sinks, out, cu, n, tiles, nt, tiles*nt, h*d, h,
                H=h, D=d, GATED=True, RAW=False, BLOCK_S=64)
            assert np.isfinite(p.restore(out)).all() and not out.a[-2:].any()
            assert np.any(out.a[:-2]) and np.isfinite(masses.a[:, 0, :-2]).all()
            return [x.a.tobytes() for x in (parts, masses, out)]

        ref = run(False, "kernels")
        for arm in kernels:
            if arm != "kernels":
                assert run(False, arm) == ref, arm
            if cap:
                assert run(True, arm) == ref, arm
        cases.append(dict(lengths=lengths, page=page, local=local, splits=splits,
                          dense=dense, flat=cap, live=sum(live), kq_tile=short_q, bytes_per_reader=sum(map(len, ref))))
        print(cases[-1], flush=True)

    def projection(local):
        # Exercise both column tiles of the sheared projection at a request
        # boundary. The MFMA layout is checked in the compiled object above.
        n, h, e = 3, 24, 1280
        q, r = sample(n, h, 128), sample(n, h, 16)
        qs, rs = sample(h, 128), sample(h, 16)
        proj = sample(8, 17, 1536)
        tau = None if local else Buffer(np.array([1., 1.25, .875], dtype=np.float32))
        seq, cu, lengths = p.buf([0, 1, 1]), p.buf([0, 1, 3]), p.buf([1025, 2305])

        def project(tile):
            out = p.bf(np.full((n+1, h, e), 42.))
            for t in range(n):
                for chunk in range(e//tile):
                    ns["qr_clip_rel_tokens"][(1,)](
                        t, 1, chunk, n, q, r, qs, rs, tau, proj, q, out, seq, cu, lengths,
                        h*128, h*16, 22.627416997969522, 8., 1e-6, H=h, D=128,
                        D_REL=16, E=1024, W=1536, HAS_TAU=not local, BLOCK_H=32, BLOCK_E=tile)
            values = p.restore(out)
            assert np.isfinite(values).all() and (values[-1] == 42.).all()
            assert (values[:-1] != 42.).all()
            return out.a

        # Masked heads 24..31 still evaluate rsqrt(0) before tl.where.
        # Check all live outputs above, including the last shifted column.
        with np.errstate(divide="ignore", invalid="ignore"):
            np.testing.assert_array_equal(project(128), project(256))
        cases.append(dict(projection=True, local=local, words=n*h*e))
        print(cases[-1], flush=True)

    with p.shim:
        for local in (True, False):
            projection(local)
        for lengths, splits, page, local in (([1], 1, 32, False), ([4], 2, 16, True),
                                             ([5], 2, 32, False), ([8]*4, 3, 32, True), ([9], 1, 64, False),
                                             ([33, 1], 1, 16, False), ([0, 8, 41, 0, 3], 3, 32, False),
                                             ([17, 0, 1], 2, 64, True), ([1, 65, 7, 0], 1, 32, True),
                                             ([495]+[1]*15, 1, 32, False)):
            mixed(lengths, splits, page, local)
    return cases


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("builds", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    if not __debug__ or triton.__version__ != "3.9.0":
        raise RuntimeError("Require Triton 3.9.0 with assertions")
    sites = prepare(args.builds)
    args.out.mkdir(parents=True)
    kernels = load(args.builds, args.out)
    mode = {"0": "compile", "1": "interpret"}[os.environ["TRITON_INTERPRET"]]
    results = replay(kernels) if mode == "interpret" else compile_cases(kernels, args.out)
    save(args.out/"summary.json", dict(mode=mode, cases=results, sites=sites, script=sha(__file__),
                                      triton=triton.__version__, device_execution=False))
