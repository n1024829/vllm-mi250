"""Isolated Mini grouped projections. Offline compilation or CPU interpreter only."""
import argparse
import os
from pathlib import Path
import re
import tempfile
from unittest.mock import patch

import numpy as np
import triton

from cdna2.backend import stock_sources
from cdna2.io import digest, save, sha
from cdna2.packed import Projection
from cdna2.reference import e4m3fn, e8m0
from expert_loader_replay import kernel, sources
from expert_layout import tile
from fusion_reference import bf, unpack


def variants(nv):
    return ("control", "tile") if nv else ("control", "tile", "fold", "bits")


def select(mode, p, scales):
    """Host check on immutable fixture bytes before generating a specialised call."""
    if mode not in variants(p.fmt == "nvfp4") or p.fmt not in ("nvfp4", "mxfp8"):
        raise ValueError("Unknown Mini experiment")
    if mode in ("fold", "bits") and (scales.min() < 10 or scales.max() > 246):
        # E4M3FN exponents range from -9 to 8. Keep every finite, nonzero
        # product in the normal BF16 range. Outliers use the full control.
        return "control"
    return mode


def generate(base, mode):
    if mode == "control":
        return base
    if mode == "tile":
        lo = base.index("            pos = start // pack")
        hi = base.index("            if NV:", lo)
        body = """            tl.static_assert(LOADER == 2 and BN == 32 and K % BK == 0 and N % BN == 0)
            tl.static_assert(BK == (128 if NV else 64))
            codes: tl.constexpr = BN * (BK // pack)
            span: tl.constexpr = BN * (BK // pack + BK // group)
            i = (e * (N // BN) + tl.program_id(1)) * (K // BK) + start // BK
            wp = W + i * span
            lane = tl.arange(0, BN)[:, None]
            raw = tl.load(wp + lane * (BK // pack) + tl.arange(0, BK // pack)[None, :])
            s = tl.load(wp + codes + lane * (BK // group) + tl.arange(0, BK // group)[None, :])
"""
    else:
        lo = base.index("                exponent = s.to(tl.int32)", base.index("        if LOADER:"))
        hi = base.index("        else:\n            raw = tl.load(W", lo)
        # The exact FP16 encoding of E4M3FN / 256 normalises the subnormal
        # codes during widening. Scale bytes are prechecked by select().
        body = """                tl.static_assert(LOADER == 2 and not NV)
                u = raw.to(tl.int32)
                h = ((u & 127) << 7) | ((u & 128) << 8)
                x = h.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
                exponent = s.to(tl.int32)
"""
        if mode == "fold":
            body += """                scale = ((exponent + 8) << 23).to(tl.float32, bitcast=True)
                q = tl.where((u & 127) == 127, float("nan"), x)
                w = tl.reshape(tl.reshape(q, (BN, BK // 32, 32)) * scale[:, :, None],
                               (BN, BK)).to(tl.bfloat16)
"""
        elif mode == "bits":
            body += """                high = x.to(tl.uint32, bitcast=True) >> 16
                offset = (exponent - 119) * 128
                scaled = tl.reshape(tl.reshape(high.to(tl.int32), (BN, BK // 32, 32))
                                    + offset[:, :, None], (BN, BK))
                bits = tl.where((u & 127) == 0, u << 8, scaled)
                bits = tl.where((u & 127) == 127, 0x7fc0, bits)
                w = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)
"""
        else:
            raise ValueError(mode)
    return base[:lo] + body + base[hi:]


def config(p, bm):
    return dict(K=p.k, N=p.n, REPEAT=p.repeat, NV=p.fmt == "nvfp4",
                BM=bm, BN=32, BK=128 if p.fmt == "nvfp4" else 64, LOADER=2)


def compile_all(functions, dest):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from prefill_compile import inspect

    rows = {}
    for nv in (True, False):
        for repeat, k in ((8, 2304), (1, 1152)):
            p = Projection("nvfp4" if nv else "mxfp8", 128, 2304, k, repeat)
            plans = [(mode, bm, False) for mode, bm in cases(nv)]
            plans.extend(("control", bm, True) for bm in (32, 64))
            for mode, bm, fixed in plans:
                tag = f"{p.fmt}_w{'13' if repeat == 8 else '2'}_{mode}_{bm}" + ("_fixed" if fixed else "")
                fn = functions[mode]
                params = config(p, bm)
                types = ["*fp16" if nv else "*bf16", "*u8", "*u8", "*fp32", "*fp32", "*fp32",
                         "*i32", "*i32", "*i32", "*bf16", "i32"]
                args = dict(zip((arg for arg in fn.arg_names if arg not in params), types, strict=True))
                attrs = {(i,): [["tt.divisibility", 16]] for i in range(len(args))}
                src = ASTSource(fn, signature=args, constexprs=params, attrs=attrs)
                opts = dict(num_warps=2, num_stages=1, enable_fp_fusion=False)
                if fixed:
                    opts["matrix_instr_nonkdim"] = 16
                obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=opts)
                stats = inspect(obj, dest / tag)
                asm = obj.asm["amdgcn"]
                if not stats["mfma"] or stats["dots"] != 1:
                    raise ValueError(f"Unexpected dot lowering {tag}")
                if (fixed or bm == 16) and not all("16x16x16" in op for op in stats["instructions"]):
                    raise ValueError(f"Unexpected matrix instruction shape {tag}")
                for name, prefix in (("vector", "v_"), ("buffer", "buffer_load"), ("global", "global_load"),
                                     ("perm", "v_perm"), ("lane", "v_readfirstlane"), ("barriers", "s_barrier")):
                    stats[name] = len(re.findall(r"^\s*" + prefix + r"\w*", asm, re.M))
                stats["occupancy"] = int(re.search(r"; Occupancy:\s+(\d+)", asm)[1])
                spill = any(stats[k] for k in ("vgpr_spill_count", "sgpr_spill_count",
                                               "private_segment_fixed_size", "scratch"))
                rows[tag] = dict(stats=stats, spill=spill, constants=params, options=opts)
                print(tag, stats["vector"], stats["vgpr_count"], stats["occupancy"], spill, flush=True)
    return rows


def cases(nv):
    for v in variants(nv):
        yield v, 16
    for bm in (32, 64):
        yield "control", bm


def launch(functions, mode, p, bm, w, s, x, slots, owners):
    from fusion_interpret import buf

    nv = p.fmt == "nvfp4"
    rows = len(x) * p.repeat
    chosen = select(mode, p, s)
    if chosen == "tile":
        w = tile(p, w, s)
        s = np.zeros(1, np.uint8)  # the derived kernel reads only W
    if len(slots) != len(owners) * bm or p.n % 32 or p.k % (128 if nv else 64):
        raise ValueError("Incomplete probe tile")
    out = buf(np.full((rows + 1, p.n), 0x7bad, np.uint16), True)
    # Neutral outer factor. No activation quantisation in this component.
    peak = buf(np.full(len(x), 1536, np.float32))
    ones = buf(np.ones(p.experts, np.float32))
    route = [buf(np.array(v, np.int32)) for v in (slots, owners, [len(slots)])]
    functions[chosen][(len(owners), p.n // 32)](
        buf(x, not nv), buf(w), buf(s), peak, ones, ones, *route, out, rows, **config(p, bm))
    if not (out.a[-1] == 0x7bad).all():
        raise ValueError("Sentinel overwritten")
    return chosen, out.a[:-1]


def operands(functions, mode):
    """Every MXFP8 byte and E8M0 byte. Capture the real argument before tl.dot."""
    from fusion_interpret import ti

    p = Projection("mxfp8", 1, 32, 256, 1)
    codes = np.arange(256, dtype=np.uint8)
    w = np.broadcast_to(codes, p.weight_shape).copy()
    x = np.zeros((1, 256), np.uint16)
    table = np.array([e4m3fn(i) for i in range(256)])
    blocks = []

    def capture(self, a, b, d, *args):
        blocks.append(b.data.T.copy().view(np.uint16))
        return d

    results = []
    with patch.object(ti.InterpreterBuilder, "create_dot", capture):
        for begin, end in ((0, 10), (10, 247), (247, 256)):
            for start in range(begin, end, 32):
                ids = np.arange(start, min(start + 32, end))
                padded = np.pad(ids, (0, 32-len(ids)), mode="edge")
                s = np.broadcast_to(padded[None, :, None], p.scale_shape).astype(np.uint8).copy()
                blocks.clear()
                selected, _ = launch(functions, mode, p, 16, w, s, x, [0] + [1]*15, [0])
                assert selected == (mode if begin == 10 or mode == "tile" else "control")
                got = np.concatenate(blocks, axis=1)[:len(ids)]
                want = bf(table[None, :] * np.array([e8m0(int(i)) for i in ids])[:, None])
                nan = (want & 0x7fff) > 0x7f80
                np.testing.assert_array_equal((got & 0x7fff) > 0x7f80, nan)
                np.testing.assert_array_equal(got[~nan], want[~nan])
                results.append((selected, got.size))
    return {v: sum(n for name, n in results if name == v) for v in sorted(set(k for k, _ in results))}


def scale_offsets(dest):
    """Check the plugin's actual auxiliary activation maps by independent tensor inversion."""
    from fusion_interpret import buf

    src = stock_sources()["ops/mxfp8.py"]
    src += """
@triton.jit
def _place(X, Out, COLS: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, 128)
    val = tl.load(X + row * COLS + col, col < COLS, other=0)
    tl.store(Out + _scale_offsets(row, col, COLS, TILE), val, col < COLS)
"""
    fn = kernel(src, dest / "scales.py", "_place")
    rng = np.random.default_rng(1216)
    cases = []
    for rows, cols in ((256, 36), (256, 72)):
        for size in (0, 8, 128):
            ids = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
            for logical in (ids, rng.permutation(ids.ravel()).reshape(ids.shape).astype(np.uint8)):
                out = buf(np.zeros_like(logical))
                fn[(rows,)](buf(logical), out, COLS=cols, TILE=size)
                back = out.a
                if size == 128:
                    back = back.reshape(-1, cols//4, 32, 4, 4).transpose(0, 3, 2, 1, 4)
                elif size == 8:
                    back = back.reshape(-1, cols//4, 8, 4).swapaxes(1, 2)
                np.testing.assert_array_equal(back.reshape(logical.shape), logical)
            cases.append(dict(rows=rows, cols=cols, tile=size))
    return cases


def row_stability(dest):
    """Move one BF16 row in the first program across Mini's dispatch thresholds."""
    from fusion_interpret import buf, ti
    from prefill_interpret import dot

    src = stock_sources()["ops/linear.py"]
    group = kernel(src, dest / "linear.py", "_k_group_kernel")
    combine = kernel(src, dest / "reduce.py", "_k_group_sum_kernel")
    rng = np.random.default_rng(1216)
    k, n = 2304, 32
    x = bf(rng.standard_normal(k))
    w = bf(rng.standard_normal((n, k)))
    # A cancellation witness distinguishes (a+b)+c from a+(b+c).
    x[::1024] = bf(np.ones(3))
    w[0] = 0
    w[0, ::1024] = bf([2**25, -(2**25), 1])
    product = unpack(w) * unpack(x)
    parts = np.stack([np.add.accumulate(product[:, start:start+1024], axis=1)[:, -1]
                      for start in range(0, k, 1024)])
    expected = bf((parts[0] + parts[1]) + parts[2])
    assert expected[0] == 0x3f80 and (parts[0] + (parts[1] + parts[2]))[0] == 0
    rows = []
    with patch.object(ti.InterpreterBuilder, "create_dot", dot):
        for m in (1, 8, 16, 17, 128, 129, 511, 512, 513, 4095, 4096, 4097):
            # The sizes below mirror the stock gfx90a caps. Only launch the
            # first M tile, keeping the real runtime M and split stride.
            stock = (16 if m <= 128 else 32, 32 if m <= 16 else 64, m < 4096)
            for label, (bm, bn, split) in (("fixed", (16, 32, False)), ("stock", stock)):
                index = min(bm, m)-1
                inputs = bf(rng.standard_normal((min(bm, m), k)))
                inputs[index] = x
                out = np.full((m+1, n), 0x7bad, np.uint16)
                partials = np.full((3, m, n), np.nan, np.float32)
                group[(1, 1, 3 if split else 1)](
                    buf(inputs, True), buf(w, True), buf(partials) if split else buf(out, True),
                    m, N=n, K=k, BM=bm, BN=bn, SPLIT=split)
                if split:
                    np.testing.assert_array_equal(partials[:, index].view(np.uint32), parts.view(np.uint32))
                    assert np.isnan(partials[:, index+1:]).all()
                    combine[(1,)](buf(partials), buf(out, True), m*n, GROUPS=3, BLOCK=bm*n)
                np.testing.assert_array_equal(out[index], expected)
                assert (out[index+1:] == 0x7bad).all()
                rows.append(dict(m=m, index=index, mode=label, bm=bm, bn=bn, split=split, words=n))
    return rows


def fingerprints(functions, p, bm, mode):
    """Four signed impulse responses encode the base-seven index of each output."""
    from fusion_interpret import dot, ti
    from expert_layout import fingerprint

    x, w, s, expected = fingerprint(p)
    rows = len(x) * p.repeat
    live = np.arange(4) * p.repeat + (np.arange(4) % p.repeat)
    slots = list(reversed(live)) + [rows] * (bm - len(live))
    with patch.object(ti.InterpreterBuilder, "create_dot", dot):
        selected, y = launch(functions, mode, p, bm, w, s, x, slots, [0])
    assert selected == mode and (np.delete(y, live, axis=0) == 0x7bad).all()
    np.testing.assert_array_equal(y[live], expected)
    return dict(fmt=p.fmt, repeat=p.repeat, bm=bm, mode=mode, words=expected.size)


def dense(functions, fmt, repeat):
    """Full K, multiple owners, a 65-row run and a partial final block."""
    from fusion_interpret import ti
    from packed_check import oracle
    from prefill_interpret import dot

    nv = fmt == "nvfp4"
    p = Projection(fmt, 2, 32, 2304 if repeat == 8 else 1152, repeat)
    rng = np.random.default_rng(1216 + repeat)
    ids = np.full(65 * repeat, -1, np.int32)
    ids[np.arange(65) * repeat] = 0
    if repeat == 8:
        ids[1::8] = 1
    else:
        ids = np.append(ids, np.ones(3, np.int32))
    ids = ids.reshape(-1, repeat)
    for row in ids:
        rng.shuffle(row)
    ids = ids.flatten()
    w = rng.integers(0, 256, p.weight_shape, np.uint8)
    if not nv:
        w[(w & 127) == 127] = 0
    lo, hi = (76, 127) if nv else (113, 119)
    s = rng.integers(lo, hi, p.scale_shape, np.uint8)
    raw = rng.standard_normal((len(ids)//repeat, p.k), dtype=np.float32)
    x = raw.astype(np.float16) if nv else bf(raw)
    bank = w, s, np.ones(p.experts, np.float32), np.ones(1, np.float32)
    want = oracle(p, ids, x.astype(np.float32) if nv else unpack(x), np.full(len(x), 1536, np.float32), bank)
    want[ids < 0] = 0x7bad
    rows = []
    for mode, bm in cases(nv):
        slots, owners = [], []
        for e in (1, 0):
            live = np.flatnonzero(ids == e).tolist()
            live += [len(ids)] * (-len(live) % bm)
            slots.extend(live)
            owners.extend([e] * (len(live) // bm))
        with patch.object(ti.InterpreterBuilder, "create_dot", dot):
            selected, got = launch(functions, mode, p, bm, w, s, x, slots, owners)
        assert selected == mode
        np.testing.assert_array_equal(got, want)
        rows.append(dict(fmt=fmt, k=p.k, repeat=repeat, mode=mode, bm=bm,
                         words=int(np.count_nonzero(ids >= 0)) * p.n))
    return rows


def interpret(functions, dest):
    from fusion_interpret import cast, ti

    with patch.object(ti.InterpreterBuilder, "cast_impl", cast), np.errstate(all="ignore"):
        scales = scale_offsets(dest)
        linear = row_stability(dest)
        checked = {mode: operands(functions, mode) for mode in variants(False)}
        print("Scale maps and operand domains passed", checked, flush=True)
        rows, full = [], []
        for fmt in ("nvfp4", "mxfp8"):
            for repeat in (1, 8):
                p = Projection(fmt, 1, 2304, 128, repeat)
                for mode, bm in cases(fmt == "nvfp4"):
                    rows.append(fingerprints(functions, p, bm, mode))
                full.extend(dense(functions, fmt, repeat))
                print(fmt, repeat, "fingerprints and full K passed", flush=True)
    return dict(scale_maps=scales, operand_words=checked, fingerprints=rows, dense=full, linear=linear)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compile", "interpret"))
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    if (os.environ.get("TRITON_INTERPRET") != str(int(args.mode == "interpret"))
            or triton.__version__ != "3.9.0" or not __debug__):
        parser.error("Use Triton 3.9.0, assertions and matching TRITON_INTERPRET=0/1")
    args.dest.mkdir(parents=True)
    base = sources()["mini"]
    generated = {mode: generate(base, mode) for mode in variants(False)}
    with tempfile.TemporaryDirectory() as temp:
        funcs = {v: kernel(src, Path(temp) / (v + ".py")) for v, src in generated.items()}
        runner = compile_all if args.mode == "compile" else interpret
        results = runner(funcs, args.dest)
    save(args.dest / "report.json", dict(mode=args.mode, device_execution=False, numpy=np.__version__,
                                         triton=triton.__version__, script_sha256=sha(__file__),
                                         sources={k: digest(v) for k, v in generated.items()}, results=results))


if __name__ == "__main__":
    main()
