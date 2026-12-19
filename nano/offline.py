"""Compile the live HIP kernel specializations or execute them in Triton's interpreter."""
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton
import triton.language as tl

from cdna2.io import save, sha
from cdna2.mistral5_launch import OPTIONS
from cdna2_nano import ops

PAGES = (16, 64, 1152, 1216, 1280, 1408)


@triton.jit
def _widen(X, Y):
    idx = tl.arange(0, 256)
    tl.store(Y+idx, ops._index_fp16(tl.load(X+idx)))


def compile_cases():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from fusion_compile import inspect
    cases = [(ops.partial_w2, "*bf16 *u8 *u8 *i32 *i32 *i32 *fp32 i32", dict(BM=b))
             for b in (1, 16, 32)]
    for p in PAGES:
        for draft in (True, False):
            cases.append((ops.store_rows, "*u8 *i64 *bf16 *bf16 i32", dict(P=p, DRAFT=draft)))
            cases.append((ops.attend, "*u8 *bf16 *i32 *i32 *i32 *i32 *bf16 i32 i32",
                          dict(P=p, DRAFT=draft, TOP=2048, B=8)))
        for mfma in (False, True):
            cases.append((ops.index_scores, "*u8 *bf16 *bf16 *i32 *i32 *i32 *fp32 i32 i32 i32 i32",
                          ops.index_config(p, mfma)))
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for fn, types, constants in cases:
            name = fn.fn.__name__
            signature = dict(zip((a for a in fn.arg_names if a not in constants), types.split(), strict=True))
            src = ASTSource(fn, signature=signature, constexprs=constants)
            options = ops.index_options(constants.get("MFMA", False))
            obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=options)
            stats = inspect(obj, Path(tmp)/name, name)
            if name == "partial_w2" and constants["BM"] > 1 and "v_mfma_" not in obj.asm["amdgcn"]:
                raise ValueError("Missing MFMA in grouped W2")
            if constants.get("MFMA"):
                if "v_mfma_f32_16x16x16f16" not in obj.asm["amdgcn"]:
                    raise ValueError("Missing FP16 MFMA in index scores")
            print(name, constants, stats["vgpr_count"], stats["scratch_ops"], flush=True)
            if any(stats[k] for k in ("vgpr_spill_count", "sgpr_spill_count",
                                      "private_segment_fixed_size", "scratch_ops")):
                raise ValueError(stats)
            results.append(dict(name=name, constants=constants, options=options, stats=stats))
    return results


def replay(fixtures):
    from fusion_interpret import buf, cast, ti
    from fusion_reference import bf, unpack, nearest
    from prefill_interpret import dot
    from cdna2.reference import e4m3fn

    grid = np.array([e4m3fn(i) for i in range(127)], np.float32)

    def encode(x, index):
        groups = unpack(x).reshape(-1, 128)
        hi = np.maximum(np.abs(groups).max(1), 1.e-10 if index else 0.)
        scales = np.where(hi > 0., np.exp2(np.ceil(np.log2(np.where(hi > 0., hi, 1.)/448.))), 0.)
        values = nearest(groups/np.where(scales > 0., scales, 1.)[:, None], grid)
        codes = (np.searchsorted(grid, np.abs(values)) + 128*np.signbit(values)).astype(np.uint8)
        return codes, scales.astype(np.float32)

    def approx(x, index):
        q, s = encode(x, index)
        return (grid[q & 127]*np.where(q >= 128, -1., 1.)*s[:, None]).reshape(x.shape)

    rng = np.random.default_rng(513)
    reports = []

    def index(cache, meta, iq, w, page, width, mfma, start=0):
        cfg = ops.index_config(page, mfma)
        n = meta[1].a.size
        sentinel = np.full(n*width+32, np.nan, np.float32)
        out = buf(sentinel)
        ops.index_scores[(n, triton.cdiv(width, cfg["B"]))](
            cache, buf(iq, True), buf(w, True), *meta, out, start, cache.a.strides[0],
            meta[0].a.shape[1], width, **cfg, **ops.index_options(mfma))
        assert np.isnan(out.a[n*width:]).all()
        return out.a[:n*width].reshape(n, width)

    with patch.object(ti.InterpreterBuilder, "cast_impl", cast), patch.object(
            ti.InterpreterBuilder, "create_dot", dot):
        widened = buf(np.empty(256, np.float16))
        _widen[(1,)](buf(np.arange(256, dtype=np.uint8)), widened)
        finite = np.r_[widened.a[:127], widened.a[128:255]]
        np.testing.assert_array_equal(finite.view(np.uint16),
                                      np.r_[grid, -grid].astype(np.float16).view(np.uint16))
        # One output tile on a real TP2 geometry. Small integer inputs
        # make the FP32 result exact independent of the reduction tree.
        w = rng.integers(0, 256, (32, 1024), dtype=np.uint8)
        s = rng.integers(125, 130, (32, 64), dtype=np.uint8)
        lut = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
        matrix = lut[np.stack((w & 15, w >> 4), -1).reshape(32, 2048)]
        matrix *= np.exp2(s.astype(np.float32)-127).repeat(32, 1)
        x = rng.integers(-8, 9, (3, 2048)).astype(np.float32)
        for bm in (1, 16, 32):
            y = buf(np.full((3, 768), -100000., np.float32))
            ids = np.zeros(1, np.int32)
            slots = np.full(bm, 3, np.int32)
            if bm > 1:
                slots[:3] = [2, 0, 1]
            ops.partial_w2[(1, 1)](buf(bf(x), True), buf(w), buf(s), buf(slots), buf(ids),
                                   buf(np.array([bm], np.int32)), y, 3, BM=bm, **OPTIONS)
            count, width = (1, 8) if bm == 1 else (3, 32)
            expected = np.full_like(y.a, -100000.)
            expected[:count, :width] = x[:count] @ matrix[:width].T
            np.testing.assert_array_equal(y.a, expected)
            reports.append(dict(partial_w2=bm, checked=count*width))
        for p in PAGES:
            for draft in (False, True):
                n = 19
                raw = lambda shape: bf(rng.standard_normal(shape, dtype=np.float32))
                keys, kv = raw((n, 128)), raw((n, 512))
                keys[1] = kv[1] = 0
                keys[2] = bf([448., -0., -448., 1.0625, 1.1875, -1.5, 0., .001]*16)
                stride = p*(1156 if draft else 660)+32
                data = np.full((5, stride), 233, np.uint8)
                ref = data.copy()
                pages = np.array([[3, 2], [1, 4]], np.int32)
                req = np.array([0, 0, 1, -1], np.int32)
                ends = np.array([5, 17, 1, 0], np.int32)
                slots = np.array([pages[0, i//p]*p+i%p for i in range(17)]+[p, -1], np.int64)
                key_code, key_s = encode(keys, True)
                kv_code, kv_s = encode(kv, False)
                for i, slot in enumerate(slots[:-1]):
                    page, pos = divmod(slot, p)
                    row = ref[page]
                    row[pos*128:pos*128+128] = key_code[i]
                    row[p*128:p*132].view(np.float32)[pos] = key_s[i]
                    val = kv[i].view(np.uint8) if draft else np.concatenate((
                        kv_code[4*i:4*i+4].ravel(), kv_s[4*i:4*i+4].view(np.uint8)))
                    first = p*132+pos*len(val)
                    row[first:first+len(val)] = val
                cache = buf(data)
                ops.store_rows[(n,)](cache, buf(slots), buf(keys, True), buf(kv, True), stride,
                                     P=p, DRAFT=draft, **OPTIONS)
                np.testing.assert_array_equal(cache.a, ref)
                iq, w, q = raw((4, 4, 128)), raw((4, 4)), raw((4, 16, 256))
                meta = (buf(pages), buf(req), buf(ends))
                ids = np.full((4, 2048), -1, np.int32)
                target = np.zeros(q.shape, np.float32)
                scores = np.full((4, 24), -np.inf, np.float32)
                for i, end in enumerate(ends[:3]):
                    s = 17 if i == 2 else 0
                    z = approx(iq[i], True) @ approx(keys[s:s+end], True).T
                    scores[i, :end] = unpack(w[i]) @ np.maximum(z, 0.) / np.sqrt(512.)
                    ids[i, :end] = rng.permutation(end)
                    block = kv[s:s+end]
                    k, v = np.split(unpack(block) if draft else approx(block, False), 2, axis=-1)
                    y = unpack(q[i]) @ k.T / 16.
                    a = np.exp(y-y.max(1, keepdims=True))
                    target[i] = a/a.sum(1, keepdims=True) @ v
                for mfma in (False, True):
                    actual = index(cache, meta, iq, w, p, 24, mfma)
                    np.testing.assert_allclose(actual, scores, atol=2e-6, rtol=1e-5)
                    tail = index(cache, meta, iq, w, p, 16, mfma, start=8)
                    np.testing.assert_array_equal(tail, actual[:, 8:])
                result = buf(np.full(q.shape, 65535, np.uint16), True)
                ops.attend[(4, 16)](cache, buf(q, True), *meta, buf(ids), result, stride, 2,
                                    P=p, DRAFT=draft, TOP=2048, B=8, **OPTIONS)
                np.testing.assert_allclose(unpack(result.a), target, atol=2e-5, rtol=.005)
                reports.append(dict(page=p, draft=draft, bytes=ref.size, scores=scores.size, mfma=True,
                                    output_words=result.a.size))
        for draft in (False, True):
            path = fixtures/("draft.npz" if draft else "target.npz")
            if not fixtures.is_dir():
                continue
            with np.load(path, allow_pickle=False) as f:
                cache = buf(f["cache"])
                meta = (buf(np.array([[0, 1]], np.int32)), buf(np.array([0], np.int32)),
                        buf(np.array([2054], np.int32)))
                report = dict(fixture=sha(path), draft=draft, selected=2048, scores=2054)
                for mfma in (False, True):
                    scores = index(cache, meta, f["iq"], f["weights"], 1280, 2056, mfma)
                    np.testing.assert_allclose(scores, f["scores"], rtol=1.e-4, atol=2.e-5)
                    ids = np.argsort(-scores, kind="stable")[:, :2048].astype(np.int32)
                    np.testing.assert_array_equal(np.sort(ids), np.sort(f["ids"]))
                    result = buf(np.full((1, 16, 256), 65535, np.uint16), True)
                    ops.attend[(1, 16)](cache, buf(f["q"], True), *meta, buf(ids), result,
                                        cache.a.strides[0], 2, P=1280, DRAFT=draft, TOP=2048, B=8, **OPTIONS)
                    ref, actual = unpack(f["expected"]), unpack(result.a)
                    np.testing.assert_allclose(actual, ref, atol=2.e-5, rtol=.009)
                    report["mfma" if mfma else "scalar"] = dict(
                        reordered=int(np.count_nonzero(ids != f["ids"])),
                        maximum_error=float(np.abs(ref-actual).max()))
                reports.append(report)
                print("real projections", "draft" if draft else "target", reports[-1], flush=True)
    return reports


if __name__ == "__main__":
    mode, folder = sys.argv[1:]
    path = Path(folder)/(mode+".json")
    if (not __debug__ or mode not in ("compile", "interpret") or path.exists()
            or os.environ["TRITON_INTERPRET"] != str(int(mode == "interpret"))
            or triton.__version__ != "3.9.0"):
        raise ValueError("Require a fresh report, assertions, pinned Triton and matching interpreter mode")
    results = compile_cases() if mode == "compile" else replay(path.parent.parent/"contexts")
    save(path, dict(mode=mode, triton=triton.__version__, device_execution=False, cases=results,
                    kernels=sha(ops.__file__), script=sha(__file__)))
    print(mode, len(results), "passed")
