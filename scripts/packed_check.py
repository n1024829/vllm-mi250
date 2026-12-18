"""Offline Triton checks for the shared grouped kernel and local checkpoint samples."""
import argparse
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import triton

from cdna2 import packed, packed_ops
from cdna2.backend import stock_sources
from cdna2.io import read, save, sha
from cdna2.models import checkpoint_check, checkpoint_identity
from cdna2.reference import e2m1, e4m3fn, e8m0
from expert_loader_replay import compile_projection, kernel, samples
from fusion_reference import bf, quantize, unpack


FORMATS = ("nvfp4", "mxfp8", "mxfp4")
SEED = 12152026


def variants(fmt):
    return ("direct", "lookup", "packed") if fmt == "nvfp4" else ("direct", "lookup")


def compile_all():
    results = []
    for fmt in FORMATS:
        shapes = [(3, 45, 80 if fmt == "nvfp4" else 96, 3)]
        if fmt != "mxfp4":
            for e, h in ((128, 2304), (48, 4608)):
                shapes.extend([(e, h, h, 8), (e, h, h//2, 1)])
        if fmt != "nvfp4":
            shapes.extend([(256, 4096, 8192, 8), (256, 8192, 4096, 1)])
        for dims in shapes:
            p = packed.Projection(fmt, *dims)
            for aligned in (True, False):
                schedules = []
                for variant in variants(fmt):
                    params = p.schedule(variant, aligned=aligned)
                    if params in schedules:
                        continue
                    schedules.append(params)
                    row = compile_projection(packed_ops.grouped_mm, params, aligned=aligned)
                    results.append(row)
                    print(fmt, dims, aligned, params["VARIANT"], row["stats"]["vgpr_count"], flush=True)
    return results


def exhaustive(fmt, variant):
    """Read every combination of a packed byte and scale byte before the dot."""
    from fusion_interpret import buf, ti
    n, k = 32, 128
    e = 65536 * (1 if fmt == "mxfp8" else 2) // (n * k)
    p = packed.Projection(fmt, e, n, k, 1)
    params = p.schedule(variant)
    raw = np.tile(np.arange(256, dtype=np.uint8), 256).reshape(p.weight_shape)
    scales = np.repeat(np.arange(256, dtype=np.uint8), 256*p.pack//p.group).reshape(p.scale_shape)
    if p.pack == 2:
        codes = np.stack([raw % 16, raw // 16], axis=-1).reshape(e, n, k)
        q = np.array([e2m1(i) for i in range(16)])[codes]
    else:
        q = np.array([e4m3fn(i) for i in range(256)])[raw]
    nv = fmt == "nvfp4"
    factors = np.array([(e4m3fn if nv else e8m0)(i) for i in range(256)])[scales]
    with np.errstate(over="ignore", invalid="ignore"):
        values = q * factors.repeat(p.group, axis=-1)
        expected = values.astype(np.float16).view(np.uint16) if nv else bf(values)
    blocks = []

    def capture(self, a, b, d, input_precision, max_num_imprecise_acc):
        blocks.append(b.data.T.copy().view(np.uint16))
        return d

    x = buf(np.zeros((e, k), np.float16 if nv else np.uint16), not nv)
    ones = buf(np.ones(e, np.float32))
    route = [buf(np.array(a, np.int32)) for a in packed.align(list(range(e)), 0, e)]
    out = buf(np.zeros((e, n), np.uint16), True)
    with patch.object(ti.InterpreterBuilder, "create_dot", capture):
        packed_ops.grouped_mm[(e, 1)](x, buf(raw), buf(scales), ones, ones, ones, *route, out, e, **params)
    actual = np.stack(blocks).reshape(e, -1, n, params["BK"]).transpose(0, 2, 1, 3).reshape(e, n, k)

    def nan(bits):
        return np.isnan(bits.view(np.float16) if nv else unpack(bits))

    np.testing.assert_array_equal(nan(expected), nan(actual))
    ok = ~nan(expected)
    np.testing.assert_array_equal(expected[ok], actual[ok])
    return dict(fmt=fmt, variant=variant, words=expected.size, nan=int((~ok).sum()))


def oracle(p, ids, a, peak, bank):
    """Independent gather by original slot. Use a defined FP32 sum order."""
    w, s, weight_max, den = bank
    result = np.zeros((ids.size, p.n), np.float32)
    nv = p.fmt == "nvfp4"
    table = np.array([e4m3fn(i) for i in range(256)], np.float32)
    fp4 = np.array([e2m1(i) for i in range(16)], np.float32)
    for e in np.unique(ids):
        if e < 0:
            continue
        take = np.flatnonzero(ids == e)
        if p.pack == 2:
            codes = np.stack([w[e] % 16, w[e] // 16], axis=-1).reshape(p.n, p.k)
            values = fp4[codes]
        else:
            values = table[w[e]]
        scale = table[s[e]] if nv else np.exp2(s[e].astype(np.float32) - 127)
        matrix = values * scale.repeat(p.group, axis=-1)
        matrix = matrix.astype(np.float16).astype(np.float32) if nv else unpack(bf(matrix))
        for start in range(0, len(take), 16):
            slots = take[start:start+16]
            src = slots // p.repeat
            products = a[src, None, :] * matrix[None, :, :]
            sums = np.add.accumulate(products, axis=-1, dtype=np.float32)[:, :, -1]
            if nv:
                outer = peak[src] * weight_max[e] * (np.float32(1) / (np.float32(1536) * den[0]))
                sums *= outer[:, None]
            result[slots] = sums
    assert np.isfinite(result).all()
    return bf(result)


def check_case(rng, quantizer, p, ids, bank, *, misalign=False, schedules=None, mx_activations=False):
    from fusion_interpret import buf
    nv = p.fmt == "nvfp4"
    x = bf(rng.standard_normal((ids.size // p.repeat, p.k), dtype=np.float32))
    if quantizer is None or (p.fmt == "mxfp4" and not mx_activations):
        act, peak = x, None
    else:
        expected, maximum = quantize(unpack(x), nv)
        act = np.empty_like(x, np.float16 if nv else np.uint16)
        peak = np.zeros(len(x), np.float32)
        quantizer[(len(x),)](buf(x, True), buf(act, not nv), buf(peak),
                             K=p.k, B=1 << (p.k - 1).bit_length(), NV=nv)
        np.testing.assert_array_equal(expected, act.view(np.uint16))
        if nv:
            np.testing.assert_array_equal(maximum, peak)
    target = oracle(p, ids, act.astype(np.float32) if nv else unpack(act), peak, bank)
    w, s, weight_max, den = bank
    if misalign:
        def offset(x):
            view = np.empty(x.size + 1, x.dtype)[1:].reshape(x.shape)
            view[:] = x
            assert view.ctypes.data % 16
            return view
        act, w, s = map(offset, (act, w, s))
    slots, owners, end = packed.align(ids.tolist(), 0, p.experts)
    # Unmapped block before the boundary, then valid-looking stale data after it.
    owners.extend([-1, 0])
    slots.extend([0] * 32)
    end[0] += 16
    route = [buf(np.array(a, np.int32)) for a in (slots, owners, end)]
    factors = (buf(peak), buf(weight_max), buf(den)) if nv else (None, None, None)
    tested = []
    for variant in schedules or variants(p.fmt):
        params = p.schedule(variant, aligned=not misalign)
        if params["VARIANT"] in tested:
            continue
        out = np.full((ids.size + 1, p.n), 0x7fc0, np.uint16)
        grid = (len(owners), (p.n + 31) // 32)
        packed_ops.grouped_mm[grid](buf(act, not nv), buf(w), buf(s), *factors, *route, buf(out, True),
                                   ids.size, **params)
        np.testing.assert_array_equal(out[:-1][ids >= 0], target[ids >= 0])
        assert (out[-1] == 0x7fc0).all() and (out[:-1][ids < 0] == 0x7fc0).all()
        tested.append(params["VARIANT"])
    return dict(**vars(p), variants=tested, misaligned=misalign, slots=int(ids.size),
                checked=int((ids >= 0).sum()) * p.n)


def synthetic(rng, quantizer):
    cases = []
    for fmt in FORMATS:
        for n, k, repeat, tokens in ((32, 128, 8, 1), (64, 128, 1, 17), (32, 256, 8, 16),
                                     (45, 80 if fmt == "nvfp4" else 96, 3, 9), (32, 128, 1, 33)):
            p = packed.Projection(fmt, 4, n, k, repeat)
            w = rng.integers(0, 256, p.weight_shape, dtype=np.uint8)
            if p.pack == 1:
                w[(w & 127) == 127] = 0
            scale = rng.integers(36, 70, p.scale_shape, dtype=np.uint8) if fmt == "nvfp4" else (
                rng.integers(121, 131, p.scale_shape, dtype=np.uint8))
            bank = w, scale, np.arange(1, 5, dtype=np.float32), np.array([2.75], np.float32)
            ids = rng.integers(-1, p.experts, tokens * 8, dtype=np.int32)
            ids[:tokens] = 3
            if tokens == 33:
                ids.fill(-1)
            cases.append(check_case(rng, quantizer, p, ids, bank))
            if tokens in (9, 17):
                cases.append(check_case(rng, quantizer, p, ids, bank, misalign=True))
    return cases


def official(rng, quantizer, directory):
    """Use dense inputs, real NV outer factors and all complete expert-zero rows."""
    cases = []
    verified = samples(directory, False)
    manifest = read(directory/"samples.json")
    metadata = {t["tensor"]: t for source in manifest["sources"] for t in source["tensors"]}

    def first_float(key):
        checksum = metadata[key]["sha256"]
        path = directory/(checksum + ".bin")
        if sha(path) != checksum:
            raise ValueError("Changed outer scale")
        return np.fromfile(path, dtype="<f4", count=1)

    for row in verified:
        count, fmt = row["rows"], row["format"]
        p = packed.Projection(fmt, 1, ((count+31)//32)*32, row["columns"], row["repeat"])
        w, s = np.zeros(p.weight_shape, np.uint8), np.zeros(p.scale_shape, np.uint8)
        w[0, :count] = np.frombuffer(row["packed"], np.uint8).reshape(count, -1)
        s[0, :count] = np.frombuffer(row["scales"], np.uint8).reshape(count, -1)
        wm = den = None
        if fmt == "nvfp4":
            wm = first_float(row["tensor"] + "_amax")
            den = first_float(row["tensor"] + "_outer_scale_denominator")
            assert float(wm[0]) / float(den[0]) == row["outer"]
        ids = np.full(16, -1, np.int32)
        ids[[1, 13]] = 0
        result = check_case(rng, quantizer, p, ids, (w, s, wm, den))
        cases.append(dict(result, tensor=row["tensor"], real_rows=count, outer=row["outer"]))
        print(row["tensor"], "dense passed", flush=True)
    return cases


def large_offset():
    """Exercise the last expert in an actual 4 GiB stride space on a 64-bit host.

    Anonymous zero pages keep resident use small. Only one output tile is touched.
    """
    import mmap
    from fusion_interpret import buf
    p = packed.Projection("mxfp4", 256, 8192, 4096, 1)
    nbytes = int(np.prod(p.weight_shape))
    assert nbytes == 1 << 32
    storage = mmap.mmap(-1, nbytes)
    w = np.ndarray(p.weight_shape, np.uint8, buffer=storage)
    s = np.zeros(p.scale_shape, np.uint8)
    w[-1, :32, -1] = 0xa0
    s[-1, :32, -1] = 127
    x = np.zeros((1, p.k), np.uint16)
    x[0, -1] = 0x3f80
    route = [buf(np.array(v, np.int32)) for v in packed.align([255], 0, 256)]
    for variant in variants(p.fmt):
        out = np.full((1, p.n), 0x7fc0, np.uint16)
        packed_ops.grouped_mm[(1, 1)](buf(x, True), buf(w), buf(s), None, None, None, *route, buf(out, True),
                                     1, **p.schedule(variant))
        assert (out[0, :32] == 0xbf80).all() and (out[0, 32:] == 0x7fc0).all()
    return dict(expert=255, bytes=nbytes, last_read=nbytes - (p.n - 32)*(p.k//2) - 1)


def mini(rng, quantizer, checkpoint):
    from prefill_interpret import weights
    if errors := checkpoint_check(checkpoint, hash_weights=True):
        raise ValueError(errors)
    identity = checkpoint_identity(checkpoint)
    cases = []
    for fmt in ("nvfp4", "mxfp8"):
        for repeat, name, k in ((8, "w13", 2304), (1, "w2", 1152)):
            for tokens, col in ((1, 0), (8, 1152), (16, 2272)):
                p = packed.Projection(fmt, 128, 32, k, repeat)
                bank = weights(checkpoint, fmt == "nvfp4", name, col)
                ids = np.stack([np.roll([0, 1, 47, 63, 64, 95, 96, 127], i) for i in range(tokens)])
                cases.append(dict(column=col, **check_case(rng, quantizer, p, ids.flatten(), bank)))
                print(fmt, name, tokens, col, "passed", flush=True)
    if checkpoint_identity(checkpoint) != identity:
        raise ValueError("Mini checkpoint changed during the replay")
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compile", "interpret"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--mini", type=Path)
    parser.add_argument("--samples", type=Path)
    args = parser.parse_args()
    if not __debug__ or args.output.exists() or triton.__version__ != "3.9.0":
        parser.error("Use Triton 3.9.0, enabled assertions and a fresh report path")
    if os.environ.get("TRITON_INTERPRET") != ("1" if args.mode == "interpret" else "0"):
        parser.error("Set TRITON_INTERPRET=1 to interpret or 0 to compile")
    report = dict(mode=args.mode, triton=triton.__version__, numpy=np.__version__, seed=SEED,
                  device_execution=False, sources={Path(m.__file__).name: sha(m.__file__) for m in (packed, packed_ops)})
    report["sources"][Path(__file__).name] = sha(__file__)
    if args.mode == "compile":
        if args.mini or args.samples:
            parser.error("--mini and --samples are for the interpreter only")
        report["kernels"] = compile_all()
        counters = ("vgpr_spill_count", "sgpr_spill_count", "scratch_ops", "private_segment_fixed_size")
        report["spill_cases"] = [i for i, row in enumerate(report["kernels"])
                                 if any(row["stats"][field] for field in counters)]
    else:
        from fusion_interpret import cast, ti
        from prefill_interpret import dot
        rng = np.random.default_rng(SEED)
        with (tempfile.TemporaryDirectory() as temp, patch.object(ti.InterpreterBuilder, "cast_impl", cast),
              patch.object(ti.InterpreterBuilder, "create_dot", dot), np.errstate(all="ignore")):
            quantizer = kernel(stock_sources()["ops/cdna2.py"], Path(temp)/"quantizer.py", "_quantize_rows")
            report["exhaustive"] = [exhaustive(fmt, v) for fmt in FORMATS for v in variants(fmt)]
            print("Exhaustive operand checks passed", flush=True)
            report["synthetic"] = synthetic(rng, quantizer)
            report["offset"] = large_offset()
            print("Dense synthetic cases passed", flush=True)
            if args.samples:
                report["manifest_sha256"] = sha(args.samples / "samples.json")
                report["samples"] = official(rng, quantizer, args.samples)
            if args.mini:
                report["mini"] = mini(rng, quantizer, args.mini)
    save(args.output, report)
    if report.get("spill_cases"):
        raise ValueError(f"Inspect register spills or scratch use in {args.output}")


if __name__ == "__main__":
    main()
