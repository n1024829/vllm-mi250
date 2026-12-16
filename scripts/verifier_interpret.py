"""Exercise the actual verifier kernels with CPU Triton and independent scalar references."""
import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton.runtime.interpreter as ti

from cdna2.io import save
from cdna2.models import checkpoint_check, checkpoint_identity
from cdna2.reference import e2m1, e4m3fn
from cdna2.verifier import PATTERNS, SEED, audit, kernels, routes
from fusion_interpret import buf, cast
from fusion_reference import bf, quantize, unpack
from prefill_interpret import aligned, dot, reference, weights


def plan(ns, ids):
    r = ids.size
    slots = np.zeros(16 * r, np.int32)
    owners = np.full(r, 127, np.int32)
    end = np.array([-1], np.int32)
    ns["_verify_plan"][(r,)](buf(ids), buf(slots), buf(owners), buf(end), R=r)
    stats = audit(ids.tolist(), slots.tolist(), owners.tolist(), int(end[0]))
    return (slots, owners, end), stats


def exhaustive(ns):
    # Every possible packed byte paired with every possible scale byte,
    # recorded just before the matrix instruction in both real kernels.
    raw = np.tile(np.arange(256, dtype=np.uint8), 256).reshape(32, 32, 64)
    scales = np.repeat(np.arange(256, dtype=np.uint8), 32).reshape(32, 32, 8)
    codes = np.stack((raw % 16, raw // 16), -1).reshape(32, 32, 128)
    q = np.array([e2m1(i) for i in range(16)])[codes]
    s = np.array([e4m3fn(i) for i in range(256)])[scales]
    expected = (q * s.repeat(16, axis=-1)).astype(np.float16)
    scratch = np.zeros((32, 32), np.uint16)
    ones = buf(np.ones(32, np.float32))
    route = aligned(np.arange(32, dtype=np.int32))
    words = []
    for name in ("_grouped_mm", "_packed_mm"):
        fragments = []

        def record(self, a, b, d, input_precision, max_num_imprecise_acc):
            fragments.append(b.data.T.copy())
            return d

        with patch.object(ti.InterpreterBuilder, "create_dot", record):
            ns[name][(32, 1)](buf(np.ones((32, 128), np.float16)), buf(raw), buf(scales),
                              ones, ones, ones, *map(buf, route), buf(scratch, True), 32,
                              K=128, N=32, REPEAT=1, NV=True, BM=16, BN=32, BK=128, LOADER=2)
        actual = np.stack(fragments)
        np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
        valid = np.isfinite(expected)
        np.testing.assert_array_equal(actual[valid].view("u2"), expected[valid].view("u2"))
        words.append(actual.view("u2"))
    np.testing.assert_array_equal(*words)
    return int(expected.size)


def projection(ns, rng, checkpoint, tokens, pattern, nv, repeat, column):
    ids = np.array(routes(tokens, pattern), np.int32)
    route, stats = plan(ns, ids)
    proj, k = ("w13", 2304) if repeat == 8 else ("w2", 1152)
    bank = weights(checkpoint, nv, proj, column)
    w, scales, peaks, denominator = bank
    x = unpack(bf(rng.standard_normal((ids.size // repeat, k), dtype=np.float32)))
    bits, maxima = quantize(x, nv)
    act = bits.view(np.float16) if nv else bits
    if not nv:
        maxima = np.zeros(len(act), np.float32)
    expected = reference(ids, act.astype(np.float32) if nv else unpack(bits), maxima, bank, nv, repeat)
    assert np.isfinite(unpack(expected)).all()
    native = aligned(ids)
    bk = 128 if nv else 64
    variants = [("_grouped_mm", native, bk), ("_grouped_mm", route, bk), ("_thin_mm", route, bk)]
    if nv:
        variants.extend([("_packed_mm", native, bk), ("_thin_mm", route, 64)])
    for name, layout, block in variants:
        out = np.full((ids.size + 1, 32), 0x7fff, np.uint16)
        ns[name][(ids.size, 1)](
            buf(act, not nv), buf(w), buf(scales), buf(maxima), buf(peaks), buf(denominator),
            *map(buf, layout), buf(out, True), ids.size, K=k, N=32, REPEAT=repeat, NV=nv,
            BM=16, BN=32, BK=block, LOADER=2)
        np.testing.assert_array_equal(out[:-1], expected)
        assert np.all(out[-1] == 0x7fff)
    return dict(**stats, pattern=pattern, column=column, projection=proj, nv=nv,
                words=int(expected.size), arms=len(variants))


def dense(ns, rng, tokens, streams, n, k, fp32):
    # Preserve K, partial boundaries and row/column masks with short output tiles.
    shape = (streams,) if streams else ()
    x = bf(rng.standard_normal((*shape, tokens, k)))
    w = bf(rng.standard_normal((*shape, n, k)))
    groups = 1 if streams else (k + 1023) // 1024
    product = unpack(x)[..., :, None, :] * unpack(w)[..., None, :, :]
    partials = np.stack([np.add.accumulate(part, axis=-1, dtype=np.float32)[..., -1]
                         for part in np.split(product, [1024*i for i in range(1, groups)], axis=-1)])
    expected = np.add.accumulate(partials, axis=0, dtype=np.float32)[-1]
    if not fp32:
        expected = bf(expected)
    for bn in (16, 32, 64):
        blocks = (n + bn - 1) // bn
        for split in ((False,) if streams else (True, False)):
            out = np.full_like(expected, np.nan if fp32 else 0x7fff)
            if streams:
                ns["_grouped_linear_kernel"][(streams, 1, blocks)](
                    buf(x, True), buf(w, True), buf(out, not fp32), tokens,
                    N=n, K=k, BM=16, BN=bn, BK=64)
            else:
                temp = np.full_like(partials, np.nan) if split else out
                ns["_k_group_kernel"][(blocks, 1, groups if split else 1)](
                    buf(x, True), buf(w, True), buf(temp, not (split or fp32)), tokens,
                    N=n, K=k, BM=16, BN=bn, SPLIT=split)
                if split:
                    np.testing.assert_array_equal(temp.view("u4"), partials.view("u4"))
                    ns["_k_group_sum_kernel"][((tokens*n+1023)//1024,)](
                        buf(temp), buf(out, not fp32), tokens*n, GROUPS=groups, BLOCK=1024)
            np.testing.assert_array_equal(out.view("u2"), expected.view("u2"))
    return dict(tokens=tokens, streams=streams, n=n, k=k, fp32=fp32, elements=int(expected.size))


def run(site, checkpoint, dest, rotation=False):
    dest.mkdir(parents=True)
    ns = kernels(site, dest)
    report = dict(device_execution=False, seed=SEED, layouts=[], projections=[], linear=[])
    rng = np.random.default_rng(SEED)
    if rotation:
        from cdna2.linear_rotation import WIDTHS
        from cdna2.linear_timing import shapes
        with patch.object(ti.InterpreterBuilder, "create_dot", dot):
            for tokens in WIDTHS:
                for s, n, k, fp in shapes():
                    # Keep the full reduction, the last tile's mask and output precision.
                    cols = min(n, 64 + (n % 64 or 64))
                    report["linear"].append(dict(dense(ns, rng, tokens, s, cols, k, fp), full_n=n))
                print(tokens, "passed", flush=True)
        save(dest / "summary.json", report)
        return
    for tokens in (8, 16):
        for pattern in PATTERNS:
            ids = np.array(routes(tokens, pattern), np.int32)
            _, stats = plan(ns, ids)
            report["layouts"].append(dict(pattern=pattern, **stats))
    report["decoded_words"] = exhaustive(ns)
    print("Planner and exhaustive unpacking passed", flush=True)
    cases = [(0, 88, 2304, False), (0, 128, 2304, True), (0, 72, 3072, False),
             (1, 64, 4608, False), (3, 64, 4608, False), (1, 72, 64, True), (3, 72, 64, True)]
    with patch.object(ti.InterpreterBuilder, "create_dot", dot):
        for tokens in (8, 16):
            for case in cases:
                report["linear"].append(dense(ns, rng, tokens, *case))
        print("Linear projections passed", flush=True)
        if errors := checkpoint_check(checkpoint):
            raise ValueError(errors)
        identity = checkpoint_identity(checkpoint)
        for tokens in (8, 16):
            for nv in (True, False):
                for repeat in (8, 1):
                    for pattern, column in (("uniform", 0), ("skew", 1152), ("pair", 2272)):
                        item = projection(ns, rng, checkpoint, tokens, pattern, nv, repeat, column)
                        report["projections"].append(item)
                    print(tokens, nv, repeat, "passed", flush=True)
    if checkpoint_check(checkpoint, hash_weights=True) or checkpoint_identity(checkpoint) != identity:
        raise ValueError("Changed or unverified Mini checkpoint")
    report["checkpoint_verified"] = True
    save(dest / "summary.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rotation", action="store_true", help="Only replay projection tiles, no weights needed")
    for name in ("site", "checkpoint", "dest"):
        parser.add_argument(name, type=Path)
    with patch.object(ti.InterpreterBuilder, "cast_impl", cast), np.errstate(invalid="ignore", divide="ignore"):
        run(**vars(parser.parse_args()))
