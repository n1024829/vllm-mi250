"""CPU Triton replay of prefetch candidates and independent expert/dense references."""

import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton.runtime.interpreter as ti

from cdna2.io import save, sha
from cdna2.linear_timing import shapes
from cdna2.models import checkpoint_check
from fusion_interpret import buf, cast
from fusion_reference import bf, quantize, unpack
from prefill_interpret import aligned, audit, dot, plan, reference, schedules, weights
from scripts.mini_kv_probe import params
from scripts.prefetch_variants import load
from verifier_interpret import dense


def projection(ns, rng, checkpoint, nv, repeat, tokens):
    proj, total = ("w13", 2304) if repeat == 8 else ("w2", 1152)
    tile = 128 if nv else 64
    # Real weights, synthetic activation rows. Alternate output offsets and test the final fragment.
    column = {5: 0, 8: 1152, 10: 2272, 16: 0, 33: 2272, 256: 1152, 512: 0}[tokens]
    raw, scales, peaks, den = weights(checkpoint, nv, proj, column)
    k = total if tokens < 256 else tile * 2
    bank = (
        raw[:, :, : k // (2 if nv else 1)].copy(),
        scales[:, :, : k // (16 if nv else 32)].copy(),
        peaks,
        den,
    )
    # Repeated and rare experts coexist. A final singleton exercises the unpaired fallback.
    ids = np.array(
        [np.roll([0, 1, 4, 7, 12, 17, 44, 127 if j % 37 else 126], j % 8) for j in range(tokens)], np.int32
    )
    route = aligned(ids)
    widths = plan(ns["_pair_plan"], route)
    audit(ids, route, widths)
    if tokens >= 33:
        assert 2 in widths and 1 in widths
    x = bf(rng.standard_normal((ids.size // repeat, k), dtype=np.float32))
    bits, maxima = quantize(unpack(x), nv)
    act = bits.view(np.float16) if nv else bits
    expected = reference(ids, act.astype(np.float32) if nv else unpack(bits), maxima, bank, nv, repeat)
    if not nv:
        maxima = np.zeros(len(act), np.float32)
    modes = ["_single_lut", "_single_lut_next"]
    if nv:
        modes.extend(("_single_int", "_single_int_next"))
    if tokens >= 33:
        modes.extend([key.replace("single", "pair") for key in modes])
    for key in modes:
        out = np.full((ids.size + 1, 32), 0x7FFF, np.uint16)
        ns[key][(len(widths), 1)](
            *([buf(widths)] if key.startswith("_pair") else []),
            buf(act, not nv),
            buf(bank[0]),
            buf(bank[1]),
            buf(maxima),
            buf(peaks),
            buf(den),
            *map(buf, route),
            buf(out, True),
            ids.size,
            K=k,
            N=32,
            REPEAT=repeat,
            NV=nv,
            BM=16,
            BN=32,
            BK=tile,
            LOADER=2,
        )
        np.testing.assert_array_equal(out[:-1], expected, err_msg=key)
        assert (out[-1] == 0x7FFF).all() and not ((expected & 0x7F80) == 0x7F80).any()
    return dict(
        nv=nv,
        projection=proj,
        tokens=tokens,
        column=column,
        k=k,
        kernels=modes,
        words=int(expected.size),
        sha256=hashlib.sha256(expected).hexdigest(),
    )


def reader(ns, rng, length, q, window, splits):
    n = min(length, q - 1)
    blocks = (length + 31) // 32
    tiles = (length + 63) // 64
    pages = rng.permutation(blocks).astype(np.int32)
    query = bf(rng.normal(size=(n, 3, 128)) * 0.125)
    bias = bf(rng.normal(size=(n, 3, 1280)) * 0.1)

    def cache():
        data = np.empty((blocks, 32, 128), dtype=np.uint16)
        for start in range(0, blocks, 256):
            tile = data[start : start + 256]
            tile[:] = bf(rng.normal(size=tile.shape) * 0.35)
        return data

    key, value = cache(), cache()

    def launch(fn):
        out = np.full((tiles + 1, n, 3, 128), np.nan, np.float32)
        mass = np.full((3, tiles + 1, n), -np.inf, np.float32)
        ns[fn][(splits, 1, 1)](
            buf(query, True),
            buf(key, True),
            buf(value, True),
            buf(bias, True),
            buf(out),
            buf(mass),
            buf(pages),
            buf(np.array([length], np.int32)),
            buf(np.array([0, n], np.int32)),
            1.4426950408889634 / 128**0.5,
            splits,
            n,
            384,
            128,
            4096,
            128,
            4096,
            4096,
            128,
            4096,
            3840,
            1280,
            384,
            128,
            (tiles + 1) * n,
            len(pages),
            **dict(params(32, q), WINDOW=window),
        )
        assert np.isnan(out[-1]).all() and np.isneginf(mass[:, -1]).all()
        for i in range(n):
            pos = length - n + i
            count = pos // 64 + 1 - (max(0, pos - window) // 64 if window >= 0 else 0)
            assert np.isfinite(out[:count, i]).all() and np.isnan(out[count:, i]).all()
            assert np.isfinite(mass[:, :count, i]).all() and np.isneginf(mass[:, count:, i]).all()
        return out.tobytes() + mass.tobytes()

    expected = launch("_rel_attention_kernel")
    for keyname in ("_ahead_page", "_ahead_kv"):
        assert launch(keyname) == expected
    if length == 257:
        value.fill(0)
        assert launch("_ahead_kv") != expected
    return dict(length=length, q=q, window=window, splits=splits, sha256=hashlib.sha256(expected).hexdigest())


def run(site, dest, checkpoint):
    assert not checkpoint_check(checkpoint, hash_weights=True)
    dest.mkdir(parents=True)
    ns = load(site, dest)
    rng = np.random.default_rng(12152026)
    result = dict(
        cpu_only=True,
        complete=False,
        generated=sha(dest / "components.py"),
        layouts=schedules(ns["_pair_plan"], rng),
        expert=[],
        dense=[],
        attention=[],
    )
    path = dest / "summary.json"
    save(path, result)
    with patch.object(ti.InterpreterBuilder, "create_dot", dot):
        for tokens in (33, 5, 8, 10, 16, 256, 512):
            for nv in (True, False):
                for repeat in (8, 1):
                    result["expert"].append(projection(ns, rng, checkpoint, nv, repeat, tokens))
                    print("Expert", tokens, nv, repeat, flush=True)
                    save(path, result)
        for tokens in (5, 8, 10, 16):
            for streams, n, k, fp32 in shapes():
                width = min(n, 64 + (n % 64 or 64))
                result["dense"].append(dict(dense(ns, rng, tokens, streams, width, k, fp32), full_n=n))
            print("Dense", tokens, flush=True)
            save(path, result)
    for q in (4, 16):
        for window in (-1, 1023):
            for length in (1, 31, 32, 33, 63, 64, 65, 129, 257, 1025, 4097):
                for splits in (1, 3):
                    result["attention"].append(reader(ns, rng, length, q, window, splits))
            print("Attention", q, window, flush=True)
            save(path, result)
    result["complete"] = True
    save(path, result)


def long_kv(site, dest):
    dest.mkdir(parents=True)
    ns = load(site, dest)
    rng = np.random.default_rng(262144)
    result = dict(cpu_only=True, complete=False, generated=sha(dest / "components.py"), attention=[])
    for length, q, window, splits in ((262143, 16, 1023, 3), (262144, 4, -1, 3)):
        result["attention"].append(reader(ns, rng, length, q, window, splits))
        print("Long attention", length, window, flush=True)
        save(dest / "summary.json", result)
    result["complete"] = True
    save(dest / "summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("site", "dest"):
        p.add_argument(key, type=Path)
    p.add_argument("checkpoint", type=Path, nargs="?")
    p.add_argument("--long-kv", action="store_true")
    args = p.parse_args()
    with (
        patch.object(ti.InterpreterBuilder, "cast_impl", cast),
        np.errstate(invalid="ignore", divide="ignore"),
    ):
        if args.long_kv:
            long_kv(args.site, args.dest)
        elif args.checkpoint:
            run(args.site, args.dest, args.checkpoint)
        else:
            p.error("Provide a checkpoint for expert replay")
