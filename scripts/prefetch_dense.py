"""Replay the prefill dense tile at full M and K with a bounded CPU oracle."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton.runtime.interpreter as ti

from cdna2.io import save, sha
from cdna2.linear_timing import shapes
from fusion_interpret import buf, cast
from fusion_reference import bf, unpack
from prefill_interpret import dot
from scripts.prefetch_compile import dense_shape
from scripts.prefetch_variants import load


def check(ns, rng, tokens, streams, full_n, k, fp32):
    bm, bn, warps, split = dense_shape(tokens, streams, full_n)
    n = min(full_n, bn + (full_n % bn))
    groups = (k + 1023) // 1024 if split else 1
    x = bf(rng.standard_normal((streams or 1, tokens, k), dtype=np.float32))
    w = bf(rng.standard_normal((streams or 1, n, k), dtype=np.float32))
    expected = np.empty((groups, streams or 1, tokens, n), np.float32)
    # Small slabs keep the independent increasing-K oracle below 32 MiB per temporary.
    for s in range(streams or 1):
        for g in range(groups):
            span = slice(g * 1024, (g + 1) * 1024) if split else slice(None)
            weight = unpack(w[s, :, span])
            for start in range(0, tokens, 8):
                rows = slice(start, start + 8)
                products = unpack(x[s, rows, span])[:, None, :] * weight[None, :, :]
                np.add.accumulate(products, axis=-1, dtype=np.float32, out=products)
                expected[g, s, rows] = products[:, :, -1]
    final = np.add.accumulate(expected, axis=0, dtype=np.float32)[-1]
    if not fp32:
        final = bf(final)
    out = np.full_like(final, np.nan if fp32 else 0x7FFF)
    blocks = (n + bn - 1) // bn
    if streams:
        ns["_grouped_linear_kernel"][(streams, tokens // bm, blocks)](
            buf(x, True), buf(w, True), buf(out, not fp32), tokens, N=n, K=k, BM=bm, BN=bn, BK=64
        )
    else:
        partials = np.full_like(expected, np.nan)
        ns["_k_group_kernel"][(blocks, tokens // bm, groups)](
            buf(x, True), buf(w, True), buf(partials), tokens, N=n, K=k, BM=bm, BN=bn, SPLIT=True
        )
        np.testing.assert_array_equal(partials.view("u4"), expected.view("u4"))
        ns["_k_group_sum_kernel"][((tokens * n + 1023) // 1024,)](
            buf(partials), buf(out, not fp32), tokens * n, GROUPS=groups, BLOCK=1024
        )
    np.testing.assert_array_equal(out.view("u2"), final.view("u2"))
    return dict(
        tokens=tokens,
        streams=streams,
        full_n=full_n,
        n=n,
        k=k,
        bm=bm,
        bn=bn,
        warps=warps,
        fp32=fp32,
        elements=int(final.size),
    )


def run(site, dest):
    dest.mkdir(parents=True)
    ns = load(site, dest)
    rng = np.random.default_rng(12152026)
    result = dict(cpu_only=True, complete=False, generated=sha(dest / "components.py"), dense=[])
    for tokens in (512, 256):
        for shape in shapes():
            result["dense"].append(check(ns, rng, tokens, *shape))
            print(tokens, shape, flush=True)
            save(dest / "summary.json", result)
    result["complete"] = True
    save(dest / "summary.json", result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("site", "dest"):
        cli.add_argument(key, type=Path)
    with (
        patch.object(ti.InterpreterBuilder, "cast_impl", cast),
        patch.object(ti.InterpreterBuilder, "create_dot", dot),
    ):
        run(**vars(cli.parse_args()))
