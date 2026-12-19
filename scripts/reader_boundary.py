"""Analytical check of shared or independent 256K histories on one of 128 splits."""
import argparse
from importlib import import_module
from pathlib import Path

import numpy as np

from cdna2.io import read, save, sha
from cdna2.runtime import verified_site
from dspark_interpret import Buffer
from reader_offline import ADJACENT, ARMS, load, params, query_tile


def run(root, n):
    # Use the bounded split count for all fixtures. Visit every 128th
    # logical tile, including the first and the first private tile.
    p = import_module("parity-interpret")
    assert n in (1, 2, 4)
    nt, h, d, tiles = n*8, 3, 128, 4109
    # Two independent histories model one MI250 replica. The older C4 case
    # shares the prefix. Keep the private continuation distinct in both.
    owners = n if n == 2 else 1
    pages, prefix = 8217, 8192*owners
    total = prefix+2*n
    table = np.zeros((n, pages), np.int32)
    table[:, :8192] = np.arange(prefix)[::-1].reshape(owners, 8192)
    table[:, 8192:8194] = np.arange(prefix, total).reshape(n, 2)
    # Zero dot products yield a uniform distribution over each causal tile.
    # Physical page values differ across private branches and adjacent pages.
    values = (np.arange(total) % 13 + 1).astype(np.float32)
    values[prefix:] = 20+np.arange(2*n)
    k = Buffer(np.zeros((total, 32, d), np.uint16))
    k.dtype = "bfloat16"
    v = Buffer(np.broadcast_to(p.bf(values).a[:, None, None], k.a.shape).copy())
    v.dtype = "bfloat16"
    q, bias = p.bf(np.zeros((nt, h, d))), p.bf(np.zeros((nt, h, 1280)))
    # Use unequal, unaligned suffix lengths for the two independent chats.
    tail = np.array([42, 40]) if n == 2 else np.full(n, 32)
    cu, lengths = p.buf(np.arange(n+1)*8), p.buf(262144+tail+8)
    expected = np.zeros((33, nt), np.float32)
    for j in range(32):
        expected[j] = np.repeat(values[table[:, j*256:j*256+2]].mean(axis=1), 8)
    if n == 2:
        assert np.all(expected[:-1, 0] != expected[:-1, 8])
    for j in range(nt):
        a, b = values[table[j//8, 8192:8194]]
        m = tail[j//8]-32+j%8+1
        expected[-1, j] = (32*a+m*b)/(32+m)
    assert len(set(expected[-1, ::8])) == n
    indices = np.arange(0, 4097, 128)
    counts = np.full((33, nt), 64.)
    counts[-1] = np.repeat(tail, 8)+1+np.arange(nt)%8
    with p.shim:
        for arm in ARMS:
            reader = load(root, arm)["_reader_"+arm]
            parts = Buffer(np.full((tiles, nt, h, d), np.nan, np.float32))
            mass = Buffer(np.full((h, tiles, nt), -np.inf, np.float32))
            grid = (n, 1, 1) if arm in ADJACENT else (1, 1, n)
            reader[grid](q, k, v, bias, parts, mass, p.buf(table), lengths, cu, 1.4426950408889634/d**.5,
                         128, nt, h*d, d, *([32*d, d, d]*2), h*1280, 1280, h*d, d,
                         tiles*nt, pages, **params(32, query_tile(arm)))
            assert np.isfinite(mass.a).sum() == 33*nt*h
            assert np.isfinite(parts.a).sum() == 33*nt*h*d
            np.testing.assert_allclose(parts.a[indices], np.broadcast_to(expected[:, :, None, None],
                                       (33, nt, h, d)), rtol=1.e-6)
            np.testing.assert_allclose(mass.a[:, indices], np.broadcast_to(np.log2(counts), (h, 33, nt)),
                                       rtol=1.e-6)
            print(arm, n, flush=True)
    return dict(clients=n, shared_pages=0 if n == 2 else 8192, suffixes=tail.tolist(),
                visited_tiles=33, checked_output_words=33*nt*h*d*len(ARMS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sites", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not __debug__ or args.out.exists():
        raise ValueError("Expected assertions and fresh output")
    sites = {arm: verified_site(args.sites/arm/"site") for arm in ARMS}
    assert sites == read(args.sites/"plan.json")["sites"]
    save(args.out, dict(sites=sites, source=sha(__file__), device_execution=False,
                        results=[run(args.sites, n) for n in (1, 2, 4)]))
