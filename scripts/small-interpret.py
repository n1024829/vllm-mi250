"""CPU interpreter check of actual TP8 attention indexing, with synthetic FP32 inputs."""
import argparse
import importlib
import math
import os
from pathlib import Path

import numpy as np

from cdna2.io import save
from dspark_interpret import Buffer


def run(env, local):
    # A long request mixed with one straddling the local window boundary.
    # Give both disjoint scrambled physical pages. Block 0 is the null block.
    page, width, heads, extent = 256, 128, 6, 1280
    lengths = np.array([270336, 1025], dtype=np.int32)
    offsets = np.array([0, 1, 2], dtype=np.int32)
    groups = [math.ceil(int(n)/page) for n in lengths]
    pages = np.random.default_rng(610).permutation(sum(groups))+1
    table = np.zeros((2, max(groups)), dtype=np.int32)
    keys = np.zeros((len(pages)+1, page, width), dtype=np.float32)
    values = np.zeros_like(keys)
    values[0] = 999.
    query = np.zeros((2, heads, width), dtype=np.float32)
    query[:, :, 0] = np.linspace(0.5, 1, heads)
    gate = np.zeros_like(query)
    sinks = np.zeros((2, heads), dtype=np.float32)
    bias = np.zeros((2, heads, extent), dtype=np.float32)
    ref = np.zeros_like(query)
    for user, length in enumerate(lengths.tolist()):
        pos = np.arange(length)
        first = max(0, length-1024) if local else 0
        physical = pages[sum(groups[:user]):sum(groups[:user+1])]
        table[user, first//page:len(physical)] = physical[first//page:]
        block, offset = physical[pos//page], pos % page
        k = ((pos % 23)-11).astype(np.float32)/32
        k[[0, length//2, -1]] = [13, 12, 10]
        v = np.stack([pos/length, np.cos(pos), pos % 7, np.full(length, user+1)], axis=1)
        keys[block, offset, 0] = k
        values[block, offset, :4] = v
        # A nonzero relative bias at the diagonal catches a shifted row.
        diagonal = length - 1 + extent - math.ceil(length/128)*128
        bias[user, :, diagonal] = 1.5
        for h in range(heads):
            logits = query[user, h, 0] * k[first:].astype(np.float64)
            logits[-1] += 1.5
            weights = np.exp(logits)
            ref[user, h, :4] = 0.5 * (weights @ v[first:]) / (1 + weights.sum())

    splits = 17 if local else 104
    parts = np.full((splits, 2, heads, width), np.nan, np.float32)
    lse = np.full((heads, splits*2), np.nan, np.float32)
    result = np.full_like(query, np.nan)
    env["_rel_attention_kernel"][(splits, 1, 2)](
        *map(Buffer, (query, keys, values, bias, parts, lse, table, lengths, offsets)),
        math.log2(math.e), splits, 2, heads*width, width, page*width, width, width,
        page*width, width, width, heads*extent, extent, heads*width, width, splits*2,
        table.shape[1], GROUP=heads, D=width, PAGE=page, E_PAD=extent,
        WINDOW=1023 if local else -1, DRAFT=False, SPLIT=True, BLOCK_Q=2, BLOCK_H=8, BLOCK_N=64)
    env["_split_combine_kernel"][(2, heads)](
        *map(Buffer, (parts, lse, gate, sinks, result, offsets)),
        2, splits, 2, splits*2, heads*width, heads, H=heads, D=width, GATED=True, BLOCK_S=64)
    np.testing.assert_allclose(result, ref, atol=2e-5, rtol=2e-5, equal_nan=False)
    return dict(local=local, lengths=lengths.tolist(), splits=splits,
                max_abs=float(np.abs(result-ref).max()), elements=result.size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or os.environ.get("TRITON_INTERPRET") != "1":
        parser.error("Require TRITON_INTERPRET=1 and fresh output")
    build, ns = importlib.import_module("small-compile").sources(args.site)
    checks = [run(ns, local) for local in (True, False)]
    print(checks)
    save(args.output, dict(build=build, device_execution=False, dtype="float32", cases=checks))
