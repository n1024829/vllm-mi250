"""Reduced Mini full-attention readout with an independently indexed dense check."""

import argparse
import json

import numpy as np
import torch

STAGES = ("score", "peak", "partial", "mass", "merged", "lse", "gated")
CASES = (
    (1, False, (8,)),
    (2, False, (8, 1)),
    (2, True, (8, 8)),
    (4, False, (8, 8, 8, 8)),
    (4, True, (8, 1, 7, 0)),
)
LOG2E = np.float32(np.log2(np.e))


def bf(x):
    return torch.from_numpy(np.ascontiguousarray(x)).bfloat16().float().numpy()


def inputs(n, shared, lengths):
    rng = np.random.Generator(np.random.PCG64(121900 + n + int(shared) * 10))

    def sample(*shape):
        return bf(rng.standard_normal(shape, dtype=np.float32) * 0.5)

    q, bias, gate, sink = (sample(8 * n, 24, d) for d in (128, 1280, 128, 1))
    kv = sample(n * 6 + 1, 8, 32, 256)
    table = rng.permutation(n * 6).reshape(n, 6).astype(np.int32)
    if shared:
        table[:, :4] = table[0, :4]
    cu = np.cumsum([0, *lengths], dtype=np.int32)
    seq = np.array([(125 if i == 0 else 128 + i) + m for i, m in enumerate(lengths)], np.int32)
    # Poison unowned tail slots and unused query rows. One spare page for remapping.
    for pages, size in zip(table, seq, strict=True):
        kv[pages[4], :, size - 128 :] = np.nan
        kv[pages[5]] = np.nan
    for data in (q, bias, gate, sink):
        data[cu[-1] :] = np.nan
    return q, bias, gate, sink, kv, table, cu, seq


def dot(a, b, width):
    # One controlled reduction tree, regardless of contiguous/transposed layout.
    acc = np.zeros((len(a), b.shape[1]), np.float32)
    for start in range(0, a.shape[1], width):
        part = np.zeros_like(acc)
        for i in range(start, start + width):
            part += a[:, i, None] * b[i, None, :]
        acc += part
    return acc


def replay(data, req, head, *, transposed=False, width=8, wrong_page=False, alternate_sum=False, pv_width=8):
    q, bias, gate, sink, kv, table, cu, seq = data
    start, end = cu[req : req + 2]
    m = end - start
    if m == 0:
        return {}
    rows = np.arange(m * 3)
    if transposed:
        rows = rows.reshape(m, 3).T.flatten()
    token = start + rows // 3
    h = head * 3 + rows % 3
    back = np.argsort(rows)
    pos = seq[req] - m + rows // 3
    origin = ((seq[req] + 127) // 128) * 128 - 1280
    parts = []
    for t in range(3):
        j = np.arange(t * 64, t * 64 + 64)
        ids = table[req, j // 32].copy()
        if wrong_page and t == 0:
            ids[32:] = ids[0]
        cache = kv[ids, head, j % 32]
        k, v = np.split(np.where((j < seq[req])[:, None], cache, 0), 2, axis=1)
        a = q[token, h]
        raw = dot(k, a.T, width).T if transposed else dot(a, k.T, width)
        sheared = bias[token[:, None], h[:, None], j - origin]
        s = raw * np.float32(LOG2E / np.sqrt(128)) + sheared * LOG2E
        s = np.where(j <= pos[:, None], s, -np.inf)
        peak = s.max(axis=1)
        p = np.exp2(s - np.where(np.isfinite(peak), peak, 0)[:, None])
        z = p.reshape(len(p), 4, 16).sum(axis=1).sum(axis=1) if alternate_sum else p.sum(axis=1)
        part = dot(bf(p), v, pv_width) / np.where(z > 0, z, 1)[:, None]
        mass = peak + np.log2(np.where(z > 0, z, 1))
        parts.append(tuple(a[back] for a in (s, peak, part, mass)))
    s, peak, part, mass = (np.stack(values) for values in zip(*parts, strict=True))
    peak_all = mass.max(axis=0)
    w = np.exp2(mass - peak_all)
    merged = (part * w[:, :, None]).sum(axis=0) / w.sum(axis=0)[:, None]
    lse = (peak_all + np.log2(w.sum(axis=0))) * np.float32(np.log(2))

    def sigmoid(x):
        return 1 / (1 + np.exp2(-x * LOG2E))

    g = gate[token, h][back]
    y = bf(merged * sigmoid(g) * sigmoid(lse[:, None] - sink[token, h][back]))
    return dict(zip(STAGES, (s, peak, part, mass, merged, lse, y), strict=True))


def oracle(data, req, head, r):
    """Dense FP64 dot, page concatenation and prefix truncation independent of row mapping."""
    q, bias, _, _, kv, table, cu, seq = data
    start, end = cu[req : req + 2]
    size = int(seq[req])
    cache = np.concatenate([kv[p, head] for p in table[req]])[:size].astype(float)
    keys, values = np.split(cache, 2, axis=1)
    for i in range(end - start):
        live = size - (end - start) + i + 1
        h = slice(3 * head, 3 * head + 3)
        b = 1280 - 128 * ((size + 127) // 128)
        z = q[start + i, h] @ keys[:live].T / np.sqrt(128) + bias[start + i, h, b : b + live]
        got = r["score"][:, 3 * i : 3 * i + 3].transpose(1, 0, 2).reshape(3, -1)
        if not np.isneginf(got[:, live:]).all():
            raise ValueError("causal mask")
        np.testing.assert_allclose(got[:, :live], z * np.log2(np.e), atol=2e-6, rtol=2e-6)
        # Independent real-valued attention. The BF16 probability cast can
        # perturb numerator terms by up to 2^-8 relative to their magnitude.
        p = np.exp(z - z.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        error = abs(r["merged"][3 * i : 3 * i + 3] - p @ values[:live])
        if not np.all(error <= (p @ abs(values[:live])) / 256 + 4e-6):
            raise ValueError("value or normalization")


def differences(a, b):
    if a.keys() != b.keys():
        raise ValueError("missing lane")
    out = {}
    for k in a:
        x, y = a[k], b[k]
        if np.isnan(x).any() or np.isnan(y).any():
            raise ValueError("poison")
        idx = np.argwhere(x != y)
        if len(idx):
            first = tuple(map(int, idx[0]))
            out[k] = dict(count=len(idx), first=first, a=float(x[first]), b=float(y[first]))
    return out


def run():
    totals = dict.fromkeys(STAGES, 0)
    first = {}
    isolated = {kind: dict.fromkeys(STAGES, 0) for kind in ("alternate_sum", "pv_width")}
    count = 0
    for case in CASES:
        data = inputs(*case)
        for req, m in enumerate(case[-1]):
            for h in range(8):
                ref = replay(data, req, h)
                same = replay(data, req, h, transposed=True)
                if differences(ref, same) or bool(ref) != bool(m):
                    raise ValueError("layout")
                if not m:
                    continue
                oracle(data, req, h, ref)
                count += 1
                # Change only score grouping. Keep PV, merge and addressing fixed.
                for stage, item in differences(ref, replay(data, req, h, transposed=True, width=16)).items():
                    totals[stage] += item["count"]
                    first.setdefault(stage, dict(case=case, request=req, kv_head=h, **item))
                for key, value in (("alternate_sum", True), ("pv_width", 16)):
                    alt = replay(data, req, h, transposed=True, **{key: value})
                    for stage, item in differences(ref, alt).items():
                        isolated[key][stage] += item["count"]
    return dict(checked=count, grouping=totals, first=first, isolated=isolated)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    print(json.dumps(run(), allow_nan=False))
