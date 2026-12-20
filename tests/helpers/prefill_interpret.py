"""CPU-only interpreter and independent row, weight and reduction oracles."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import struct
from unittest.mock import patch

import numpy as np
import triton.language as tl
import triton.runtime.interpreter as ti

from cdna2.io import save
from cdna2.models import checkpoint_check
from cdna2.reference import e2m1, e4m3fn
from fusion_interpret import buf, cast
from fusion_reference import bf, unpack, quantize
from prefill_compile import kernels, verify


def aligned(ids):
    """Simulate the native 16-row layout, including adversarial stale allocation tails."""
    r = ids.size
    owners, slots = [], []
    for e in np.unique(ids):
        indices = np.flatnonzero(ids.ravel() == e)
        tiles = (len(indices) + 15) // 16
        owners.extend([int(e)] * tiles)
        slots.extend(indices.tolist() + [r] * (16 * tiles - len(indices)))
    end = len(slots)
    size = min(r, 128)
    limit = max(len(owners), size + (r - size) // 16)
    pad = limit - len(owners)
    # Same last expert and valid-looking output ID after the live boundary.
    return (np.array(slots + [0] * (16 * pad), np.int32),
            np.array(owners + [owners[-1]] * pad, np.int32), np.array([end], np.int32))


def plan(kernel, route):
    _, experts, padded = route
    widths = np.full(len(experts), -9, np.int32)
    kernel[(1,)](buf(experts), buf(padded), buf(widths), Blocks=len(experts))
    return widths


def audit(ids, route, widths):
    slots, experts, end = route
    seen = Counter()
    for block, width in enumerate(widths.tolist()):
        assert width in (0, 1, 2)
        for tile in range(block, block + width):
            assert tile * 16 < end[0] and experts[tile] == experts[block]
            for r in slots[tile * 16:tile * 16 + 16].tolist():
                if r != ids.size:
                    assert 0 <= r < ids.size and ids[r // 8, r % 8] == experts[block]
                    seen[r] += 1
    assert seen == Counter(range(ids.size))
    # Independent lower bound for adjacent pairs on this dense layout.
    groups = sum((count + 31) // 32 for count in Counter(ids.ravel()).values())
    assert np.count_nonzero(widths) == groups


def schedules(kernel, rng):
    cases = []
    for n in (1, 15, 16, 17, 31, 32, 33, 127, 128, 129, 255, 256, 257, 511, 512, 513):
        for pattern in ("uniform", "skewed", "concentrated", "repeated"):
            def draw():
                if pattern == "skewed":
                    return [*rng.choice(16, 4, False), *(16 + rng.choice(112, 4, False))]
                if pattern == "uniform":
                    return rng.choice(128, 8, False)
                return [127] * 8 if pattern == "repeated" else np.arange(8)
            ids = np.array([draw() for _ in range(n)], np.int32)
            route = aligned(ids)
            widths = plan(kernel, route)
            audit(ids, route, widths)
            cases.append(dict(tokens=n, pattern=pattern, tiles=int(route[2][0] // 16),
                              loads=int(np.count_nonzero(widths))))
            if n == 512 and pattern == "uniform":
                for value in (0, 1):
                    broken = widths.copy()
                    i = np.flatnonzero(widths == 2)[0]
                    broken[i + value] = value
                    try:
                        audit(ids, route, broken)
                    except AssertionError:
                        continue
                    raise AssertionError("Missing or double write went undetected")
    return cases


def weights(checkpoint, nv, projection, first_column=0):
    path, = checkpoint.glob("model-*.safetensors")
    with path.open("rb") as f:
        length, = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(length))
    key = f"model.llm.layers.{0 if nv else 20}.mlp.experts.{projection}_weight"

    def tensor(suffix):
        meta = header[key + suffix]
        start, stop = meta["data_offsets"]
        dtype = np.float32 if meta["dtype"] == "F32" else np.uint8
        assert np.prod(meta["shape"]) * np.dtype(dtype).itemsize == stop - start
        return np.memmap(path, dtype, mode="r", offset=start + length + 8, shape=tuple(meta["shape"]))

    # All 128 expert IDs, one output tile and the entire K dimension.
    if first_column % 32 or not 0 <= first_column <= 2304 - 32:
        raise ValueError("Expected a complete Mini projection tile")
    tile = slice(first_column, first_column + 32)
    w = tensor("")[:, tile].copy()
    s = tensor("_scale")[:, tile].copy()
    peaks = tensor("_amax").copy() if nv else np.ones(128, np.float32)
    den = tensor("_outer_scale_denominator").copy() if nv else np.ones(1, np.float32)
    return w, s, peaks, den


def decode(w, s, nv):
    table = np.array([e4m3fn(i) for i in range(256)], np.float32)
    if nv:
        codes = np.empty((len(w), 2*w.shape[1]), np.uint8)
        codes[:, ::2], codes[:, 1::2] = w % 16, w // 16
        value = np.array([e2m1(i) for i in range(16)], np.float32)[codes]
        return (value * table[s].repeat(16, axis=1)).astype(np.float16).astype(np.float32)
    scale = np.ldexp(np.ones_like(s, np.float32), s.astype(np.int32) - 127)
    return unpack(bf(table[w] * scale.repeat(32, axis=1)))


def fp(t):
    return unpack(t.data) if t.dtype.scalar == tl.bfloat16 else t.data.astype(np.float32)


def emulate(a, b, d):
    # A defined FP32 order for both interpreter arms, not an MFMA simulator.
    total = d.copy()
    for j in range(a.shape[1]):
        total += a[:, j:j+1] * b[j:j+1, :]
    return total


def dot(self, a, b, d, input_precision, max_num_imprecise_acc):
    return ti.TensorHandle(emulate(fp(a), fp(b), d.data), tl.float32)


def reference(ids, x, maxima, weights, nv, repeat):
    raw, scales, peaks, den = weights
    answer = np.empty((ids.size, 32), np.float32)
    # Independent gather by original route, no sorted indices or workgroup plan.
    for e in np.unique(ids):
        locations = np.flatnonzero(ids.ravel() == e)
        src = locations // repeat
        w = decode(raw[e], scales[e], nv)
        # Accumulate the exact dyadic FP16/BF16 products in increasing K.
        for start in range(0, len(src), 16):
            take = src[start:start+16]
            products = x[take, None, :] * w[None, :, :]
            sums = np.add.accumulate(products, axis=2, dtype=np.float32)[:, :, -1]
            if nv:
                outer = (maxima[take] * peaks[e]) * (np.float32(1) / (np.float32(1536) * den[0]))
                sums = sums * outer[:, None]
            answer[locations[start:start+16]] = sums
    return bf(answer)


def projected(ns, rng, checkpoint, nv, repeat, large=False):
    proj, k = ("w13", 2304) if repeat == 8 else ("w2", 1152)
    bank = weights(checkpoint, nv, proj)
    ids = np.array([np.roll([0, 2, 5, 63, 77, 91, 123, 127 if i < 29 else 1], i % 8)
                    for i in range(33)], np.int32)
    if large:
        # Keep all routes and expert IDs, restricting K to one complete packed
        # fragment so the interpreter can visit every tile at production M.
        k = 128 if nv else 64
        raw, scales, wm, den = bank
        bank = (raw[:, :, :64].copy(), scales[:, :, :8 if nv else 2].copy(), wm, den)
        ids = np.stack([rng.choice(128, 8, False) if repeat == 8 else
                        np.r_[rng.choice(16, 4, False), 16 + rng.choice(112, 4, False)]
                        for _ in range(512)]).astype(np.int32)
    route = aligned(ids)
    widths = plan(ns["pair"]["_pair_plan"], route)
    audit(ids, route, widths)
    x = bf(rng.standard_normal((ids.size // repeat, k), dtype=np.float32))
    bits, maxima = quantize(unpack(x), nv)
    inp = bits.view(np.float16) if nv else bits
    expected = reference(ids, inp.astype(np.float32) if nv else unpack(bits), maxima, bank, nv, repeat)
    if large:
        act, peaks = inp, maxima if nv else np.zeros(len(inp), np.float32)
    else:
        # Check production quantization and the NV row maxima before either dot.
        act = np.empty_like(inp)
        peaks = np.zeros(len(inp), np.float32)
        ns["pair"]["_quantize_rows"][(len(inp),)](
            buf(x, True), buf(act, not nv), buf(peaks), K=k, B=4096 if repeat == 8 else 2048, NV=nv)
        np.testing.assert_array_equal(bits, act.view(np.uint16))
        if nv:
            np.testing.assert_array_equal(maxima.view(np.uint32), peaks.view(np.uint32))
    w, s, wm, den = bank
    traces = {}
    for arm, kernel in (("control", "_grouped_mm"), ("pair", "_paired_mm")):
        out = np.full((ids.size + 1, 32), 0x7fff, np.uint16)
        records = Counter()

        def logged(self, a, b, d, input_precision, max_num_imprecise_acc):
            value = dot(self, a, b, d, input_precision, max_num_imprecise_acc)
            records[sha256(b"".join(t.data.tobytes() for t in (a, b, d, value))).digest()] += 1
            return value

        with patch.object(ti.InterpreterBuilder, "create_dot", logged):
            ns[arm][kernel][(len(widths), 1)](
                *([buf(widths)] if arm == "pair" else []),
                buf(act, not nv), buf(w), buf(s), buf(peaks), buf(wm), buf(den),
                *map(buf, route), buf(out, True), ids.size, K=k, N=32, REPEAT=repeat, NV=nv,
                BM=16, BN=32, BK=128 if nv else 64, LOADER=2)
        np.testing.assert_array_equal(out[:-1], expected)
        assert np.all(out[-1] == 0x7fff) and not np.any((expected & 0x7f80) == 0x7f80)
        traces[arm] = records
    assert traces["control"] == traces["pair"] and len(traces["pair"]) > 1
    # Exercise the actual paired launch with the wrong bank and source rows.
    # Keep all accesses in bounds and require each fault to change output bits.
    for wrong_x, wrong_s in ((np.roll(act, 1, axis=0), s), (act, np.roll(s, 1, axis=0))):
        bad = np.full_like(out, 0x7fff)
        with patch.object(ti.InterpreterBuilder, "create_dot", dot):
            ns["pair"]["_paired_mm"][(len(widths), 1)](
                buf(widths), buf(wrong_x, not nv), buf(w), buf(wrong_s), buf(peaks), buf(wm), buf(den),
                *map(buf, route), buf(bad, True), ids.size, K=k, N=32, REPEAT=repeat, NV=nv,
                BM=16, BN=32, BK=128 if nv else 64, LOADER=2)
        assert not np.any(bad[:-1] == 0x7fff) and not np.array_equal(expected, bad[:-1])
    return dict(projection=proj, nv=nv, k=k, tokens=len(ids), faults=2, words=int(expected.size), dots=sum(records.values()),
                digest=sha256(expected).hexdigest(), exact=True)


def linear(ns, rng, k):
    # Tail in both dimensions. Preserve all three group boundaries and sum in order.
    m, n = 33, 72
    x = bf(rng.normal(size=(m, k)))
    w = bf(rng.normal(size=(n, k)))
    partials = np.empty((3, m, n), np.float32)
    result = np.empty((m, n), np.uint16)
    for split in (True, False):
        dest = partials if split else result
        ns["_k_group_kernel"][(2, 2, 3 if split else 1)](
            buf(x, True), buf(w, True), buf(dest, not split), m, N=n, K=k, BM=32, BN=64, SPLIT=split)
        if split:
            summed = np.empty_like(result)
            ns["_k_group_sum_kernel"][((m*n+1023)//1024,)](
                buf(partials), buf(summed, True), m*n, GROUPS=3, BLOCK=1024)
    for i in range(3):
        group = slice(i*1024, (i+1)*1024)
        products = unpack(x[:, None, group]) * unpack(w[None, :, group])
        expected = np.add.accumulate(products, axis=2, dtype=np.float32)[:, :, -1]
        np.testing.assert_array_equal(partials[i].view(np.uint32), expected.view(np.uint32))
    np.testing.assert_array_equal(result, summed)
    np.testing.assert_array_equal(result, bf((partials[0] + partials[1]) + partials[2]))
    return dict(k=k, words=int(result.size), exact=True)


def run(builds, checkpoint, dest):
    assert not checkpoint_check(checkpoint)
    report = dict(sites=verify(builds), device_execution=False, experts=[], linear=[])
    ns = {arm: kernels(builds, arm) for arm in report["sites"]}
    rng = np.random.default_rng(20261213)
    report["layouts"] = schedules(ns["pair"]["_pair_plan"], rng)
    print(len(report["layouts"]), "routing layouts passed", flush=True)
    save(dest, report)
    for large in (False, True):
        for nv in (False, True):
            for repeat in (8, 1):
                row = projected(ns, rng, checkpoint, nv, repeat, large)
                print(row, flush=True)
                report["experts"].append(row)
                save(dest, report)
    for k in (2304, 3072):
        with patch.object(ti.InterpreterBuilder, "create_dot", dot):
            row = linear(ns["control"], rng, k)
        report["linear"].append(row)
        print(row, flush=True)
        save(dest, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("builds", "checkpoint", "dest"):
        cli.add_argument(field, type=Path)
    args = cli.parse_args()
    with patch.object(ti.InterpreterBuilder, "cast_impl", cast), np.errstate(invalid="ignore", divide="ignore"):
        run(**vars(args))
