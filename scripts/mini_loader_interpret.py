"""Independent ordered reference + actual staged kernels via the Triton CPU interpreter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton
import triton.runtime.interpreter as ti
from dspark_interpret import Buffer
from fusion_interpret import buf, cast
from fusion_reference import bf, unpack
from mini_loader import Loaders, PIN, VARIANTS, compare, costs, oracle, parameters, routes, select, units
from prefill_interpret import aligned, dot, reference

SEED = 8411
TILES = (0, 35, 71)


def exhaustive(mode, env, control):
    raw = np.tile(np.arange(256, dtype=np.uint8), 256).reshape(-1, 32, 64)
    s = np.repeat(np.arange(256, dtype=np.uint8), 32).reshape(-1, 32, 8)
    assert np.unique(raw.astype('i4') + 256 * np.repeat(s.astype('i4'), 8, axis=-1)).size == 65536
    want = oracle(raw, s)
    out = np.full_like(want, np.nan)
    env['_decode'][(len(out),)](Buffer(raw), Buffer(s), Buffer(out), BN=32, BK=128, NV=True, LOADER=2 if mode == 'control' else 3)
    compare(out, want)
    different_nan_bits = compare(out, control if control is not None else out)
    nonzero = np.abs(out[(out != 0) & np.isfinite(out)])
    assert nonzero.min() == 2**-10 and nonzero.max() == 2688
    assert different_nan_bits == 0
    return out, dict(mode=mode, outputs=out.size, finite_matches=int(np.isfinite(out).sum()),
                     negative_zero=int(((out == 0) & np.signbit(out)).sum()),
                     nans=int(np.isnan(out).sum()), different_nan_words=different_nan_bits,
                     output_sha256=hashlib.sha256(out.tobytes()).hexdigest())


def checked_buffers(items):
    # The Buffer protocol is intentionally small. Supply real metadata to the
    # same component dispatch guard used on device, including all ten addresses.
    for b in items:
        b.shape = b.a.shape
        b.is_contiguous = lambda b=b: b.a.flags.c_contiguous
        b.device = "cpu"
    return items


def fixture(repeat, rows, pattern, nv):
    k = 2304 if repeat == 8 else 1152
    rng = np.random.default_rng(SEED)
    ids = np.array(routes(pattern, rows), dtype=np.int32).reshape(-1, 8)
    route = aligned(ids)
    slots, owners, end = route
    seen = []
    for block, expert in enumerate(owners[:end[0]//16]):
        for slot in slots[block*16:block*16+16]:
            if slot < rows:
                assert ids.flat[slot] == expert
                seen.append(int(slot))
    assert sorted(seen) == list(range(rows))
    # Realistic control layout, plus a negative expert sentinel and a stale
    # allocated tile beyond Padded. Both contain plausible live slot IDs.
    valid = int(end[0])//16
    owners = np.r_[owners[:valid], np.int32(-1), np.zeros(max(1, rows-valid-1), np.int32)]
    slots = np.r_[slots[:end[0]], np.zeros((len(owners)-valid)*16, np.int32)]
    end[0] += 16
    act = rng.uniform(-0.5, 0.5, (rows//repeat, k)).astype(np.float16)
    if not nv:
        act = bf(act)
    peak = rng.uniform(.1, 1., rows//repeat).astype(np.float32)
    weight_peak = rng.uniform(.1, 1., 128).astype(np.float32)
    den = np.array([2.0], np.float32)
    # Keep full N and K strides. Allocate only touched pages for the three
    # independently checked column tiles, leaving guard columns everywhere else.
    w = np.zeros((128, 2304, k//(2 if nv else 1)), np.uint8)
    s = np.zeros((128, 2304, k//(16 if nv else 32)), np.uint8)
    for tile in TILES:
        sl = slice(tile*32, (tile+1)*32)
        v = rng.integers(0, 256 if nv else 254, size=w[:, sl].shape, dtype=np.uint8)
        if not nv:
            v[v >= 127] += 1
        w[:, sl] = v
        sc = rng.integers(0 if nv else 124, 254 if nv else 130, size=s[:, sl].shape, dtype=np.uint8)
        if nv:
            sc[sc >= 127] += 1
        s[:, sl] = sc
    if nv and pattern == "dispersed":
        # Cancellation across K. The tiny middle product is lost in a
        # sequential FP32 sum but can survive a tree reduction.
        expert = ids.flat[0]
        act[0, :] = 0
        act[0, [0, 17, 32]] = [2048., 2**-10, 2048.]
        w[expert, 0, :] = 0
        w[expert, 0, [0, 8, 16]] = [14, 32, 6]
        s[expert, 0, :3] = [120, 56, 120]
    return ids, (act, w, s, peak, weight_peak, den, slots, owners, end)


def trial(envs, repeat, rows, pattern, nv):
    ids, (act, w, s, peak, wm, den, slots, experts, end) = fixture(repeat, rows, pattern, nv)
    n, k = 2304, act.shape[1]
    words = np.full((rows+1, n), 0x7fff, np.uint16)
    expected = words.copy()
    for tile in TILES:
        sl = slice(tile*32, (tile+1)*32)
        bank = (w[:, sl], s[:, sl], wm, den)
        expected[:-1, sl] = reference(ids, act.astype(np.float32) if nv else unpack(act), peak, bank, nv, repeat)
        assert not np.any((expected[:-1, sl] & 0x7f80) == 0x7f80)
    buffers = checked_buffers([buf(act, not nv), *map(buf, (w, s, peak, wm, den, slots, experts, end)),
                               buf(words[:-1], True)])
    choices = list(VARIANTS) if nv and rows > 8 else ["control"]
    if nv and rows > 8 and pattern in ("skewed", "dispersed"):
        choices.append("singleton")
    records = []
    for request in choices:
        if request == "singleton":
            mode = request  # Separate screen, never selected by Loaders.
        else:
            config = Loaders(request, "control") if repeat == 8 else Loaders("control", request)
            mode = select(config, repeat, nv, rows, k, n, buffers)
            assert mode == request
            if not nv or rows == 8:
                assert select(Loaders("packed16", "exact16"), repeat, nv, rows, k, n, buffers) == "control"
        kernel = envs[mode]["_grouped_mm"]
        constants, opts = parameters(mode, repeat, nv, rows)
        words.fill(0x7fff)
        log = hashlib.sha256()
        calls = 0

        def logged(self, a, b, d, input_precision, max_num_imprecise_acc):
            nonlocal calls
            result = dot(self, a, b, d, input_precision, max_num_imprecise_acc)
            calls += 1
            for x in (a, b, d, result):
                log.update(x.data.tobytes())
            return result

        with patch.object(ti.InterpreterBuilder, "create_dot", logged):
            for tile in TILES:
                # Shift the base pointers by a whole column tile. The kernel
                # still indexes every expert and row with the actual N stride.
                col = tile * 32
                args = list(buffers)
                for index, arr in ((1, w), (2, s)):
                    args[index] = buf(arr.reshape(-1)[col*arr.shape[-1]:])
                args[9] = buf(words.reshape(-1)[col:], True)
                assert all(x.data_ptr() % 16 == 0 for x in args)
                kernel[(len(experts), 1)](*args, rows, **constants)
        mask = words != expected
        assert np.all(words[expected == 0x7fff] == 0x7fff)
        failures = np.argwhere(mask)
        first = None
        if len(failures):
            r, c = map(int, failures[0])
            first = dict(row=r, col=c, expected=int(expected[r, c]), actual=int(words[r, c]))
        if mode != "singleton":
            assert first is None, (request, repeat, rows, pattern, nv, first)
            assert calls == len(set(ids.flat)) * len(TILES) * (k // constants['BK'])
            if mode != "control":
                assert log.hexdigest() == records[0]["dot_trace_sha256"]
        records.append(dict(request=request, selected=mode, aligned=True, dots=calls, constants=constants,
                            options=opts, mismatches=len(failures), first=first,
                            dot_trace_sha256=log.hexdigest(), words_checked=rows*32*len(TILES),
                            output_sha256=hashlib.sha256(words.tobytes()).hexdigest()))
    return dict(pattern=pattern, nv=nv, repeat=repeat, rows=rows, records=records)


def main():
    if not __debug__ or os.environ.get("TRITON_INTERPRET") != "1" or triton.__version__ != "3.9.0":
        raise RuntimeError("Require Triton 3.9.0 interpreter with assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("site", type=Path)
    cli.add_argument("dest", type=Path)
    args = cli.parse_args()
    envs = {mode: units(args.site, args.dest, mode) for mode in (*VARIANTS, "singleton")}
    report = dict(device_execution=False, seed=SEED, triton=triton.__version__, numpy=np.__version__,
                  source_sha256=PIN, tiles=TILES, exhaustive=[], projections=[], synthetic_costs=[])
    prior = None
    for mode in VARIANTS:
        out, row = exhaustive(mode, envs[mode], prior)
        if prior is None:
            prior = out
        report["exhaustive"].append(row)
    for rows in (8, 64, 128):
        for pattern in ("repeated", "skewed", "dispersed", "uniform"):
            for nv in (True, False):
                for repeat in (8, 1):
                    report["synthetic_costs"].append(dict(pattern=pattern, nv=nv, repeat=repeat,
                        **costs(routes(pattern, rows), repeat, nv)))
    for repeat in (8, 1):
        for rows in (64, 128, 8):
            for nv in (True, False):
                patterns = ("repeated", "skewed", "dispersed") if rows > 8 and nv else ("repeated",)
                for pattern in patterns:
                    case = trial(envs, repeat, rows, pattern, nv)
                    report["projections"].append(case)
                    print(repeat, rows, nv, pattern, [(r["selected"], r["mismatches"]) for r in case["records"]])
                    (args.dest / "checks.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with patch.object(ti.InterpreterBuilder, "cast_impl", cast), np.errstate(invalid="ignore", divide="ignore"):
        main()
