"""Offline Triton replay on the original 4 GiB banks and the full CPU model outputs."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton

from cdna2 import ergo_fusion as base, ergo_kernel_ops as ops, packed
from cdna2.io import read, save, sha
from cdna2.reference import e2m1, e8m0
from scripts import ergo_kernel_model as model
from fusion_interpret import buf, cast, ti
from fusion_reference import unpack
from packed_check import oracle
from prefill_interpret import dot

MODES = ("integer", "folded")
CANARY = 0x7fc0


def sweep(mode):
    levels = np.arange(2, 253 if mode == "integer" else 241, dtype=np.uint8)
    raw = np.tile(np.arange(256, dtype=np.uint8), len(levels))
    s = np.repeat(levels, 256)
    code = np.stack([raw & 15, raw >> 4], axis=-1)
    expected = np.array([e2m1(i) for i in range(16)])[code] * np.array([e8m0(i) for i in range(256)])[s, None]
    out = np.full(expected.shape, np.nan, np.float32)
    ops.sweep[(len(levels),)](buf(raw), buf(s), buf(out), MODE=mode)
    np.testing.assert_array_equal(out.view(np.uint32), expected.astype(np.float32).view(np.uint32))
    return int(out.size)


def split_merge(down, shared, params, tile):
    t, width = shared.shape
    inv = np.full((t, 9), np.nan, np.float32)
    out = np.full((t + 1, width), CANARY, np.uint16)
    pair = buf(down, True), buf(shared, True)
    ops.inverse[(t, 9)](*pair, buf(inv), WIDTH=width)
    if not np.isfinite(inv).all() or (inv <= 0).any():
        raise ValueError("Bad RMS factors")
    ops.apply[(t, width // tile)](*pair, *params, buf(inv), buf(out, True), WIDTH=width, TILE=tile)
    if not (out[t] == CANARY).all():
        raise ValueError("Write past last token")
    return out[:t]


def merges(w, ref, values):
    t, width = ref["input"].shape
    params = [buf(w["expert_output_norm.scale"]), buf(w["shared_expert_output_norm.scale"]),
              buf(ref["ids"]), buf(ref["gamma"])]
    checks = {}
    for label, routed, other in (("eager", ref, ref), ("model", values, values),
                                 ("routed_only", values, ref), ("shared_only", ref, values)):
        down, shared = routed["down"], other["shared_down"]
        out = np.full((t, width), CANARY, np.uint16)
        base.merge[(t,)](buf(down, True), buf(shared, True), *params, buf(out, True), WIDTH=width, ORDERED=False)
        checks[label] = model.difference(out, ref["mlp"])
        if label in ("eager", "model"):
            actual = split_merge(down, shared, params, 1024)
            np.testing.assert_array_equal(actual, out)
    if t == 1:
        wrong = split_merge(ref["down"], ref["shared_down"], params[:-1] + [buf(ref["gamma"][:, ::-1])], 1024)
        if np.array_equal(wrong, ref["mlp"]):
            raise ValueError("Gain permutation was invisible")
        checks["permuted_gains"] = model.difference(wrong, ref["mlp"])
    return checks


def bank_tail(w, key, width):
    raw, scale = w[key + "_proj"], w[key + "_proj_scale"]
    # Move only the pointer origin, never copy or compact the experts. For
    # expert 255 the final byte loaded is byte 2**32 - 1 of the original W.
    if raw.nbytes != 2**32 or width > raw.shape[1]:
        raise ValueError("Expected complete Ergo bank")
    return [buf(a.reshape(-1)[(a.shape[1] - width) * a.shape[2]:]) for a in (raw, scale)]


def check_tile(out, expected, width):
    if not (out[-1] == CANARY).all() or not (out[:, width:] == CANARY).all():
        raise ValueError("Store outside live tile")
    actual = out[:-1, :width]
    np.testing.assert_array_equal(actual, expected)
    return int(actual.size)


def matvec(w, ref, values, stage, coverage):
    down, fused = stage == "down", stage == "activation"
    key = "down" if down else "up"
    ids = ref["ids"]
    x = values["activation"] if down else ref["input"]
    n = values[stage].shape[1]
    width = 8
    data = [buf(x, True), *bank_tail(w, key, width), buf(ids)]
    expected = values[stage][:, -width:]
    results = {}
    for mode in ("base", *MODES):
        # Cross-check controls and both packed paths against the independent
        # full-width NumPy reduction, including the down input it generated.
        fn = base.routed if mode == "base" else ops.routed
        extra = {} if mode == "base" else dict(MODE=mode)
        rows = 4 if mode == "integer" and not coverage else 8
        out = np.full((ids.size + 1, n), CANARY, np.uint16)
        fn[(width // rows, len(ids), 8)](*data, buf(out, True), K=x.shape[1], N=n, ROWS=rows,
                                        DOWN=down, RELU2=fused, **extra)
        results[mode] = check_tile(out, expected, width)
    return results


def grouped(w, ref, stage, coverage):
    down, fused = stage == "down", stage == "activation"
    key = "down" if down else "up"
    ids = ref["ids"]
    x = ref["activation"] if down else ref["input"]
    n, k, width = ref[stage].shape[1], x.shape[1], 32
    raw, s = w[key + "_proj"], w[key + "_proj_scale"]
    p = packed.Projection("mxfp4", 256, width, k, 1 if down else 8)
    target = oracle(p, ids.ravel(), unpack(x), None, (raw[:, -width:], s[:, -width:], None, None))
    if fused:
        target = model.relu2(target)
    slots, owners, end = packed.align(ids.ravel().tolist(), 0, 256)
    # Add a non-local block and a stale but plausible block beyond the end.
    owners.extend([-1, 0])
    slots.extend([0]*32)
    end[0] += 16
    route = [buf(np.array(a, np.int32)) for a in (slots, owners, end)]
    data = [buf(x, True), *bank_tail(w, key, width), *route]
    results = {}
    for mode in MODES:
        out = np.full((ids.size + 1, n), CANARY, np.uint16)
        bk = 128 if coverage else 64
        ops.grouped[(len(owners), 1)](*data, buf(out, True), ids.size, K=k, N=n, DOWN=down,
                                      RELU2=fused, MODE=mode, BK=bk)
        results[mode] = check_tile(out, target, width)
    return dict(exact=results, bk=bk, vs_eager=model.difference(target, ref[stage][:, -width:]))


def load_values(directory, name, ref, record):
    path = directory / (name + ".npz")
    if sha(path) != record["sha256"]:
        raise ValueError("Changed reduction archive")
    values = {}
    with np.load(path, allow_pickle=False) as a:
        for key in ("up", "activation", "down", "shared_up", "shared_activation", "shared_down"):
            values[key] = a[key]
            check = model.difference(a[key], ref[key])
            if any(check[field] != record["checks"][key][field] for field in ("words", "different", "bit_different")):
                raise ValueError("Wrong model values")
    return values


def run(directory, cpu, archive, output):
    record = read(archive / "model.json")
    report = dict(device_execution=False, triton=triton.__version__, numpy=np.__version__,
                  source=sha(__file__), kernel=sha(ops.__file__), baseline=sha(base.__file__),
                  model=sha(archive / "model.json"), cpu=sha(cpu / "report.json"), cases={})
    with (patch.object(ti.InterpreterBuilder, "cast_impl", cast),
          patch.object(ti.InterpreterBuilder, "create_dot", dot)):
        report["sweeps"] = {mode: sweep(mode) for mode in MODES}
        print("Exact sweeps", report["sweeps"], flush=True)
        evidence = model.audit(directory, cpu)
        if record["model"] != sha(model.__file__) or record["audit"]["report"] != evidence["report"]:
            raise ValueError("Stale reduction model")
        w = model.weights(directory)
        scales = {k: model.scale_info(v) for k, v in w.items() if k.endswith("_scale")}
        if scales != record["scales"] or not all(info[m] for info in scales.values() for m in MODES):
            raise ValueError("Use existing general kernels for an ineligible bank")
        report["scales"] = scales
        print("Authenticated both projection banks", flush=True)
        for name in model.LENGTHS:
            ref = model.reference(cpu, name)
            values = load_values(archive, name, ref, record["cases"][name])
            summary = dict(merge=merges(w, ref, values), vec={}, group={})
            report["cases"][name] = summary
            print(name, "merged", summary["merge"]["model"], flush=True)
            coverage = name == "coverage"
            for stage in ("up", "activation", "down"):
                summary["vec"][stage] = matvec(w, ref, values, stage, coverage)
                print(name, "vec", stage, summary["vec"][stage], flush=True)
                summary["group"][stage] = grouped(w, ref, stage, coverage)
                print(name, "group", stage, summary["group"][stage], flush=True)
    if report["kernel"] != sha(ops.__file__) or report["source"] != sha(__file__):
        raise ValueError("Interpreter source changed during the run")
    save(output, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "cpu", "archive", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    if (not __debug__ or triton.__version__ != "3.9.0" or os.environ.get("TRITON_INTERPRET") != "1"
            or args.output.exists()):
        cli.error("Use Triton 3.9.0 with TRITON_INTERPRET=1 and a fresh output")
    run(args.directory, args.cpu, args.archive, args.output)
