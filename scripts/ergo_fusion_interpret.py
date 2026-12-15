"""CPU-only Triton execution on exported Tiny Ergo rows and full-shape synthetic operands."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton
import triton.runtime.interpreter as ti

from cdna2 import ergo_fusion as ops
from cdna2.io import read, save, sha
from fusion_interpret import buf, cast
from fusion_reference import bf, unpack


def checked(actual, expected, stage):
    if actual.shape != expected.shape or actual.dtype != expected.dtype or actual.dtype != np.uint16:
        raise ValueError(f"Unexpected BF16 layout in {stage}")
    a, b = unpack(actual), unpack(expected)
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError(f"Invalid {stage} value")
    if (a != b).any():
        first = tuple(np.argwhere(a != b)[0])
        raise ValueError(f"{stage}: {first}, expected {b[first]}, got {a[first]}, "
                         f"{(a != b).sum()} mismatches")
    return int(a.size)


def relu2(x):
    return bf(np.maximum(unpack(x), 0) ** 2)


def blank(shape):
    return buf(np.full(shape, 0x7fc0, dtype=np.uint16), True)


def projection(x, packed, scales, ids, *, down=False, fused=False, tiles=None):
    k = x.shape[-1]
    n = packed.shape[1]
    out = blank((*ids.shape, n))
    ops.routed[(tiles or n//8, len(ids), 8)](
        buf(x, True), buf(packed), buf(scales), buf(ids), out,
        K=k, N=n, ROWS=8, DOWN=down, RELU2=fused)
    return out.a


def shared(x, weight, *, fused=False, tiles=None):
    width = x.shape[-1]
    out = blank(x.shape)
    ops.shared[(tiles or width//128, len(x))](buf(x, True), buf(weight, True), out,
                                             WIDTH=width, TILE=128, RELU2=fused)
    return out.a


def merge(down, other, case, *, ordered):
    out = blank(other.shape)
    ops.merge[(len(other),)](buf(down, True), buf(other, True), buf(case["scale"]), buf(case["other"]),
                             buf(case["routes"]), buf(case["gamma"]), out,
                             WIDTH=other.shape[-1], ORDERED=ordered)
    return out.a


def tiny(case):
    x, ids = case["x"], case["routes"]
    # Interpreter pointer operations need the same storage guarantees as a device launch.
    t, n = len(x), len(case["scale"])
    layout = {"x": (t, 128), "u": (128, 128), "v": (128, 128)}
    for key in ("up", "down"):
        layout[key + "_proj"] = (n, 128, 64)
        layout[key + "_proj_scale"] = (n, 128, 4)
    fp32 = dict(gamma=(t, 8), scale=(n, 128), other=(128,))
    for name, shape in (layout | fp32 | dict(routes=(t, 8))).items():
        dtype = np.uint8 if "_proj" in name else np.uint16
        if name in fp32:
            dtype = np.float32
        if name == "routes":
            dtype = np.int32
        if case[name].shape != shape or case[name].dtype != dtype:
            raise ValueError(f"Invalid Tiny Ergo layout for {name}")
    if t == 0 or not ((ids >= 0) & (ids < n)).all():
        raise ValueError("Invalid compact route")
    w = case["up_proj"], case["up_proj_scale"], ids
    up = projection(x, *w)
    act = projection(x, *w, fused=True)
    down = projection(act, case["down_proj"], case["down_proj_scale"], ids, down=True)
    other = shared(x, case["u"])
    hidden = shared(x, case["u"], fused=True)
    branch = shared(hidden, case["v"])
    output = merge(down, branch, case, ordered=True)
    counts = {name: checked(actual, case[name], name) for name, actual in
              (("up", up), ("down", down), ("shared_up", other), ("shared_down", branch), ("mlp", output))}
    counts["relu2"] = checked(act, relu2(case["up"]), "relu2")
    counts["shared_relu2"] = checked(hidden, relu2(case["shared_up"]), "shared_relu2")
    alternate = merge(down, branch, case, ordered=False)
    if not np.isfinite(unpack(alternate)).all():
        raise ValueError("Nonfinite rolled merge")
    return dict(tokens=len(x), matching_values=counts,
                differing_original_cpu=int((unpack(output) != unpack(case["cpu_mlp"])).sum()),
                differing_rolled_vs_ordered=int((unpack(output) != unpack(alternate)).sum()))


def full_shape():
    """Exercise release strides and dense dyadic inputs with a compact eight-expert bank."""
    rng = np.random.default_rng(210)
    width = 8192
    ids = np.array([[7, 3, 5, 1, 0, 6, 4, 2], [2, 4, 6, 0, 1, 5, 3, 7]], np.int32)
    table = np.array([0., .5, 1., 1.5, 2., 3., 4., 6., 0., -.5, -1., -1.5, -2., -3., -4., -6.])
    checks = {}

    def tile(actual, expected, stage):
        if not (actual[..., expected.shape[-1]:] == 0x7fc0).all():
            raise ValueError(f"{stage} wrote past the selected tile")
        checks[stage] = checked(actual[..., :expected.shape[-1]], expected, stage)

    for is_down in (False, True):
        k, n = (4096, 8192) if is_down else (8192, 4096)
        data = bf(rng.integers(-8, 9, (2, 8 if is_down else 1, k)) / 16)
        packed = np.zeros((8, n, k // 2), np.uint8)
        scale = np.zeros((8, n, k // 32), np.uint8)
        packed[:, :8] = rng.integers(0, 256, (8, 8, k // 2), dtype=np.uint8)
        scale[:, :8] = rng.integers(126, 129, (8, 8, k // 32), dtype=np.uint8)
        raw = packed[:, :8]
        codes = np.stack((raw & 15, raw >> 4), axis=-1).reshape(8, 8, k)
        weights = np.ldexp(table[codes], np.repeat(scale[:, :8].astype(int) - 127, 32, -1))
        dots = (weights[ids] * unpack(data)[:, :, None, :]).sum(-1)
        expected = bf(dots)
        actual = projection(data, packed, scale, ids, down=is_down, tiles=1)
        tile(actual, expected, "routed_down" if is_down else "routed_up")
        if not is_down:
            actual = projection(data, packed, scale, ids, fused=True, tiles=1)
            tile(actual, relu2(expected), "routed_relu2")
            if np.array_equal(relu2(expected), bf(np.maximum(dots, 0) ** 2)):
                raise ValueError("Missing witness for the BF16 boundary")
        del packed, scale, raw

    data = bf(rng.integers(-8, 9, (1, width)) / 16)
    w = np.zeros((width, width), np.uint16)
    w[:, :128] = bf(rng.integers(-9, 10, (width, 128)) / 16)
    expected = bf(unpack(data).astype(np.float64) @ unpack(w[:, :128]).astype(np.float64))
    tile(shared(data, w, tiles=1), expected, "shared_linear")
    tile(shared(data, w, fused=True, tiles=1), relu2(expected), "shared_relu2")
    del w

    down = bf(rng.integers(-8, 9, (2, 8, width)) / 16)
    down[0, 2] = 0
    branch = bf(rng.integers(-8, 9, (2, width)) / 16)
    branch[1] = 0
    case = dict(routes=ids, gamma=np.arange(1, 17, dtype=np.float32).reshape(2, 8) / 16,
                scale=rng.integers(1, 9, (8, width)).astype(np.float32) / 8,
                other=rng.integers(1, 9, width).astype(np.float32) / 8)

    def norm(bits, scale):
        values = unpack(bits).astype(np.float64)
        inv = 1 / np.sqrt((values ** 2).mean(-1, keepdims=True) + 1e-12)
        return unpack(bf(values * inv * scale))

    routed = (norm(down, case["scale"][ids]) * case["gamma"][..., None]).sum(1)
    expected = bf(unpack(bf(routed)) + norm(branch, case["other"]))
    for ordered in (True, False):
        stage = "ordered_merge" if ordered else "rolled_merge"
        checks[stage] = checked(merge(down, branch, case, ordered=ordered), expected, stage)
    wrong = merge(down, branch, dict(case, gamma=case["gamma"][:, ::-1].copy()), ordered=True)
    wrong_slots = int((wrong != expected).sum())
    if not wrong_slots:
        raise ValueError("Gain permutation was undetected")
    return dict(synthetic=True, seed=210, compact_experts=8, routed_output_columns=8,
                shared_output_columns=128, merge_columns=width, matching_values=checks,
                reversed_gain_differences=wrong_slots)


def run(directory, output):
    metadata = read(directory / "report.json")
    names = {"control"} | {f"{prefix}.layer{i}" for prefix in ("short", "window") for i in (1, 2, 3)}
    if (sha(directory / "rows.npz") != metadata["rows_sha256"] or set(metadata["cases"]) != names
            or metadata["device"] != "cpu" or metadata["qualified"] is not False):
        raise ValueError("Stale interpreter rows")
    results = {}
    with patch.object(ti.InterpreterBuilder, "cast_impl", cast):
        full = full_shape()
        print("Full-width controls", full, flush=True)
        with np.load(directory / "rows.npz", allow_pickle=False) as archive:
            for case, details in metadata["cases"].items():
                arrays = {key[len(case)+1:]: archive[key] for key in archive.files if key.startswith(case + ".")}
                results[case] = tiny(arrays)
                if (results[case]["tokens"] != len(details["exported_rows"])
                        or results[case]["differing_original_cpu"] != len(details["predicted_indices"]["mlp"])):
                    raise ValueError(f"Missing Tiny Ergo mismatch rows for {case}")
                print(case, results[case], flush=True)
    save(output, dict(device_execution=False, reference="CPU reduction model", cases=results, full_shape=full,
                      source_sha256=sha(ops.__file__), script_sha256=sha(__file__),
                      parity_sha256=sha(directory / "report.json"), adapter="BF16 widening and RNE casts",
                      triton=triton.__version__, numpy=np.__version__))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if (os.environ.get("TRITON_INTERPRET") != "1" or triton.__version__ != "3.9.0"
            or args.output.exists() or not __debug__):
        cli.error("Use TRITON_INTERPRET=1 with Triton 3.9.0 and a fresh output")
    run(args.directory, args.output)
