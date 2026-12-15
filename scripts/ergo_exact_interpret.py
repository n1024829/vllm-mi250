"""CPU-only Triton replay against eager Tiny Ergo values in their original slot order."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton
import triton.runtime.interpreter as ti

from cdna2 import ergo_exact_ops as ops, ergo_fusion
from cdna2.io import read, save, sha
from ergo_fusion_interpret import blank, merge as previous_merge, relu2, shared as previous_shared
from fusion_interpret import buf, cast
from fusion_reference import unpack


def roots(directory):
    meta = read(directory / "roots.json")
    if meta["arrays"] != sha(directory / "roots.npz") or meta["device"] != "cpu":
        raise ValueError("Changed root controls")
    with np.load(directory / "roots.npz") as data:
        x, expected = data["x"], data["expected"]
    if (x.dtype != np.float32 or x.ndim != 1 or x.shape != expected.shape or expected.dtype != x.dtype
            or x.size != sum(r["count"] for r in meta["groups"].values()) or not (x > 0).all()):
        raise ValueError("Invalid RMS data")
    padded = np.pad(x, (0, -len(x) % 128), constant_values=1)
    out = buf(np.full_like(padded, np.nan))
    ops.root_probe[(len(padded) // 128,)](buf(padded), out, BLOCK=128)
    np.testing.assert_array_equal(expected, out.a[:len(x)])
    return dict(values=len(x), differing=0, metadata_sha256=sha(directory / "roots.json"))


def layout(case, tokens):
    n, t = len(case["scale"]), len(tokens)
    bf = dict(x=(t, 128), u=(128, 128), v=(128, 128))
    fp = dict(scale=(n, 128), other=(128,), gamma=(t, 8))
    banks = {}
    for key in ("up", "down"):
        banks[key + "_proj"] = (n, 128, 64)
        banks[key + "_proj_scale"] = (n, 128, 4)
    shapes = [(bf, np.uint16), (fp, np.float32), (banks, np.uint8), (dict(routes=(t, 8)), np.int32)]
    for group, dtype in shapes:
        for k, shape in group.items():
            if case[k].shape != shape or case[k].dtype != dtype:
                raise ValueError(f"Invalid {k}")
    if (not t or not 8 <= n <= 256 or not ((0 <= case["routes"]) & (case["routes"] < n)).all()
            or case["tokens"].tolist() != tokens or len(set(tokens)) != t):
        raise ValueError("Invalid token or route rows")


def differences(actual, expected, name):
    if actual.shape != expected.shape or actual.dtype != np.uint16 or expected.dtype != np.uint16:
        raise ValueError(f"Wrong {name} layout")
    x, y = unpack(actual), unpack(expected)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError(f"Nonfinite {name}")
    where = np.argwhere(x != y)
    return dict(count=x.size, differing=len(where), bit_differences=int((actual != expected).sum()),
                max_abs=float(np.abs(x-y).max()), first=where[0].tolist() if len(where) else None)


def previous(case, t):
    """Same fixed down input as the historical diagnostic. No observed GPU values are re-created here."""
    ids = case["routes"]
    down = blank((t, 8, 128))
    ergo_fusion.routed[(2, t, 8)](buf(case["cpu_activation"], True), buf(case["down_proj"]),
                                 buf(case["down_proj_scale"]), buf(ids), down,
                                 K=128, N=128, ROWS=64, DOWN=True, RELU2=False)
    hidden = previous_shared(case["x"], case["u"], fused=True)
    branch = previous_shared(hidden, case["v"])
    out = previous_merge(down.a, branch, case, ordered=True)
    return differences(out, case["cpu_mlp"], "previous")


def execute(case, tokens):
    layout(case, tokens)
    x, ids = case["x"], case["routes"]
    t = len(tokens)

    def routed(values, name, fused=False):
        out = blank((t, 8, 128))
        ops.routed[(2, t, 8)](buf(values, True), buf(case[name + "_proj"]), buf(case[name + "_proj_scale"]),
                              buf(ids), out, ROWS=64, DOWN=name == "down", RELU2=fused)
        return out.a

    def shared(values, weight, fused=False):
        out = blank((t, 128))
        ops.shared[(4, t)](buf(values, True), buf(case[weight], True), out, ROWS=32, RELU2=fused)
        return out.a

    def merge(down, branch, gains):
        norm = blank(down.shape)
        routed_out, other, final = [blank(x.shape) for _ in range(3)]
        ops.merge[(t,)](buf(down, True), buf(branch, True), buf(case["scale"]), buf(case["other"]),
                        buf(ids), buf(gains), norm, routed_out, other, final)
        return dict(norm=norm.a, routed=routed_out.a, shared=other.a, mlp=final.a)

    up = routed(x, "up")
    act = routed(x, "up", True)
    down = routed(act, "down")
    shared_up = shared(x, "u")
    hidden = shared(x, "u", True)
    branch = shared(hidden, "v")
    values = dict(up=up, activation=act, down=down, shared_up=shared_up,
                  shared_activation=hidden, shared_down=branch)
    values.update(merge(down, branch, case["gamma"]))
    results = {}
    for name, value in values.items():
        expected = relu2(case["cpu_shared_up"]) if name == "shared_activation" else case["cpu_" + name]
        results[name] = differences(value, expected, name)
    bad = merge(down, branch, case["gamma"][:, ::-1].copy())["mlp"]
    wrong = differences(bad, case["cpu_mlp"], "wrong_gain")["differing"]
    return dict(tokens=tokens, stages=results, previous_mlp=previous(case, t), reversed_gain_differences=wrong)


def run(directory, root_data, output):
    report = read(directory / "report.json")
    names = {"control"} | {f"{key}.layer{i}" for key in
                           ("short", "window", "hold1", "hold17", "hold257", "hold513") for i in (1, 2, 3)}
    if (report["rows_sha256"] != sha(directory / "rows.npz") or report["device"] != "cpu"
            or report["qualified"] is not False or set(report["cases"]) != names
            or report["reference_sha256"] != read(root_data / "roots.json")["reference_sha256"]):
        raise ValueError("Unverified inputs")
    cases = {}
    with patch.object(ti.InterpreterBuilder, "cast_impl", cast):
        root_check = roots(root_data)
        with np.load(directory / "rows.npz", allow_pickle=False) as npz:
            for name, details in report["cases"].items():
                rows = {k[len(name)+1:]: npz[k] for k in npz.files if k.startswith(name + ".")}
                result = cases[name] = execute(rows, details["exported_rows"])
                result["phase"] = details["phase"]
                if any(result["previous_mlp"][f] != details["previous"]["mlp"][f]
                       for f in ("differing", "max_abs")):
                    raise ValueError(f"Missing prior arithmetic witness in {name}")
                print(name, len(result["tokens"]),
                      {k: v for k, v in result["stages"].items() if v["bit_differences"]}, flush=True)
    totals = {}
    for case in cases.values():
        group = totals.setdefault(case["phase"], dict(tokens=0, count=0, differing=0, bit_differences=0,
                                                      reversed_gain_differences=0, previous_mlp_differences=0))
        group["tokens"] += len(case["tokens"])
        group["reversed_gain_differences"] += case["reversed_gain_differences"]
        group["previous_mlp_differences"] += case["previous_mlp"]["differing"]
        for stage in case["stages"].values():
            for field in ("count", "differing", "bit_differences"):
                group[field] += stage[field]
    for phase in ("historical", "held_out"):
        if totals[phase]["tokens"] != report["summary"][phase]["exported_rows"]:
            raise ValueError(f"Incomplete {phase} export")
    print(totals)
    save(output, dict(cases=cases, totals=totals, roots=root_check, triton=triton.__version__, numpy=np.__version__,
                      device_execution=False, reference="eager CPU Tiny Ergo", rows_sha256=report["rows_sha256"],
                      source_sha256=sha(ops.__file__), dependency_sha256=sha(ergo_fusion.__file__),
                      script_sha256=sha(__file__), adapter="BF16 widening and RNE casts",
                      metadata_sha256=sha(directory / "report.json")))
    if any(s["bit_differences"] or not s["reversed_gain_differences"] for s in totals.values()):
        raise ValueError("Review output differences and sensitivity")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("roots", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if (os.environ.get("TRITON_INTERPRET") != "1" or triton.__version__ != "3.9.0"
            or args.output.exists() or not __debug__):
        cli.error("Require TRITON_INTERPRET=1 with Triton 3.9.0, assertions and a new output")
    run(args.directory, args.roots, args.output)
