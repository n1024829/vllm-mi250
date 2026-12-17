"""CPU-only gfx90a builds and interpreter checks for the trained Ergo slice."""
import argparse
import mmap
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton

from cdna2 import ergo_fusion, ergo_slice, packed, packed_ops
from cdna2.io import read, save, sha


def build(output):
    from ergo_fusion_compile import compile_all
    from expert_loader_replay import compile_projection

    compile_all(output)
    fusion = read(output / "manifest.json")["objects"]
    grouped = []
    for n, k, repeat in ((4096, 8192, 8), (8192, 4096, 1)):
        p = packed.Projection("mxfp4", 256, n, k, repeat)
        for variant, aligned in (("lookup", True), ("direct", True), ("direct", False)):
            params = p.schedule(variant, aligned=aligned)
            grouped.append(compile_projection(packed_ops.grouped_mm, params, aligned=aligned))
    stats = [row["stats"] for row in grouped]
    if any(r[k] for r in fusion + stats for k in ("vgpr_spill_count", "sgpr_spill_count",
                                                  "private_segment_fixed_size")) or any(r["scratch_ops"] for r in stats):
        raise ValueError("Inspect register spills or scratch usage")
    save(output / "grouped.json", dict(device_execution=False, target="gfx90a", triton=triton.__version__,
         kernels=grouped, source=sha(packed_ops.__file__), fusion_manifest=sha(output / "manifest.json")))


def references(directory, experts):
    report = read(directory / "report.json")
    file = directory / "reference.npz"
    if (report["exact"] is not True or report["device"] != "cpu" or report["experts"] != experts
            or report["reference_sha256"] != sha(file) or report["lock_sha256"] != sha(ergo_slice.LOCK)):
        raise ValueError("Changed or unverified Ergo reference")
    arrays = {}
    with np.load(file, allow_pickle=False) as archive:
        for key, cols in dict(input=8192, ids=8, gamma=8, up=4096, activation=4096, down=8192,
                              shared_up=8192, shared_activation=8192, shared_down=8192, mlp=8192,
                              fp64_up=4096, fp64_down=8192, fp64_shared_up=8192, fp64_shared_down=8192).items():
            rows = 8 if key.removeprefix("fp64_") in ("up", "activation", "down") else 1
            dtype = {"ids": np.int64, "gamma": np.float32}.get(key, np.uint16)
            values = [archive[case + "." + key] for case in ("sparse", "tail")]
            if any(v.shape != (rows, cols) or v.dtype != dtype for v in values):
                raise ValueError(f"Bad reference layout for {key}")
            arrays[key] = np.concatenate(values)
    if any(sorted(ids.tolist()) != experts for ids in arrays["ids"]):
        raise ValueError("Reference routes outside the verified bank")
    arrays["ids"] = arrays["ids"].astype(np.int32)
    return arrays


def difference(actual, expected):
    from fusion_reference import unpack
    a, b = unpack(actual), unpack(expected)
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Invalid interpreter output or reference")
    indices = np.argwhere(a != b)
    result = dict(count=int(a.size), different=len(indices), max_abs=float(np.max(np.abs(a-b))))
    if len(indices):
        idx = tuple(indices[0])
        result["first"] = dict(index=indices[0].tolist(), expected=float(b[idx]), actual=float(a[idx]))
    return result


def sensitive(ref, name):
    """Find real output coordinates affected by accumulation precision on the reference CPU."""
    from fusion_reference import unpack
    return unpack(ref[name]) != unpack(ref["fp64_" + name])


def diagnose(ref, name, columns, values):
    """Record only the sensitive coordinates, in the original slot and output numbering."""
    from fusion_reference import unpack
    pairs = np.argwhere(sensitive(ref, name)[:, columns])
    results = []
    for row, col in pairs:
        channel = columns[col]
        results.append(dict(row=int(row), column=int(channel), eager=float(unpack(ref[name])[row, channel]),
                            fp64=float(unpack(ref["fp64_" + name])[row, channel]),
                            actual=float(unpack(values)[row, col])))
    return results


def projections(w, experts, ref, down):
    from ergo_fusion_interpret import projection
    from fusion_interpret import buf
    from fusion_reference import unpack
    from packed_check import oracle

    name = "down" if down else "up"
    a = ref["activation" if down else "input"]
    ids = ref["ids"]
    p = packed.Projection("mxfp4", 256, ref[name].shape[1], a.shape[1], 1 if down else 8)
    route = [buf(np.array(v, np.int32)) for v in packed.align(ids.ravel().tolist(), 0, 256)]
    # Preserve the original expert offsets, including IDs above 127. Touch just the sampled rows.
    storage = mmap.mmap(-1, int(np.prod(p.weight_shape)))
    data = np.ndarray(p.weight_shape, np.uint8, buffer=storage)
    scale = np.zeros(p.scale_shape, np.uint8)
    results, diagnostics = {}, {}
    samples = [(str(start), np.arange(start, start + 32)) for start in (0, p.n // 2, p.n - 32)]
    special = np.flatnonzero(sensitive(ref, name).any(0))
    if len(special):
        if len(special) > 32:
            raise ValueError("Review additional sensitive columns")
        samples.append(("sensitive", np.pad(special, (0, 32-len(special)), mode="edge")))
    for label, tile in samples:
        # Repack these output rows at the start of each expert. Keep full K and bank strides.
        data[experts, :32] = w[name + "_proj"][:, tile]
        scale[experts, :32] = w[name + "_proj_scale"][:, tile]
        small = packed.Projection("mxfp4", 256, 32, p.k, p.repeat)
        ordered = oracle(small, ids.ravel(), unpack(a), None, (data[:, :32], scale[:, :32], None, None))
        for variant in ("direct", "lookup"):
            out = np.full((ids.size + 1, p.n), 0x7fc0, np.uint16)
            packed_ops.grouped_mm[(8, 1)](buf(a, True), buf(data), buf(scale), None, None, None, *route,
                                          buf(out, True), ids.size, **p.schedule(variant))
            if not (out[-1] == 0x7fc0).all() or not (out[:, 32:] == 0x7fc0).all():
                raise ValueError("Grouped write outside tile")
            np.testing.assert_array_equal(out[:-1, :32], ordered)
            if label == "sensitive":
                diagnostics[variant] = diagnose(ref, name, special, out[:-1, :len(special)])
            else:
                results[f"{label}-{variant}"] = difference(out[:-1, :32], ref[name][:, tile])
        tiles = (len(special) + 7) // 8 if label == "sensitive" else 1
        for fused in ([False] if down else [False, True]):
            actual = projection(a, data, scale, ids, down=down, fused=fused, tiles=tiles).reshape(ids.size, p.n)
            expected = ref["activation" if fused else name]
            if not (actual[:, tiles*8:] == 0x7fc0).all():
                raise ValueError("Matvec write outside tile")
            if label == "sensitive" and not fused:
                diagnostics["matvec"] = diagnose(ref, name, special, actual[:, :len(special)])
            else:
                results[f"{label}-matvec-{fused}"] = difference(actual[:, :8], expected[:, tile[:8]])
    return results, diagnostics


def interpret(root, directory, output):
    from ergo_fusion_interpret import merge, shared
    from fusion_interpret import cast, ti
    from prefill_interpret import dot

    w, experts = ergo_slice.arrays(root)
    ref = references(directory, experts)
    case = dict(routes=np.searchsorted(experts, ref["ids"]).astype(np.int32), gamma=ref["gamma"],
                scale=w["expert_output_norm.scale"], other=w["shared_expert_output_norm.scale"])
    checks, diagnostics = {}, {}
    with (patch.object(ti.InterpreterBuilder, "cast_impl", cast),
          patch.object(ti.InterpreterBuilder, "create_dot", dot)):
        for name in ("up", "down"):
            checks[name], diagnostics[name] = projections(w, experts, ref, name == "down")
            print("Checked", name, flush=True)
        for src, proj, dest in (("input", "up", "shared_up"), ("input", "up", "shared_activation"),
                                ("shared_activation", "down", "shared_down")):
            matrix = w["shared_" + proj + "_proj"]
            a = shared(ref[src], matrix, fused=dest == "shared_activation", tiles=1)
            if not (a[:, 128:] == 0x7fc0).all():
                raise ValueError("Shared write outside tile")
            checks[dest] = difference(a[:, :128], ref[dest][:, :128])
            if dest != "shared_activation":
                cols = np.flatnonzero(sensitive(ref, dest).any(0))
                if len(cols):
                    if len(cols) > 128:
                        raise ValueError("Review additional sensitive shared columns")
                    scratch = np.zeros_like(matrix)
                    scratch[:, :len(cols)] = matrix[:, cols]
                    actual = shared(ref[src], scratch, tiles=1)
                    diagnostics[dest] = diagnose(ref, dest, cols, actual[:, :len(cols)])
        for ordered in (False, True):
            result = merge(ref["down"], ref["shared_down"], case, ordered=ordered)
            checks[f"merge-{ordered}"] = difference(result, ref["mlp"])
    save(output, dict(
        device_execution=False, serving=False, triton=triton.__version__, numpy=np.__version__,
        source=sha(__file__), grouped=sha(packed_ops.__file__), fusion=sha(ergo_fusion.__file__),
        cpu_report=sha(directory / "report.json"), grouped_vs_ordered_numpy="exact", vs_eager=checks,
        sensitive=diagnostics,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compile", "interpret"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--cpu", type=Path)
    args = parser.parse_args()
    replay = args.mode == "interpret"
    if (not __debug__ or triton.__version__ != "3.9.0" or args.output.exists()
            or os.environ.get("TRITON_INTERPRET") != str(int(replay))):
        parser.error("Use Triton 3.9.0, matching TRITON_INTERPRET and a fresh output")
    if replay:
        if not args.weights or not args.cpu:
            parser.error("Interpreter requires --weights and --cpu")
        interpret(args.weights, args.cpu, args.output)
    else:
        build(args.output)
