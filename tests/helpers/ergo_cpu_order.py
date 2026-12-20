"""Full-width check of the desktop AVX2 BF16 reduction orders, using NumPy only."""
import argparse
from pathlib import Path

import numpy as np

from cdna2.io import save, sha
from scripts import ergo_kernel_model as model
from scripts.fusion_reference import bf, unpack


def serial(x, axis):
    terms = np.moveaxis(x, axis, 0)
    acc = np.zeros_like(terms[0])
    for term in terms:
        acc += term
    return acc


def routed(x, raw, s):
    """Four lanes per output, independent of the 128-lane wave implementation."""
    out = np.empty(len(raw), np.float32)
    for start in range(0, len(raw), 64):
        tile = slice(start, start + 64)
        words = model.PAIRS[raw[tile]].reshape(-1, len(x) // 32, 32)
        words *= model.SCALES[s[tile], None]
        products = words.reshape(-1, len(x))
        products *= x
        lanes = products.reshape(-1, len(x)//4, 4)
        np.add.accumulate(lanes, axis=1, out=lanes)
        out[tile] = serial(lanes[:, -1], -1)
    return bf(out)


def shared(x, matrix):
    """64 interleaved lanes, fold at 32, 16 and 8 then add the last eight serially."""
    out = np.empty((len(x), matrix.shape[1]), np.float32)
    for start in range(0, matrix.shape[1], 512):
        tile = slice(start, start + 512)
        w = unpack(matrix[:, tile])
        for row, data in enumerate(x):
            products = data[:, None] * w
            lanes = serial(products.reshape(-1, 64, w.shape[1]), 0)
            for half in (32, 16, 8):
                lanes = lanes[:half] + lanes[half:]
            out[row, tile] = serial(lanes, 0)
    return bf(out)


def inverse(x):
    blocks = (x*x).reshape(len(x), 16, 16, 4, 8)
    total = serial(serial(serial(serial(blocks, 2), 1), 1), 1)
    return 1 / np.sqrt(total / np.float32(8192) + np.float32(1e-12))


def norm(words, scale):
    x = unpack(words)
    return bf(x * inverse(x)[:, None] * scale)


def run(directory, cpu, output):
    audit = model.audit(directory, cpu)
    w = model.weights(directory)
    results = {}
    for name in model.LENGTHS:
        ref = model.reference(cpu, name)
        copies = len(ref["ids"]) if name == "repeated" else 1
        rows = len(ref["ids"]) // copies
        x, ids = unpack(ref["input"][:rows]), ref["ids"][:rows].ravel()
        actual = {}
        for stage in ("up", "down"):
            raw, scales = w[stage + "_proj"], w[stage + "_proj_scale"]
            a = np.repeat(x, 8, axis=0) if stage == "up" else unpack(actual["activation"])
            result = np.empty((len(ids), raw.shape[1]), np.uint16)
            for slot in np.argsort(ids):
                result[slot] = routed(a[slot], raw[ids[slot]], scales[ids[slot]])
            actual[stage] = result
            if stage == "up":
                actual["activation"] = model.relu2(result)
            print(name, stage, len(ids), flush=True)
        actual["shared_up"] = shared(x, w["shared_up_proj"])
        actual["shared_activation"] = model.relu2(actual["shared_up"])
        actual["shared_down"] = shared(unpack(actual["shared_activation"]), w["shared_down_proj"])
        actual["shared"] = norm(actual["shared_down"], w["shared_expert_output_norm.scale"])
        actual["norm"] = norm(actual["down"], w["expert_output_norm.scale"][ids])
        terms = unpack(actual["norm"]).reshape(rows, 8, -1) * ref["gamma"][:rows, :, None]
        actual["routed"] = bf(serial(terms, 1))
        actual["mlp"] = bf(unpack(actual["routed"]) + unpack(actual["shared"]))
        checks = {k: model.difference(np.tile(v, (copies, 1)), ref[k]) for k, v in actual.items()}
        print(name, {key: c["different"] for key, c in checks.items()}, flush=True)
        results[name] = dict(checks=checks, computed_slots=len(ids))
    save(output, dict(device_execution=False, numpy=np.__version__, source=sha(__file__),
                      helpers=sha(model.__file__), audit=audit, cases=results))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "cpu", "output"):
        cli.add_argument(name, type=Path)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Choose a fresh output")
    run(args.directory, args.cpu, args.output)
