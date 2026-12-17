"""Stream all trained Ergo rows through the matvec and shared kernel reduction orders."""
import argparse
from pathlib import Path

import numpy as np

from cdna2 import ergo_shard as shard, ergo_slice
from cdna2.io import read, save, sha
from cdna2.reference import e2m1
from scripts.ergo_full_audit import LENGTHS, audit
from scripts.fusion_reference import bf, unpack


def weights(directory):
    """Use only after audit() has authenticated the entire file and checked its header."""
    dtypes = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8}
    return {t["tensor"].removeprefix(ergo_slice.PREFIX):
            np.memmap(directory / shard.FILE, mode="r", offset=t["offset"],
                      dtype=dtypes[t["dtype"]], shape=tuple(t["shape"])) for t in shard.tensors()}


def scale_info(s):
    if not s.size or s.dtype != np.uint8 or s.max() == 255:
        raise ValueError("Invalid E8M0 scales")
    lo, hi = int(s.min()), int(s.max())
    return dict(count=int(s.size), lo=lo, hi=hi, folded=2 <= lo and hi <= 240,
                integer=2 <= lo and hi <= 252)


def reference(run, name):
    t = LENGTHS[name]
    path = run / (name + ".npz")
    if sha(path) != read(run / "report.json")["cases"][name]["reference_sha256"]:
        raise ValueError("Changed CPU archive")
    with np.load(path, allow_pickle=False) as z:
        data = {key: z[key] for key in z.files}
    for key, shape in dict(input=(t, 8192), ids=(t, 8), gamma=(t, 8), up=(8*t, 4096),
                           activation=(8*t, 4096), down=(8*t, 8192), shared_up=(t, 8192),
                           shared_activation=(t, 8192), shared_down=(t, 8192), mlp=(t, 8192)).items():
        a = data[key]
        dtype = {"ids": np.int64, "gamma": np.float32}.get(key, np.uint16)
        if a.shape != shape or a.dtype != dtype or not a.flags.c_contiguous:
            raise ValueError(f"Bad layout in {name}.{key}")
        if dtype == np.uint16 and not np.isfinite(unpack(a)).all():
            raise ValueError("Nonfinite BF16 data")
    ids = data["ids"]
    if ids.min() < 0 or ids.max() >= 256 or not np.isfinite(data["gamma"]).all():
        raise ValueError("Invalid routing")
    data["ids"] = ids.astype(np.int32)
    return data


def difference(actual, target):
    if actual.shape != target.shape or actual.dtype != np.uint16 or target.dtype != np.uint16:
        raise ValueError("Unexpected BF16 comparison")
    x, y = unpack(actual), unpack(target)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite result")
    delta = x - y
    return dict(words=int(x.size), bit_different=int((actual != target).sum()),
                different=int((x != y).sum()), max_abs=float(abs(delta).max()),
                squared_error=float(np.square(delta, dtype=np.float64).sum()),
                squared_target=float(np.square(y, dtype=np.float64).sum()))


def wave128(products):
    """Sequential stripes over K, then distances 8,4,2,1 within each group of 16."""
    stripes = products.reshape(len(products), -1, 128)
    acc = np.zeros_like(stripes[:, 0])
    for i in range(stripes.shape[1]):
        acc += stripes[:, i]
    groups = acc.reshape(-1, 8, 16)
    for d in (8, 4, 2, 1):
        groups = groups[..., :d] + groups[..., d:]
    while groups.shape[1] > 1:
        groups = groups[:, ::2] + groups[:, 1::2]
    return groups[:, 0, 0]


# Independent scalar E2M1 table. Broadcast one exact power of two per 16 bytes.
PAIRS = np.array([[e2m1(b & 15), e2m1(b >> 4)] for b in range(256)], np.float32)
SCALES = np.exp2(np.arange(-127, 128, dtype=np.float32))


def expert(x, raw, scales):
    n, half = raw.shape
    out = np.empty(n, np.float32)
    for start in range(0, n, 128):
        block = slice(start, start + 128)
        w = PAIRS[raw[block]].reshape(-1, half // 16, 32)
        w *= SCALES[scales[block], None]
        w = w.reshape(-1, 2 * half)
        w *= x
        out[block] = wave128(w)
    return bf(out)


def shared(x, matrix):
    """Replicate the adjacent-pair tree in ergo_fusion.shared for every column."""
    out = np.zeros((len(x), matrix.shape[1]), np.float32)
    for start in range(0, len(matrix), 64):
        w = unpack(matrix[start:start + 64])
        for row, a in enumerate(x[:, start:start + 64]):
            y = a[:, None] * w
            y = y[::2] + y[1::2]
            for group in y[::2] + y[1::2]:
                out[row] += group
    return bf(out)


def relu2(words):
    return bf(np.square(np.maximum(unpack(words), 0)))


def run(directory, cpu, output):
    output.mkdir(parents=True, exist_ok=False)
    source = sha(__file__)
    evidence = audit(directory, cpu)
    w = weights(directory)
    scales = {k: scale_info(v) for k, v in w.items() if k.endswith("_scale")}
    print("Verified", scales, flush=True)
    report = dict(audit=evidence, scales=scales, device_execution=False, numpy=np.__version__,
                  model=source, cases={})
    for name in LENGTHS:
        ref = reference(cpu, name)
        ids = ref["ids"].ravel()
        x = unpack(ref["input"])
        # The 17 copies have already been checked byte-for-byte by audit.
        copies = len(x) if name == "repeated" else 1
        if copies > 1:
            ids, x = ids[:8], x[:1]
        values = {}
        for key, a, repeat in (("up", x, 8), ("down", None, 1)):
            if a is None:
                a = unpack(values["activation"])
            raw, s = w[key + "_proj"], w[key + "_proj_scale"]
            out = np.empty((len(ids), raw.shape[1]), np.uint16)
            for i in np.argsort(ids):
                out[i] = expert(a[i // repeat], raw[ids[i]], s[ids[i]])
            values[key] = out
            if key == "up":
                values["activation"] = relu2(out)
            print(name, key, len(ids), flush=True)
        values["shared_up"] = shared(x, w["shared_up_proj"])
        values["shared_activation"] = relu2(values["shared_up"])
        values["shared_down"] = shared(unpack(values["shared_activation"]), w["shared_down_proj"])
        if copies > 1:
            values = {k: np.tile(v, (copies, 1)) for k, v in values.items()}
        checks = {k: difference(v, ref[k]) for k, v in values.items()}
        path = output / (name + ".npz")
        np.savez(path, **values)
        report["cases"][name] = dict(sha256=sha(path), computed_slots=len(ids), checks=checks)
        print(name, {k: v["different"] for k, v in checks.items()}, flush=True)
    if source != sha(__file__):
        raise ValueError("Model changed during execution")
    save(output / "model.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("directory", "cpu", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    run(args.directory, args.cpu, args.output)
