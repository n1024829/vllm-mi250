"""Offline only. Check Mini's scale domain and an exactly reversible tile layout."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import platform
import struct

import numpy as np

from cdna2.io import save, sha
from cdna2.models import MINI, checkpoint_check, checkpoint_identity, models
from cdna2.packed import Projection
from cdna2.reference import E2M1


def geometry(p):
    """Each tile holds 32 rows of packed codes, then those rows' scale bytes."""
    bk = 128 if p.fmt == "nvfp4" else 64
    if p.fmt not in ("nvfp4", "mxfp4", "mxfp8") or p.k % bk or p.n % 32:
        raise ValueError("Require complete tiles and a supported scale contract")
    return (p.experts, p.n // 32, p.k // bk), 32 * bk // p.pack, 32 * bk // p.group


def check_bytes(x, shape):
    if (not isinstance(x, np.ndarray) or x.dtype != np.uint8
            or x.shape != shape or not x.flags.c_contiguous):
        raise ValueError(f"Expected contiguous uint8 {shape}")


def tile(p, w, s):
    grid, codes, scales = geometry(p)
    result = np.empty((*grid, codes + scales), np.uint8)
    for raw, shape, dst in ((w, p.weight_shape, result[..., :codes]),
                            (s, p.scale_shape, result[..., codes:])):
        check_bytes(raw, shape)
        dst.reshape(*grid, 32, -1)[:] = raw.reshape(grid[0], grid[1], 32, grid[2], -1).swapaxes(2, 3)
    return result


def untile(p, data):
    grid, codes, scales = geometry(p)
    check_bytes(data, (*grid, codes + scales))

    def restore(part, shape):
        rows = part.reshape(*grid, 32, -1).swapaxes(2, 3)
        return np.ascontiguousarray(rows.reshape(shape))

    return restore(data[..., :codes], p.weight_shape), restore(data[..., codes:], p.scale_shape)


def fingerprint(p):
    """Four impulses identify every output column uniquely, even across 128-wide tiles."""
    if p.experts != 1 or p.n > 7**4 or p.k < 128 or p.fmt not in ("nvfp4", "mxfp8"):
        raise ValueError("Expected a single Mini expert with up to 2401 columns and K >= 128")
    nv = p.fmt == "nvfp4"
    w = np.zeros(p.weight_shape, np.uint8)
    x = np.zeros((4, p.k), np.float16 if nv else np.uint16)
    j = np.arange(p.n)
    # Gaps between scale bands exceed the range of nonzero E2M1 magnitudes.
    # Each signed and scaled digit still identifies its base-seven digit.
    powers = (((j[:, None] + np.arange(p.k // p.group)) % 3) - 1) * 4
    s = (56 + 8 * powers if nv else 127 + powers).astype(np.uint8)[None, :, :]
    response = []
    for i, col in enumerate((0, 31, 64, p.k-1)):
        x[i, col] = 1 if nv else 0x3f80
        digit = 1 + j // (7**i) % 7
        sign = (j + i) % 2
        if nv:
            w[0, :, col//2] = (digit + sign * 8) << (4 * (col % 2))
        else:
            w[0, :, col] = np.array([0, 48, 56, 60, 64, 68, 72, 76])[digit] + sign * 128
        exact = np.ldexp(np.asarray(E2M1)[digit] * (1-2*sign), powers[:, col // p.group])
        # All these exact powers and small dyadics are representable in BF16.
        response.append((exact.astype(np.float32).view(np.uint32) >> 16).astype(np.uint16))
    return x, w, s, np.stack(response)


def scale_domain(fmt, counts):
    """Conservative bound for finite weight codes at the input to the dot.

    E4M3FN spans 2**-9..448 and E2M1 spans 2**-1..6 excluding zero.
    Only claim normal-or-zero BF16 for exponents satisfying BOTH extrema.
    """
    used = np.flatnonzero(counts)
    if counts.shape != (256,) or not len(used) or np.any(counts < 0):
        raise ValueError("Expected a nonempty byte histogram")
    result = dict(groups=int(counts.sum()), first=int(used[0]), last=int(used[-1]),
                  distinct=len(used), zero_byte=int(counts[0]))
    if fmt == "nvfp4":
        # E2M1 times E4M3FN spans 2**-10..2688. Row/expert factors follow MFMA.
        return dict(result, negative=int(counts[129:255].sum()), negative_zero=int(counts[128]),
                    invalid=int(counts[127] + counts[255]), possible_underflow=0, possible_overflow=0)
    low, high = {"mxfp8": (10, 246), "mxfp4": (2, 252)}[fmt]
    return dict(result, invalid=int(counts[255]), possible_underflow=int(counts[:low].sum()),
                possible_overflow=int(counts[high+1:255].sum()))


def audit_bank(p, w, s):
    """Stream one expert at a time. No transformed checkpoint is saved."""
    check_bytes(w, p.weight_shape)
    check_bytes(s, p.scale_shape)
    one = Projection(p.fmt, 1, p.n, p.k, p.repeat)
    hist = np.zeros(256, np.int64)
    codes, scales, derived = sha256(), sha256(), sha256()
    negative_zero = nonfinite = 0
    for i in range(p.experts):
        a, b = w[i:i+1], s[i:i+1]
        hist += np.bincount(b.ravel(), minlength=256)
        if p.pack == 2:
            negative_zero += np.count_nonzero((a & 15) == 8) + np.count_nonzero((a >> 4) == 8)
        else:
            negative_zero += np.count_nonzero(a == 128)
            nonfinite += np.count_nonzero((a & 127) == 127)
        t = tile(one, a, b)
        rw, rs = untile(one, t)
        if t.nbytes != a.nbytes + b.nbytes or not np.array_equal(a, rw) or not np.array_equal(b, rs):
            raise ValueError(f"Layout is not lossless at expert {i}")
        codes.update(a)
        scales.update(b)
        derived.update(t)
    return dict(projection=vars(p), bytes=w.nbytes + s.nbytes,
                scales=scale_domain(p.fmt, hist), negative_zero_codes=int(negative_zero),
                nonfinite_codes=int(nonfinite), codes_sha256=codes.hexdigest(),
                scales_sha256=scales.hexdigest(), tiled_sha256=derived.hexdigest())


def audit_mini(checkpoint):
    before = checkpoint_identity(checkpoint)
    if errors := checkpoint_check(checkpoint, hash_weights=True):
        raise ValueError(errors)
    model = models()[MINI]
    name, = [f for f in model["files"] if f["name"].startswith("model-") and f["name"].endswith(".safetensors")]
    path = checkpoint / name["name"]
    with path.open("rb") as stream:
        length, = struct.unpack("<Q", stream.read(8))
        header = json.loads(stream.read(length))

    def array(key, shape, dtype):
        meta = header[key]
        start, stop = meta["data_offsets"]
        if tuple(meta["shape"]) != shape or stop-start != np.prod(shape) or meta["dtype"] != dtype:
            raise ValueError(f"Unexpected Mini tensor {key}")
        return np.memmap(path, np.uint8, "r", 8 + length + start, shape=shape)

    results = {}
    for layer in range(24):
        nv = layer < 20
        for proj, k, repeat in (("w13", 2304, 8), ("w2", 1152, 1)):
            p = Projection("nvfp4" if nv else "mxfp8", 128, 2304, k, repeat)
            key = f"model.llm.layers.{layer}.mlp.experts.{proj}_weight"
            w = array(key, p.weight_shape, "U8" if nv else "F8_E4M3")
            s = array(key + "_scale", p.scale_shape, "F8_E4M3" if nv else "U8")
            results[key] = audit_bank(p, w, s)
            print(key, results[key]["scales"], flush=True)
    if before != checkpoint_identity(checkpoint):
        raise ValueError("Mini changed during audit")
    return dict(checkpoint_sha256=name["sha256"], banks=results, device_execution=False,
                python=platform.python_version(), numpy=np.__version__, script_sha256=sha(__file__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh report path")
    save(args.output, audit_mini(args.checkpoint))
