"""CPU diagnostics for larger Mini prefill groups and changed-precision Ergo dots."""
import argparse
from pathlib import Path
import platform

import numpy as np

from cdna2.io import read, save, sha
from cdna2.packed import Projection
from cdna2.sample_checks import prefixes
from scripts import cpu_prefill
from scripts.expert_layout import scale_domain
from scripts.fusion_reference import bf, unpack
from scripts.prefetch_traffic import validate


def traffic(ids, formats, *, eligible=True):
    """Count logical W13+W2 bytes and executed matrix rows, ignoring caches."""
    if (ids.ndim != 3 or ids.shape[0] != len(formats) or ids.shape[2] != 8 or ids.dtype.kind not in "iu"
            or ids.size == 0 or ids.min() < 0 or ids.max() >= 128
            or (np.diff(np.sort(ids, axis=2), axis=2) == 0).any()):
        raise ValueError("Expected distinct top-eight Mini routes per token")
    hist = np.stack([np.bincount(row.ravel(), minlength=128) for row in ids])
    result = {}
    sizes = []
    for fmt in formats:
        if fmt not in ("nvfp4", "mxfp8"):
            raise ValueError("Unknown Mini format")
        p = Projection(fmt, 1, 2304, 2304 + 1152, 1)
        sizes.append(p.n * (p.k // p.pack + p.k // p.group))
    for name, rows, share in (("control", 16, 16), ("pair", 16, 32), ("fixed32", 32, 32),
                              ("fixed64", 64, 64), ("up_to_64", 16, 64)):
        if not eligible:
            rows = share = 16
        reads = ((hist + share - 1) // share).sum(1)
        executed = ((hist + rows - 1) // rows).sum() * rows
        result[name] = dict(reads=int(reads.sum()), logical_bytes=int(reads @ sizes),
                            executed_rows=int(executed), live_rows=ids.size)
    return result


def prefill(routes, target):
    arrays, _, schedule = validate(read(routes), target)
    formats = ["nvfp4" if layer < 20 else "mxfp8" for layer, _ in schedule]
    captured = {str(n): traffic(arrays[f"chunk{n}"], formats) for n in (256, 512)}
    synthetic = {}
    for length in (511, 512, 513, 1024, 3840, 4096):
        for pattern in cpu_prefill.PATTERNS:
            total = {}
            for chunk in cpu_prefill.chunks(length):
                # Repeat one deterministic layout across visits for each artificial chunk.
                flat = cpu_prefill.routes(chunk["tokens"], pattern, cpu_prefill.SEED + chunk["offset"])
                ids = np.broadcast_to(np.array(flat).reshape(-1, 8), (len(formats), chunk["tokens"], 8))
                for mode, counts in traffic(ids, formats, eligible=bool(chunk["paired"])).items():
                    row = total.setdefault(mode, {})
                    for key, n in counts.items():
                        row[key] = row.get(key, 0) + n
            synthetic[f"{pattern}_{length}"] = total
    return dict(captured=captured, synthetic=synthetic, routes_sha256=sha(routes), target_sha256=sha(target))


def int8_dot(x, raw, scales):
    """E2M1 via signed twice-values. Only for a CPU precision-change experiment."""
    if (x.dtype != np.float32 or x.ndim != 2 or not x.size or not np.isfinite(x).all() or x.shape[1] % 32
            or raw.dtype != np.uint8 or raw.ndim != 2 or not raw.size or raw.shape[1]*2 != x.shape[1]
            or scales.shape != (len(raw), x.shape[1]//32) or scales.dtype != np.uint8
            or np.any((scales < 2) | (scales > 252))):
        raise ValueError("Expected finite activations and normal-range MXFP4 groups")
    nibble = np.stack((raw & 15, raw >> 4), axis=-1).reshape(len(raw), -1, 32)
    magnitude = np.array([0, 1, 2, 3, 4, 6, 8, 12], np.int8)[nibble & 7]
    codes = np.where(nibble < 8, magnitude, -magnitude)
    blocks = x.reshape(len(x), -1, 32)
    peak = np.max(np.abs(blocks), axis=-1)
    step = peak / np.float32(127)
    if np.any((step == 0) & (peak != 0)):
        raise ValueError("INT8 activation scale underflow")
    ratio = blocks / np.where(step == 0, np.float32(1), step)[:, :, None]
    q = np.rint(ratio).clip(-127, 127).astype(np.int8)
    # Maximum absolute integer dot is 32 * 127 * 12. No rounding until scaling.
    dots = np.einsum("tgk,ngk->tng", q, codes, dtype=np.int32)
    if np.abs(dots).max() > 32 * 127 * 12:
        raise ValueError("Invalid group dot")
    terms = np.ldexp(dots.astype(np.float32) * step[:, None, :], scales.astype(np.int32)[None] - 128)
    total = np.add.accumulate(terms, axis=-1, dtype=np.float32)[:, :, -1]
    if not np.isfinite(total).all():
        raise ValueError("Non-finite INT8 study output")
    return total, q.astype(np.float32) * step[:, :, None]


def ergo(directory):
    rng = np.random.default_rng(1216)
    records = []
    for sample in prefixes(directory, 2290984, include_data=True):
        if sample["format"] != "mxfp4":
            continue
        n, k = sample["rows"], sample["columns"]
        raw = np.frombuffer(sample["packed"], np.uint8).reshape(n, k//2)
        scales = np.frombuffer(sample["scales"], np.uint8).reshape(n, k//32)
        weights = np.asarray(sample["weights"], np.float32)
        if not np.array_equal(weights, unpack(bf(weights))):
            raise ValueError("Reference MXFP4 weights are not exact BF16")
        dense = unpack(bf(rng.standard_normal((16, k), np.float32)))
        sparse = np.zeros_like(dense)
        sparse[np.arange(16), np.linspace(0, k-1, 16, dtype=int)] = 1
        cases = {}
        for name, x in (("impulse", sparse), ("dense", dense), ("outlier", dense.copy())):
            if name == "outlier":
                x[:, ::32] = 128
            got, dequant = int8_dot(x, raw, scales)
            # Compare both paths with the same ordered FP32 reference, then
            # separate activation-only changes from changed dot grouping.
            def reference(rows):
                products = rows[:, None, :] * weights[None, :, :]
                return np.add.accumulate(products, axis=-1, dtype=np.float32)[:, :, -1]

            target = reference(x)
            rounded = reference(dequant.reshape(x.shape))
            changed = int(np.count_nonzero(bf(got) != bf(target)))
            if name == "impulse" and changed:
                raise ValueError("Integer decoding, scale alignment or impulse order changed")
            cases[name] = dict(words=target.size, changed_bf16=changed,
                               activation_only=int(np.count_nonzero(bf(rounded) != bf(target))),
                               max_abs=float(np.abs(got-target).max()))
        records.append(dict(tensor=sample["tensor"], rows=n, k=k, cases=cases,
                            domain=scale_domain("mxfp4", np.bincount(scales.ravel(), minlength=256))))
    if len(records) != 2:
        raise ValueError("Expected both official Ergo projections")
    return dict(precision_change=True, manifest_sha256=sha(directory/"samples.json"), projections=records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--routes", type=Path)
    parser.add_argument("--target", type=Path)
    args = parser.parse_args()
    if (args.output.exists() or bool(args.routes) != bool(args.target)
            or not (args.samples or args.routes)):
        parser.error("Use a fresh report with --samples and/or paired --routes and --target")
    report = dict(device_execution=False, python=platform.python_version(), numpy=np.__version__,
                  source_sha256=sha(__file__), seed=1216)
    if args.routes:
        report["prefill"] = prefill(args.routes, args.target)
    if args.samples:
        report["ergo"] = ergo(args.samples)
    save(args.output, report)
