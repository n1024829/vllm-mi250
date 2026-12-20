import numpy as np

from vllm_cdna2.kernels.common.nvfp4.packed import Projection


def traffic(ids, formats, *, eligible=True):
    """Count logical W13+W2 bytes and executed matrix rows, ignoring caches."""
    if (
        ids.ndim != 3
        or ids.shape[0] != len(formats)
        or ids.shape[2] != 8
        or ids.dtype.kind not in "iu"
        or ids.size == 0
        or ids.min() < 0
        or ids.max() >= 128
        or (np.diff(np.sort(ids, axis=2), axis=2) == 0).any()
    ):
        raise ValueError("Expected distinct top-eight Mini routes per token")
    hist = np.stack([np.bincount(row.ravel(), minlength=128) for row in ids])
    result = {}
    sizes = []
    for fmt in formats:
        if fmt not in ("nvfp4", "mxfp8"):
            raise ValueError("Unknown Mini format")
        p = Projection(fmt, 1, 2304, 2304 + 1152, 1)
        sizes.append(p.n * (p.k // p.pack + p.k // p.group))
    for name, rows, share in (
        ("control", 16, 16),
        ("pair", 16, 32),
        ("fixed32", 32, 32),
        ("fixed64", 64, 64),
        ("up_to_64", 16, 64),
    ):
        if not eligible:
            rows = share = 16
        reads = ((hist + share - 1) // share).sum(1)
        executed = ((hist + rows - 1) // rows).sum() * rows
        result[name] = dict(
            reads=int(reads.sum()),
            logical_bytes=int(reads @ sizes),
            executed_rows=int(executed),
            live_rows=ids.size,
        )
    return result


def int8_dot(x, raw, scales):
    """E2M1 via signed twice-values. Only for a CPU precision-change experiment."""
    if (
        x.dtype != np.float32
        or x.ndim != 2
        or not x.size
        or not np.isfinite(x).all()
        or x.shape[1] % 32
        or raw.dtype != np.uint8
        or raw.ndim != 2
        or not raw.size
        or raw.shape[1] * 2 != x.shape[1]
        or scales.shape != (len(raw), x.shape[1] // 32)
        or scales.dtype != np.uint8
        or np.any((scales < 2) | (scales > 252))
    ):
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
