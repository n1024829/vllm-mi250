

from functools import lru_cache
from hashlib import sha256

import numpy as np

from tests.helpers import expert_candidates as candidate
from vllm_cdna2.kernels.common.reference.reference import e2m1, e4m3fn, e8m0


@lru_cache(maxsize=2)
def lookup(fmt):
    """Evaluate each allowed value/scale pair once using the independent scalar decoders."""
    lo, hi = candidate.LIMITS[fmt]
    if fmt == "nvfp4":
        q = np.array([[e2m1(b & 15), e2m1(b >> 4)] for b in range(256)])
        scales = np.array([e4m3fn(i) for i in range(lo, hi + 1)])
        values = q[None, :, :] * scales[:, None, None]
        halves = values.astype("<f2")
        np.testing.assert_array_equal(halves.astype(np.float64), values)
        return halves.view("<u4").reshape(-1, 256)
    # NaN codes are rejected at bank admission before indexing this table.
    q = np.array([e4m3fn(b) if (b & 127) != 127 else 0.0 for b in range(256)])
    scales = np.array([e8m0(i) for i in range(lo, hi + 1)])
    values = q[None, :] * scales[:, None]
    rounded = values.astype("<f4")
    np.testing.assert_array_equal(rounded.astype(np.float64), values)
    bits = rounded.view("<u4")
    if np.any(bits & 0xffff):
        raise ValueError("Inexact BF16 product")
    return (bits >> 16).astype("<u2")


def fingerprint(fmt, raw, scales):
    if not candidate.eligible(fmt, raw, scales):
        raise ValueError("Out-of-domain weight bank")
    lo = candidate.LIMITS[fmt][0]
    table = lookup(fmt)
    group = 8 if fmt == "nvfp4" else 32
    codes = raw.reshape(-1, group)
    groups = scales.reshape(-1)
    # Bounded chunks, in the exact order consumed by the device comparison.
    step = (1 << 22) // group
    digest = sha256()
    for start in range(0, len(groups), step):
        chunk = slice(start, start + step)
        decoded = table[groups[chunk, None] - lo, codes[chunk]]
        digest.update(decoded)
    return digest.hexdigest()
