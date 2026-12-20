



import numpy as np

from tests.helpers.fusion_reference import bf, unpack
from vllm_cdna2.kernels.common.reference.reference import e2m1


def scale_info(s):
    if not s.size or s.dtype != np.uint8 or s.max() == 255:
        raise ValueError("Invalid E8M0 scales")
    lo, hi = int(s.min()), int(s.max())
    return dict(count=int(s.size), lo=lo, hi=hi, folded=2 <= lo and hi <= 240,
                integer=2 <= lo and hi <= 252)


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
