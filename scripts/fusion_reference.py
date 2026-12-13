"""Independent NumPy reference. No imports from staged code or Triton."""
import numpy as np

from cdna2.numerics import E2M1, E4M3, FMAX, activation, route


def bf(x):
    words = np.asarray(x, np.float32).view(np.uint32)
    bits = (words + 32767 + ((words >> 16) & 1)) >> 16
    return np.where(np.isnan(x), 0x7fc0, bits).astype(np.uint16)


def unpack(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def activate(pairs, gamma, *, capped_sigmoid=False):
    raw, up = np.split(unpack(pairs).reshape(len(pairs), -1, 2), 2, axis=-1)
    gate = 4 * np.tanh(raw / 4)
    up = 25 * np.tanh(up * np.float32(1 / 25))
    sigmoid = 1 / (1 + np.exp(-(gate if capped_sigmoid else raw)))
    return (((gate * sigmoid) * up).reshape(len(pairs), -1) * gamma.reshape(-1, 1))


def nearest(x, levels):
    grid = np.array(levels, np.float32)
    mag = np.minimum(np.abs(x), grid[-1])
    hi = np.searchsorted(grid, mag).clip(0, len(grid) - 1)
    lo = (hi - 1).clip(0)
    a, b = mag - grid[lo], grid[hi] - mag
    pick = np.where((a < b) | ((a == b) & (lo % 2 == 0)), lo, hi)
    return np.copysign(grid[pick], x)


def quantize(x, nv):
    # Vector form of the architecture oracle. Preserve the rounded f64
    # reciprocal chain and the adjacent pair MAE tree for NVFP4.
    bad = ~np.isfinite(x).all(1)
    x = np.where(bad[:, None], np.float32(0), x)
    blocks = x.reshape(len(x), -1, 16 if nv else 32)
    peak = np.abs(blocks).max(-1, keepdims=True)
    if nv:
        maximum = np.abs(x).max(1)
        enc = np.minimum(1536 / maximum.astype(np.float64), FMAX).astype(np.float32)[:, None, None]
        dec = (1 / enc.astype(np.float64)).astype(np.float32)
        outer = maximum[:, None, None] * np.float32(1 / 1536)

        def candidate(factor):
            scale = nearest(peak * (enc * np.float32(factor)), E4M3)
            inv = np.minimum(1 / (scale * dec).astype(np.float64), FMAX).astype(np.float32)
            v = nearest(blocks * inv, E2M1) * scale
            err = abs(v * outer - blocks)
            while err.shape[-1] > 1:
                err = err[..., ::2] + err[..., 1::2]
            return v, err

        six, e6 = candidate(1 / 6)
        four, e4 = candidate(1 / 4)
        y = np.where(e4 < e6, four, six).reshape(x.shape)
        maximum[bad] = np.nan
        y[bad] = np.nan
        return y.astype(np.float16).view(np.uint16), maximum
    raw = peak * np.float32(1 / 448)
    scale = np.exp2(np.ceil(np.log2(np.maximum(raw.astype(np.float64), 2.0**-127)))).astype(np.float32)
    y = (nearest(blocks / scale, E4M3) * scale).reshape(x.shape)
    y[bad] = np.nan
    return bf(y), None


def scalar_check(row, nv, expected):
    values, _ = activation(row.tolist(), "nvfp4" if nv else "mxfp8")
    actual = np.array(values, np.float16).view(np.uint16) if nv else bf(values)
    np.testing.assert_array_equal(actual, expected)


def down(bits, maxima, ids):
    # Signed one-hot W2. Each of the 128 experts selects a different
    # column permutation. Unit global weight scale for NV.
    x = bits.view(np.float16).astype(np.float32) if maxima is not None else unpack(bits)
    if maxima is not None:
        x = x * (maxima[:, None] * np.float32(1 / 1536))
    order = ids.reshape(-1, 1)
    cols = (np.arange(2304) + order) % 1152
    return bf(np.take_along_axis(x, cols, axis=1) * np.where(order % 2, -1, 1).astype(np.float32))


def combine(rows, padding):
    values = unpack(rows).reshape(-1, 8, 2304)
    partials = (np.float32(0) + values[:, :4]) + values[:, 4:]
    result = np.zeros_like(partials[:, 0])
    for part in partials.transpose(1, 0, 2):
        result += part
    out = bf(result)
    out[padding] = 0
    return out


def inputs(t, seed):
    rng = np.random.default_rng(seed)
    # Repeated experts with different orders, skew and ties, full router.
    logits = rng.standard_normal((t, 128))
    logits[0] = 0
    if t > 1:
        logits[1, :8] = np.arange(1, 9)
        logits[1, 8:] = -10
    routed = [route(r.tolist(), [0.] * 128, 8, 8) for r in logits]
    ids = np.array([r[0] for r in routed])
    gamma = np.array([r[1] for r in routed], dtype=np.float32)
    pairs = bf(rng.standard_normal((8 * t, 2304), dtype=np.float32) * 5)
    pairs[0, :12] = bf([0., -0., -0., 1., 0., 0., -1, 2, 10, -30, 4, 25])
    pairs[1] = 0
    pairs[2, :8] = bf([np.inf, 2, -np.inf, 3, 5, np.inf, 1, -np.inf])
    pairs[3, 7] = bf(np.nan)
    pairs[4, :6] = bf([3.38e38, -3.38e38, 1.e-30, 1.e-7, -100, -0.])
    padding = np.arange(t) % 11 == 7
    return pairs, gamma, ids, padding
