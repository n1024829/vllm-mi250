



import numpy as np

from tests.helpers import ergo_kernel_model as model
from tests.helpers.fusion_reference import bf, unpack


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
