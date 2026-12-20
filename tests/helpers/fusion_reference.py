import numpy as np


def bf(x):
    words = np.asarray(x, np.float32).view(np.uint32)
    bits = (words + 32767 + ((words >> 16) & 1)) >> 16
    return np.where(np.isnan(x), 0x7FC0, bits).astype(np.uint16)


def unpack(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)
