"""Offline-only alternative table addressing for the Mini activation screen."""
import numpy as np
import triton
import triton.language as tl


def pack(table):
    """Validate lossless reconstruction on this math library, including NaNs."""
    if table.shape != (2, 65536) or table.dtype != np.float32:
        raise ValueError("Bad dense table")
    signs = table.reshape(2, 2, 32768)
    data = np.concatenate([signs[:, :, :0x480], signs[:, :, 0x3000:0x4381],
                           signs[:, :, 0x7f81:]], axis=2)
    # Independent inverse map. Keep the lowest exponents explicit for
    # subnormal effects. From 2^-119 to 2^-31 reuse a single binade.
    expanded = np.empty_like(signs).view(np.int32)
    bins = data.view(np.int32)
    expanded[:, :, :0x400] = bins[:, :, :0x400]
    for exponent in range(8, 96):
        expanded[:, :, exponent*128:(exponent+1)*128] = bins[:, :, 0x400:0x480] + ((exponent-8) << 23)
    expanded[:, :, 0x3000:0x4380] = bins[:, :, 0x480:0x1800]
    expanded[:, :, 0x4380:0x7f81] = bins[:, :, 0x1800:0x1801]
    expanded[:, :, 0x7f81:] = bins[:, :, 0x1801:]
    wrong = np.argwhere(signs.view(np.int32) != expanded)
    if len(wrong):
        factor, sign, mag = map(int, wrong[0])
        raise ValueError(f"Cannot compress factor {factor}, word {hex(sign*32768+mag)}")
    return data.reshape(-1)


@triton.jit
def _compact_lookup(Table, word, active):
    mag = word & 32767
    # Keep both signs, all NaN payloads and every unsaturated cap entry.
    high = tl.where(mag > 0x7f80, mag - 0x6780, tl.minimum(mag, 0x4380) - 0x2b80)
    low = tl.where(mag < 0x400, mag, 0x400 + (mag & 127))
    offset = tl.where(mag < 0x3000, low, high) + (word >> 15) * 0x1880
    raw = tl.load(Table + offset, active, other=0.0)
    delta = tl.where((mag >= 0x400) & (mag < 0x3000), (mag & 0x7f80) - 0x400, 0)
    return (raw.to(tl.int32, bitcast=True) + (delta << 16)).to(tl.float32, bitcast=True)


@triton.jit
def _mini_activation(Pairs, Gamma, Table, row, K: tl.constexpr, B: tl.constexpr):
    col = tl.arange(0, B)
    pair = tl.load(Pairs + row * K + col, col < K, other=0)
    gate = _compact_lookup(Table, pair & 65535, col < K)
    up = _compact_lookup(Table + 0x3100, (pair >> 16) & 65535, col < K)
    gamma = tl.load(Gamma + row)
    return ((gate * up) * gamma).to(tl.bfloat16)


@triton.jit
def _check_lookup(Table, Out, B: tl.constexpr):
    word = tl.program_id(0) * B + tl.arange(0, B)
    factor = tl.program_id(1)
    value = _compact_lookup(Table + factor * 0x3100, word, word < 65536)
    tl.store(Out + factor * 65536 + word, value)
