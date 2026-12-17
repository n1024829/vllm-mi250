"""Quark dynamic activation quantise/dequantise for packed BF16 projections."""
import triton
import triton.language as tl


@triton.jit
def _quantize(a):
    mag = tl.abs(a)
    peak = tl.max(mag, axis=1)
    exponent = ((peak.to(tl.int32, bitcast=True) + (1 << 21)) >> 23) - 2
    bits = tl.where(exponent <= 0, 0x00400000, exponent << 23)
    scale = bits.to(tl.float32, bitcast=True)[:, None]
    # Compare in input units to avoid reciprocal overflow. Endpoints alternate
    # inclusive/exclusive so halfway values always select the even code.
    q = tl.where(mag > .25 * scale, .5, 0.)
    q = tl.where(mag >= .75 * scale, 1., q)
    q = tl.where(mag > 1.25 * scale, 1.5, q)
    q = tl.where(mag >= 1.75 * scale, 2., q)
    q = tl.where(mag > 2.5 * scale, 3., q)
    q = tl.where(mag >= 3.5 * scale, 4., q)
    q = tl.where(mag > 5. * scale, 6., q)
    signed = (q * scale).to(tl.int32, bitcast=True) | (a.to(tl.int32, bitcast=True) & -2147483648)
    out = tl.where(mag < float("inf"), signed.to(tl.float32, bitcast=True), float("nan"))
    return out.to(tl.bfloat16)


@triton.jit
def qdq(X, Out, groups, BLOCK: tl.constexpr):
    group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    index = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    a = tl.load(X + index, group[:, None] < groups, other=0.).to(tl.float32)
    tl.store(Out + index, _quantize(a), group[:, None] < groups)


@triton.jit
def silu_qdq(Pairs, Out, K: tl.constexpr, BLOCK: tl.constexpr):
    """Gate and up occupy contiguous halves of each routed slot."""
    tl.static_assert(K % 32 == 0)
    row = tl.program_id(0)
    group = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    col = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    valid = group[:, None] < K // 32
    gate = tl.load(Pairs + row * (2*K) + col, valid, other=0.).to(tl.float32)
    up = tl.load(Pairs + row * (2*K) + K + col, valid, other=0.).to(tl.float32)
    product = tl.div_rn(gate, 1. + tl.exp(-gate)) * up
    # Preserve the SiLU kernel's output boundary before choosing group scales.
    a = product.to(tl.bfloat16).to(tl.float32)
    tl.store(Out + row * K + col, _quantize(a), valid)
