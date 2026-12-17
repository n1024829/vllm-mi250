"""Quark dynamic activation quantise/dequantise for packed BF16 projections."""
import triton
import triton.language as tl


@triton.jit
def qdq(X, Out, groups, BLOCK: tl.constexpr):
    group = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    index = group[:, None] * 32 + tl.arange(0, 32)[None, :]
    a = tl.load(X + index, group[:, None] < groups, other=0.).to(tl.float32)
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
    tl.store(Out + index, out.to(tl.bfloat16), group[:, None] < groups)
