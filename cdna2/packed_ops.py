# SPDX-License-Identifier: Apache-2.0
# Adapted from plugin/cdna2_inkling/ops/cdna2.py and the Mini loader experiments.
"""Shared Triton grouped projections. Import only on a device or in the offline tests."""
import triton
import triton.language as tl


@triton.jit
def _e4m3(raw, LOOKUP: tl.constexpr):
    u = raw.to(tl.int32)
    mag = u & 127
    if LOOKUP:
        # FP16 exponent rebias, including E4M3FN subnormals.
        bits = (mag << 7) | ((u & 128) << 8)
        value = bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32) * 256.
    else:
        m = mag & 7
        e = mag >> 3
        power = ((e + 120) << 23).to(tl.float32, bitcast=True)
        pos = tl.where(e == 0, m * (1. / 512), power * (1. + m * .125))
        value = tl.where((u & 128) != 0, -pos, pos)
    return tl.where(mag == 127, float("nan"), value)


@triton.jit
def _e2m1(raw, BN: tl.constexpr, BK: tl.constexpr, LOOKUP: tl.constexpr):
    code = tl.reshape(tl.join(raw & 15, raw >> 4), (BN, BK)).to(tl.int32)
    mag = code & 7
    if LOOKUP:
        # 0xC8643210 encodes twice the eight positive E2M1 magnitudes.
        value = ((-932957680 >> (mag * 4)) & 15).to(tl.float32) * .5
    else:
        value = tl.where(mag < 4, mag * .5, tl.where(mag < 6, mag - 2., 2. * mag - 8.))
    return tl.where(code < 8, value, -value)


@triton.jit
def _decode(raw, s, FMT: tl.constexpr, VARIANT: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    if VARIANT == "packed":
        # Mini verifier's two nibbles per word. Requires FP16 denormal support.
        tl.static_assert(FMT == "nvfp4" or FMT == "quark_mxfp4")
        pair = raw.to(tl.uint32) * 0x1001
        bits = ((pair & 0x00070007) << 9) | ((pair & 0x00080008) << 12)
        joined = tl.join(bits.to(tl.uint16), (bits >> 16).to(tl.uint16))
        q0 = tl.reshape(joined, (BN, BK)).to(tl.float16, bitcast=True)
        u = s.to(tl.int32)
        q = q0 * tl.full((), 16384., tl.float16)
        if FMT == "quark_mxfp4":
            # Restore E2M1 before applying the scale so even the largest
            # E8M0 exponents work. Code 0 is 2^-127 and 255 is reserved.
            exp = tl.where(u == 0, 0x00400000, tl.where(u == 255, 0x7fc00000, u << 23))
            scale = exp.to(tl.float32, bitcast=True)
            q = q.to(tl.float32)
        else:
            sb = tl.where((u & 127) == 127, 0x7e00, (u & 127) << 7) | ((u & 128) << 8)
            scale = sb.to(tl.uint16).to(tl.float16, bitcast=True) * tl.full((), 256., tl.float16)
    else:
        if FMT == "mxfp8":
            q = _e4m3(raw, VARIANT == "lookup")
        else:
            q = _e2m1(raw, BN, BK, VARIANT == "lookup")
        if FMT == "nvfp4":
            scale = _e4m3(s, False)
        else:
            exponent = s.to(tl.int32)
            power = (exponent << 23).to(tl.float32, bitcast=True)
            finite = tl.where(exponent == 0, tl.full((), 2.**-127, tl.float32), power)
            scale = tl.where(exponent == 255, float("nan"), finite)
    group: tl.constexpr = 16 if FMT == "nvfp4" else 32
    values = tl.reshape(q, (BN, BK // group, group)) * scale[:, :, None]
    if FMT == "nvfp4":
        return tl.reshape(values, (BN, BK)).to(tl.float16)
    elif FMT == "quark_mxfp4" and VARIANT == "packed":
        # Finite products are exact BF16, including the tiny powers of
        # two. Extract the upper word without a rounding sequence.
        top = values.to(tl.uint32, bitcast=True) >> 16
        return tl.reshape(top.to(tl.uint16), (BN, BK)).to(tl.bfloat16, bitcast=True)
    else:
        return tl.reshape(values, (BN, BK)).to(tl.bfloat16)


@triton.jit
def grouped_mm(A, W, S, RowMax, WeightMax, Den, Sorted, Experts, Padded, Out, R,
               FMT: tl.constexpr, E: tl.constexpr, K: tl.constexpr, N: tl.constexpr,
               REPEAT: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               VARIANT: tl.constexpr):
    tl.static_assert(FMT == "nvfp4" or FMT == "mxfp4"
                     or FMT == "mxfp8" or FMT == "quark_mxfp4")
    tl.static_assert(VARIANT == "lookup" or VARIANT == "direct" or VARIANT == "packed")
    group: tl.constexpr = 16 if FMT == "nvfp4" else 32
    pack: tl.constexpr = 1 if FMT == "mxfp8" else 2
    tl.static_assert(K % group == 0 and BK % group == 0 and BM == 16)
    block = tl.program_id(0)
    if Sorted is not None:
        if block * BM >= tl.load(Padded):
            return
    expert = tl.load(Experts + block).to(tl.int64)
    if (expert < 0) | (expert >= E):
        return
    if Sorted is None:
        # One token, one program per top-four route, in the original order.
        # Preserve the same dot and gain order as the grouped projection.
        tl.static_assert(FMT == "quark_mxfp4" and Padded is None)
        slot = tl.full((BM,), 0, tl.int64) + block
        valid = (tl.arange(0, BM) == 0) & (slot < R)
    else:
        slot = tl.load(Sorted + block * BM + tl.arange(0, BM)).to(tl.int64)
        valid = (slot >= 0) & (slot < R)
    src = slot // REPEAT
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    # Widen before forming the bank offset. Each full Ergo bank is 4 GiB.
    row = expert * N + n[:, None]
    # Quark uses RowMax for optional FP32 route gains. Inkling scales after the dot.
    acc = tl.full((BM, BN), 0., tl.float32)
    for start in range(0, K, BK):
        col = start + tl.arange(0, BK)
        pos = start // pack + tl.arange(0, BK // pack)
        idx = start // group + tl.arange(0, BK // group)
        if K % BK == 0 and N % BN == 0:
            a = tl.load(A + src[:, None] * K + col[None, :], valid[:, None], other=0)
            raw = tl.load(W + row * (K // pack) + pos[None, :])
            s = tl.load(S + row * (K // group) + idx[None, :])
        else:
            a = tl.load(A + src[:, None] * K + col[None, :], valid[:, None] & (col[None, :] < K), other=0)
            raw = tl.load(W + row * (K // pack) + pos[None, :],
                          (n[:, None] < N) & (pos[None, :] < K // pack), other=0)
            s = tl.load(S + row * (K // group) + idx[None, :],
                        (n[:, None] < N) & (idx[None, :] < K // group), other=0)
        w = _decode(raw, s, FMT, VARIANT, BN, BK)
        acc = tl.dot(a, tl.trans(w), acc)
    if FMT == "nvfp4":
        peak = tl.load(RowMax + src, valid, other=0)
        outer = (peak * tl.load(WeightMax + expert)) * tl.div_rn(1., 1536. * tl.load(Den))
        acc = acc * outer[:, None]
    elif FMT == "quark_mxfp4" and RowMax is not None:
        gain = tl.load(RowMax + slot, valid, other=0.)
        acc = acc * gain[:, None]
    tl.store(Out + slot[:, None] * N + n[None, :], acc.to(tl.bfloat16), valid[:, None] & (n[None, :] < N))
