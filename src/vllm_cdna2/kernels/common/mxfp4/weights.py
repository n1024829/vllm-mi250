# SPDX-License-Identifier: Apache-2.0
# Adapted from Mini's expert_candidates, fusion_ops and packed grouped projections.
"""Packed projection weight readers with MXFP8 and BF16 alternatives."""
import triton
import triton.language as tl

from vllm_cdna2.kernels.common.nvfp4.packed_ops import _decode


@triton.jit
def _trunc_signed(raw, s, BN: tl.constexpr, BK: tl.constexpr):
    # scripts/expert_candidates.mx_body("trunc_signed"). The caller must
    # prevalidate every byte and scale before selecting this specialization.
    u = raw.to(tl.int8).to(tl.int16).to(tl.uint16, bitcast=True)
    h = (u << 7) & 0xbfff
    x = h.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    scale = ((s.to(tl.int32) + 8) << 23).to(tl.float32, bitcast=True)
    y = tl.reshape(tl.reshape(x, (BN, BK // 32, 32)) * scale[:, :, None], (BN, BK))
    bits = y.to(tl.uint32, bitcast=True) >> 16
    return bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def _weights(W, S, row, start, K: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MODE: tl.constexpr):
    tl.static_assert(K % BK == 0 and BK % 32 == 0)
    if MODE == "bf16":
        return tl.load(W + row * K + start + tl.arange(0, BK)[None, :])
    else:
        pack: tl.constexpr = 2 if MODE == "packed" else 1
        raw = tl.load(W + row * (K // pack) + start // pack + tl.arange(0, BK // pack)[None, :])
        s = tl.load(S + row * (K // 32) + start // 32 + tl.arange(0, BK // 32)[None, :])
        if MODE == "packed":
            return _decode(raw, s, "mxfp4", "packed", BN, BK)
        elif MODE == "trunc_signed":
            return _trunc_signed(raw, s, BN, BK)
        else:
            tl.static_assert(MODE == "lookup")
            return _decode(raw, s, "mxfp8", "lookup", BN, BK)


