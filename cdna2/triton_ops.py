"""Experimental gfx90a kernels. Import only inside the GPU worker."""
import triton
import triton.language as tl


@triton.jit
def packed_dot(X, Packed, Scale, row, token, K: tl.constexpr,
               ROW_GROUP: tl.constexpr, GROUP: tl.constexpr, FMT: tl.constexpr,
               OUTER: tl.constexpr, BLOCK: tl.constexpr):
    col = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for start in range(tl.cdiv(K, BLOCK)):
        k = col + start * BLOCK
        if FMT == "mxfp8":
            code = tl.load(Packed + row * K + k, k < K, other=0).to(tl.int32)
        else:
            byte = tl.load(Packed + row * tl.cdiv(K, 2) + k // 2, k < K, other=0).to(tl.int32)
            code = (byte >> (4 * (k % 2))) & 15
        scale = tl.load(Scale + (row // ROW_GROUP) * tl.cdiv(K, GROUP) + k // GROUP,
                        k < K, other=0).to(tl.int32)
        if FMT == "mxfp8":
            weight = decode_fp8(code)
        else:
            m = code & 7
            magnitude = tl.where(m < 4, 0.5 * m, tl.where(m < 7, m - 2.0, 6.0))
            weight = tl.where(code & 8 != 0, -magnitude, magnitude)
        if FMT == "nvfp4":
            multiplier = decode_fp8(scale) * OUTER
        else:
            multiplier = tl.exp2((scale - 127).to(tl.float32))
        x = tl.load(X + token * K + k, k < K, other=0).to(tl.float32)
        acc += x * (weight * multiplier).to(tl.bfloat16).to(tl.float32)
    return tl.sum(acc, 0)


@triton.jit
def packed_matvec(X, Packed, Scale, Y, K: tl.constexpr, N: tl.constexpr,
                  ROW_GROUP: tl.constexpr, GROUP: tl.constexpr, FMT: tl.constexpr,
                  OUTER: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    token = tl.program_id(1)
    value = packed_dot(X, Packed, Scale, row, token, K, ROW_GROUP, GROUP, FMT, OUTER, BLOCK)
    tl.store(Y + token * N + row, value)


@triton.jit
def grouped_matvec(X, Packed, Scale, Routes, Y, K: tl.constexpr, N: tl.constexpr,
                   ACTIVE: tl.constexpr, ROW_GROUP: tl.constexpr, GROUP: tl.constexpr,
                   FMT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    token = tl.program_id(1)
    slot = tl.program_id(2)
    expert = tl.load(Routes + token * ACTIVE + slot)
    row_bytes: tl.constexpr = K if FMT == "mxfp8" else tl.cdiv(K, 2)
    expert_scales: tl.constexpr = tl.cdiv(N, ROW_GROUP) * tl.cdiv(K, GROUP)
    value = packed_dot(X, Packed + expert * N * row_bytes, Scale + expert * expert_scales,
                       row, token, K, ROW_GROUP, GROUP, FMT, 1.0, BLOCK)
    tl.store(Y + (token * ACTIVE + slot) * N + row, value)


@triton.jit
def decode_fp8(code):
    exponent = (code >> 3) & 15
    mantissa = (code & 7).to(tl.float32) / 8.0
    magnitude = tl.where(exponent == 0, mantissa * 0.015625,
                         (1.0 + mantissa) * tl.exp2((exponent - 7).to(tl.float32)))
    return tl.where(code & 128 != 0, -magnitude, magnitude)


@triton.jit
def bf16_matvec(X, W, Y, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for start in range(tl.cdiv(K, BLOCK)):
        k = col + start * BLOCK
        x = tl.load(X + k, k < K, other=0).to(tl.float32)
        w = tl.load(W + row * K + k, k < K, other=0).to(tl.float32)
        acc += x * w
    tl.store(Y + row, tl.sum(acc, 0))
