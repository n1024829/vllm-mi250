"""Tiny Ergo diagnostics for one CPU implementation's FP32 order. No serving registration."""

import triton
import triton.language as tl

from vllm_cdna2.models.ergo.ergo_fusion import _e2m1


@triton.jit
def _four(x, ROWS: tl.constexpr):
    even, odd = tl.split(tl.reshape(x, (ROWS, 2, 2)))
    a, c = tl.split(even)
    b, d = tl.split(odd)
    return ((a + b) + c) + d


@triton.jit
def _eight(x, ROWS: tl.constexpr, carry=0.0):
    even, odd = tl.split(tl.reshape(x, (ROWS, 2, 2, 2)))
    ae, cg = tl.split(even)
    bf, dh = tl.split(odd)
    a, e = tl.split(ae)
    b, f = tl.split(bf)
    c, g = tl.split(cg)
    d, h = tl.split(dh)
    return (((((((carry + a) + b) + c) + d) + e) + f) + g) + h


@triton.jit
def routed(X, Packed, Scale, Routes, Y, ROWS: tl.constexpr, DOWN: tl.constexpr, RELU2: tl.constexpr):
    """Tiny output-major MXFP4 banks. Accumulate four lanes, then sum the lanes serially."""
    tl.static_assert(128 % ROWS == 0 and not (DOWN and RELU2))
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    token = tl.program_id(1)
    route = token * 8 + tl.program_id(2)
    expert = tl.load(Routes + route).to(tl.int64)
    offset = expert * 128 + rows
    source = route if DOWN else token
    byte = tl.arange(0, 64)
    raw = tl.load(Packed + offset[:, None] * 64 + byte[None, :]).to(tl.int32)
    s = tl.load(Scale + offset[:, None] * 4 + byte[None, :] // 16).to(tl.int32)
    scale = tl.where(s == 255, float("nan"), tl.exp2((s - 127).to(tl.float32)))
    pair = tl.join(_e2m1(raw) * scale, _e2m1(raw >> 4) * scale)
    w = tl.reshape(pair, (ROWS, 128)).to(tl.bfloat16).to(tl.float32)
    x = tl.load(X + source * 128 + tl.arange(0, 128)).to(tl.float32)
    # Four consecutive groups of eight terms in each of four interleaved
    # lanes. Carry the accumulator across groups, without reassociation.
    groups = tl.reshape(w * x[None, :], (ROWS * 4, 8, 4))
    lanes = tl.permute(tl.reshape(groups, (ROWS, 2, 2, 8, 4)), (0, 4, 3, 1, 2))
    even, odd = tl.split(lanes)
    first, third = tl.split(even)
    second, fourth = tl.split(odd)
    acc = _eight(first, ROWS * 4)
    acc = _eight(second, ROWS * 4, acc)
    acc = _eight(third, ROWS * 4, acc)
    acc = _eight(fourth, ROWS * 4, acc)
    total = _four(acc, ROWS)
    if RELU2:
        value = tl.maximum(total.to(tl.bfloat16).to(tl.float32), 0.0)
        total = value * value
    tl.store(Y + route * 128 + rows, total.to(tl.bfloat16))


@triton.jit
def shared(X, Weight, Y, ROWS: tl.constexpr, RELU2: tl.constexpr):
    """Add halves at distances 64, 32, 16 and 8, then accumulate the eight lanes."""
    tl.static_assert(128 % ROWS == 0)
    token = tl.program_id(1)
    out = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    k = tl.arange(0, 128)
    x = tl.load(X + token * 128 + k).to(tl.float32)
    w = tl.load(Weight + k[None, :] * 128 + out[:, None]).to(tl.float32)
    products = w * x[None, :]
    for step in tl.static_range(4):
        pairs = tl.reshape(products, (ROWS, 2, 64 >> step))
        a, b = tl.split(tl.permute(pairs, (0, 2, 1)))
        products = a + b
    total = _eight(products, ROWS)
    if RELU2:
        value = tl.maximum(total.to(tl.bfloat16).to(tl.float32), 0.0)
        total = value * value
    tl.store(Y + token * 128 + out, total.to(tl.bfloat16))


@triton.jit
def _reciprocal_sqrt(x):
    # Two roundings: FP32 root, then FP32 reciprocal. Keep the wider
    # operations through canonicalisation and inspect the emitted code.
    root64 = tl.sqrt(x.to(tl.float64))
    root = tl.where(root64 != root64, float("nan"), root64).to(tl.float32)
    inv64 = 1.0 / root.to(tl.float64)
    return tl.where(inv64 != inv64, float("nan"), inv64).to(tl.float32)


@triton.jit
def root_probe(X, Out, BLOCK: tl.constexpr):
    col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    tl.store(Out + col, _reciprocal_sqrt(tl.load(X + col)))


@triton.jit
def _norm(x, scale):
    squares = tl.reshape(x * x, (4, 4, 8))
    first = _four(tl.permute(squares, (1, 2, 0)), 32)
    second = _four(tl.trans(tl.reshape(first, (4, 8))), 8)
    total = tl.sum(_eight(second, 1), 0)
    inv = _reciprocal_sqrt(total / 128 + 1e-12)
    return (x * inv * scale).to(tl.bfloat16)


@triton.jit
def merge(Down, Shared, Scale, SharedScale, Routes, Gamma, Norm, Routed, Other, Y):
    """Store the intermediate BF16 values for a strict per-stage comparison."""
    token = tl.program_id(0)
    col = tl.arange(0, 128)
    acc = tl.full((128,), 0.0, tl.float32)
    for slot in tl.range(8, loop_unroll_factor=1):
        route = token * 8 + slot
        expert = tl.load(Routes + route)
        x = tl.load(Down + route * 128 + col).to(tl.float32)
        scale = tl.load(Scale + expert * 128 + col)
        normalized = _norm(x, scale)
        tl.store(Norm + route * 128 + col, normalized)
        acc += normalized.to(tl.float32) * tl.load(Gamma + route)
    routed_result = acc.to(tl.bfloat16)
    shared_result = _norm(tl.load(Shared + token * 128 + col).to(tl.float32), tl.load(SharedScale + col))
    tl.store(Routed + token * 128 + col, routed_result)
    tl.store(Other + token * 128 + col, shared_result)
    y = routed_result.to(tl.float32) + shared_result.to(tl.float32)
    tl.store(Y + token * 128 + col, y.to(tl.bfloat16))
