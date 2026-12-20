"""Isolated Ergo experiments. Never registered with a model or serving backend."""

import triton
import triton.language as tl


@triton.jit
def _wave128(values, ROWS: tl.constexpr):
    # Fix the FP32 addition order independently of compiler layout choices.
    # Within each 16-lane row, combine distances 8, 4, 2, 1. Then 16, 32, 64.
    parts = tl.reshape(values, (ROWS, 8, 2, 2, 2, 2))
    flat = tl.reshape(tl.permute(parts, (0, 1, 5, 4, 3, 2)), (ROWS, 128))
    for bit in tl.static_range(7):
        left, right = tl.split(tl.reshape(flat, (ROWS, 64 >> bit, 2)))
        flat = left + right
    return tl.reshape(flat, (ROWS,))


@triton.jit
def _e2m1(bits):
    code = bits & 7
    value = tl.where(code < 4, code * 0.5, tl.where(code == 7, 6.0, code - 2.0))
    return tl.where(bits & 8 != 0, -value, value)


@triton.jit
def routed(
    X,
    Packed,
    Scale,
    Routes,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    DOWN: tl.constexpr,
    RELU2: tl.constexpr,
):
    """One byte for two MXFP4 values. Reuse each activation tile over ROWS output rows."""
    tl.static_assert(K % 128 == 0 and N % ROWS == 0)
    tl.static_assert(not (DOWN and RELU2))
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    token = tl.program_id(1)
    route = token * 8 + tl.program_id(2)
    expert = tl.load(Routes + route).to(tl.int64)
    # The release bank occupies 4 GiB, so widen before taking the expert stride.
    offset = expert * N + rows
    source = route if DOWN else token
    acc = tl.full((ROWS, 128), 0.0, tl.float32)
    for start in range(K // 128):
        byte = start * 64 + tl.arange(0, 64)
        raw = tl.load(Packed + offset[:, None] * (K // 2) + byte[None, :]).to(tl.int32)
        scale = tl.load(Scale + offset[:, None] * (K // 32) + byte[None, :] // 16).to(tl.int32)
        factor = tl.where(scale == 255, float("nan"), tl.exp2((scale - 127).to(tl.float32)))
        pair = tl.join(_e2m1(raw) * factor, _e2m1(raw >> 4) * factor)
        weights = tl.reshape(pair, (ROWS, 128)).to(tl.bfloat16).to(tl.float32)
        x = tl.load(X + source * K + start * 128 + tl.arange(0, 128)).to(tl.float32)
        acc += weights * x[None, :]
    y = _wave128(acc, ROWS)
    if RELU2:
        # Preserve the intermediate BF16 cast of the unfused path.
        y = tl.maximum(y.to(tl.bfloat16).to(tl.float32), 0.0)
        y = y * y
    tl.store(Y + route * N + rows, y.to(tl.bfloat16))


@triton.jit
def shared(X, W, Y, WIDTH: tl.constexpr, TILE: tl.constexpr, RELU2: tl.constexpr):
    """Input-major BF16 shared branch with explicit adjacent-pair FP32 grouping."""
    tl.static_assert(WIDTH % TILE == 0 and WIDTH % 4 == 0)
    row = tl.program_id(1)
    col = tl.program_id(0) * TILE + tl.arange(0, TILE)
    acc = tl.full((TILE,), 0.0, tl.float32)
    for j in range(WIDTH // 4):
        x = X + row * WIDTH + j * 4
        w = W + j * 4 * WIDTH + col
        p = tl.load(x).to(tl.float32) * tl.load(w).to(tl.float32)
        q = tl.load(x + 1).to(tl.float32) * tl.load(w + WIDTH).to(tl.float32)
        r = tl.load(x + 2).to(tl.float32) * tl.load(w + 2 * WIDTH).to(tl.float32)
        s = tl.load(x + 3).to(tl.float32) * tl.load(w + 3 * WIDTH).to(tl.float32)
        acc += (p + q) + (r + s)
    if RELU2:
        acc = tl.maximum(acc.to(tl.bfloat16).to(tl.float32), 0.0)
        acc = acc * acc
    tl.store(Y + row * WIDTH + col, acc.to(tl.bfloat16))


@triton.jit
def _normalize(x, scale, WIDTH: tl.constexpr, ORDERED: tl.constexpr):
    if ORDERED:
        squares = tl.reshape(x * x, (WIDTH // 128, 128))
        lanes = tl.sum(squares, 0)
        total = tl.sum(_wave128(lanes, 1), 0)
    else:
        total = tl.sum(x * x, 0)
    inv = tl.rsqrt(total / WIDTH + 1e-12)
    return (x * inv * scale).to(tl.bfloat16).to(tl.float32)


@triton.jit
def merge(Down, Shared, Scale, SharedScale, Routes, Gamma, Y, WIDTH: tl.constexpr, ORDERED: tl.constexpr):
    """Bound live ranges with a rolled slot loop. Route order is supplied by the caller."""
    tl.static_assert(WIDTH % 128 == 0)
    row = tl.program_id(0)
    col = tl.arange(0, WIDTH)
    total = tl.full((WIDTH,), 0.0, tl.float32)
    for slot in tl.range(8, loop_unroll_factor=1):
        route = row * 8 + slot
        expert = tl.load(Routes + route)
        x = tl.load(Down + route * WIDTH + col).to(tl.float32)
        scale = tl.load(Scale + expert * WIDTH + col).to(tl.float32)
        total += _normalize(x, scale, WIDTH, ORDERED) * tl.load(Gamma + route).to(tl.float32)
    other = tl.load(Shared + row * WIDTH + col).to(tl.float32)
    other_scale = tl.load(SharedScale + col).to(tl.float32)
    out = total.to(tl.bfloat16).to(tl.float32) + _normalize(other, other_scale, WIDTH, ORDERED)
    tl.store(Y + row * WIDTH + col, out.to(tl.bfloat16))
