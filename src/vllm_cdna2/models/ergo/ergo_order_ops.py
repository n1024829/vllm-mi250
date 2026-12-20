"""Diagnostic AVX2-order Triton specialisations for the full-width Ergo layer."""

import triton
import triton.language as tl

from vllm_cdna2.models.ergo.ergo_exact_ops import _eight, _four, _reciprocal_sqrt
from vllm_cdna2.models.ergo.ergo_kernel_ops import _output, _weights


@triton.jit
def routed(
    X,
    Packed,
    Scale,
    Routes,
    Select,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    ROWS: tl.constexpr,
    DOWN: tl.constexpr,
    RELU2: tl.constexpr,
):
    """Fixed order. Optional gather list lets diagnostics keep original K and bank offsets."""
    tl.static_assert(K % 32 == 0 and N % ROWS == 0 and not (DOWN and RELU2))
    idx = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    if Select is None:
        route = tl.program_id(1)
        channel = idx
        dest = route * N + idx
    else:
        selected = tl.load(Select + idx)
        route = selected // N
        channel = selected % N
        dest = idx
    expert = tl.load(Routes + route).to(tl.int64)
    offset = expert * N + channel
    source = route if DOWN else route // 8
    acc = tl.full((ROWS * 4,), 0.0, tl.float32)
    for j in range(K // 32):
        raw = tl.load(Packed + offset[:, None] * (K // 2) + j * 16 + tl.arange(0, 16)[None, :])
        s = tl.load(Scale + offset * (K // 32) + j)
        w = tl.reshape(_weights(raw, s[:, None], "integer"), (ROWS, 32))
        col = j * 32 + tl.arange(0, 32)
        if Select is None:
            a = tl.load(X + source * K + col).to(tl.float32)
            products = w * a[None, :]
        else:
            a = tl.load(X + source[:, None] * K + col[None, :]).to(tl.float32)
            products = w * a
        lanes = tl.permute(tl.reshape(products, (ROWS, 8, 4)), (0, 2, 1))
        acc = _eight(lanes, ROWS * 4, acc)
    tl.store(Y + dest, _output(_four(acc, ROWS), RELU2))


@triton.jit
def shared(X, Weight, Select, Y, ROWS: tl.constexpr, RELU2: tl.constexpr):
    """Parallelise the input-major shared branch over 64 partial sums per column."""
    tl.static_assert(8192 % ROWS == 0)
    idx = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    if Select is None:
        token = tl.program_id(1)
        channel = idx
        dest = token * 8192 + idx
    else:
        selected = tl.load(Select + idx)
        token = selected // 8192
        channel = selected % 8192
        dest = idx
    acc = tl.full((64, ROWS), 0.0, tl.float32)
    for j in range(128):
        k = j * 64 + tl.arange(0, 64)
        w = tl.load(Weight + k[:, None] * 8192 + channel[None, :]).to(tl.float32)
        if Select is None:
            x = tl.load(X + token * 8192 + k).to(tl.float32)
            acc += w * x[:, None]
        else:
            x = tl.load(X + token[None, :] * 8192 + k[:, None]).to(tl.float32)
            acc += w * x
    for step in tl.static_range(3):
        pairs = tl.reshape(acc, (2, 32 >> step, ROWS))
        left, right = tl.split(tl.permute(pairs, (1, 2, 0)))
        acc = left + right
    tl.store(Y + dest, _output(_eight(tl.trans(acc), ROWS), RELU2))


@triton.jit
def inverse(Down, Shared, Inv):
    """Exact desktop mean order over 16 x 16 x 4 x 8, one vector per program."""
    row, slot = tl.program_id(0), tl.program_id(1)
    if slot == 8:
        base = Shared + row * 8192
    else:
        base = Down + (row * 8 + slot) * 8192
    offsets = tl.arange(0, 16)[:, None] * 512 + tl.arange(0, 32)[None, :]
    acc = tl.full((16, 32), 0.0, tl.float32)
    for j in range(16):
        x = tl.load(base + offsets + j * 32).to(tl.float32)
        acc += x * x
    first, last = tl.split(tl.permute(tl.reshape(acc, (2, 8, 32)), (2, 1, 0)))
    lanes = _eight(last, 32, _eight(first, 32))
    sums = _four(tl.trans(tl.reshape(lanes, (4, 8))), 8)
    total = tl.sum(_eight(sums, 1), 0)
    tl.store(Inv + row * 9 + slot, _reciprocal_sqrt(total / 8192 + 1e-12))
