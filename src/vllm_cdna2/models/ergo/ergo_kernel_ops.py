"""Offline-only Ergo layer-1 specialisations. Caller must check both scale banks."""

import triton
import triton.language as tl

from vllm_cdna2.models.ergo.ergo_fusion import _wave128


@triton.jit
def _weights(raw, scale, MODE: tl.constexpr):
    """One scale per byte (broadcast by caller), low nibble first, exact FP32 results."""
    u = scale.to(tl.int32)
    if MODE == "integer":
        # For E8M0 in [2,252], nonzero results are normal BF16. Magnitude 1
        # is 0.5, not 0.75. Keep the sign bit even for a zero magnitude.
        code = tl.join(raw & 15, raw >> 4).to(tl.int32)
        mag = code & 7
        delta = tl.where(mag == 1, 0, mag)
        bits = ((u[:, :, None] - 1) << 23) + (delta << 22)
        signed = tl.where(mag == 0, 0, bits) | ((code & 8) << 28)
        return signed.to(tl.float32, bitcast=True)
    else:
        # E2M1 in half-precision lanes, with FP16 subnormals preserved.
        tl.static_assert(MODE == "folded")
        pair = raw.to(tl.uint32) * 0x1001
        bits = ((pair & 0x00070007) << 9) | ((pair & 0x00080008) << 12)
        words = tl.join(bits.to(tl.uint16), (bits >> 16).to(tl.uint16))
        q = words.to(tl.float16, bitcast=True).to(tl.float32)
        # Fold the 2^14 rebias into the scale, checked E8M0 in [2,240].
        factor = ((u + 14) << 23).to(tl.float32, bitcast=True)
        return q * factor[:, :, None]


@triton.jit
def sweep(W, S, Out, MODE: tl.constexpr):
    idx = tl.program_id(0) * 256 + tl.arange(0, 256)
    pair = _weights(tl.load(W + idx[None, :]), tl.load(S + idx[None, :]), MODE)
    tl.store(Out + tl.program_id(0) * 512 + tl.arange(0, 512), tl.reshape(pair, (512,)))


@triton.jit
def _output(value, RELU2: tl.constexpr):
    rounded = value.to(tl.bfloat16)
    if RELU2:
        positive = tl.maximum(rounded.to(tl.float32), 0.0)
        return (positive * positive).to(tl.bfloat16)
    else:
        return rounded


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
    MODE: tl.constexpr,
):
    """Direct slot indexing for decode. Keep the original fixed FP32 tree."""
    tl.static_assert(K % 128 == 0 and N % ROWS == 0)
    tl.static_assert(not (DOWN and RELU2))
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    token = tl.program_id(1)
    route = token * 8 + tl.program_id(2)
    expert = tl.load(Routes + route).to(tl.int64)
    offset = expert * N + rows
    src = route if DOWN else token
    acc = tl.full((ROWS, 128), 0.0, tl.float32)
    for start in range(K // 128):
        byte = start * 64 + tl.arange(0, 64)
        raw = tl.load(Packed + offset[:, None] * (K // 2) + byte[None, :])
        s = tl.load(Scale + offset[:, None] * (K // 32) + byte[None, :] // 16)
        w = tl.reshape(_weights(raw, s, MODE), (ROWS, 128))
        a = tl.load(X + src * K + start * 128 + tl.arange(0, 128)).to(tl.float32)
        acc += w * a[None, :]
    tl.store(Y + route * N + rows, _output(_wave128(acc, ROWS), RELU2))


@triton.jit
def grouped(
    X,
    Packed,
    Scale,
    Slots,
    Owners,
    End,
    Y,
    R,
    K: tl.constexpr,
    N: tl.constexpr,
    DOWN: tl.constexpr,
    RELU2: tl.constexpr,
    MODE: tl.constexpr,
    BK: tl.constexpr,
):
    """16 x 32 grouped BF16 dot, optionally fusing the up activation before scatter."""
    tl.static_assert(K % BK == 0 and BK % 32 == 0 and N % 32 == 0)
    tl.static_assert(not (DOWN and RELU2))
    block = tl.program_id(0)
    if block * 16 >= tl.load(End):
        return
    expert = tl.load(Owners + block).to(tl.int64)
    if (expert < 0) | (expert >= 256):
        return
    slot = tl.load(Slots + block * 16 + tl.arange(0, 16)).to(tl.int64)
    valid = (slot >= 0) & (slot < R)
    src = slot if DOWN else slot // 8
    n = tl.program_id(1) * 32 + tl.arange(0, 32)
    row = expert * N + n[:, None]
    acc = tl.full((16, 32), 0.0, tl.float32)
    for start in range(0, K, BK):
        col = start + tl.arange(0, BK)
        byte = start // 2 + tl.arange(0, BK // 2)
        x = tl.load(X + src[:, None] * K + col[None, :], valid[:, None], other=0)
        raw = tl.load(Packed + row * (K // 2) + byte[None, :])
        s = tl.load(Scale + row * (K // 32) + byte[None, :] // 16)
        weights = _weights(raw, s, MODE)
        # The guarded product is exact BF16, so no rounding instruction is needed.
        top = (weights.to(tl.uint32, bitcast=True) >> 16).to(tl.uint16)
        w = tl.reshape(top, (32, BK)).to(tl.bfloat16, bitcast=True)
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(Y + slot[:, None] * N + n[None, :], _output(acc, RELU2), valid[:, None])


@triton.jit
def inverse(Down, Shared, Inv, WIDTH: tl.constexpr):
    """One workgroup per routed or shared vector, nine FP32 scalars per token."""
    row, slot = tl.program_id(0), tl.program_id(1)
    col = tl.arange(0, WIDTH)
    if slot == 8:
        x = tl.load(Shared + row * WIDTH + col).to(tl.float32)
    else:
        x = tl.load(Down + (row * 8 + slot) * WIDTH + col).to(tl.float32)
    total = tl.sum(x * x, 0)
    tl.store(Inv + row * 9 + slot, tl.rsqrt(total / WIDTH + 1e-12))


@triton.jit
def apply(Down, Shared, Scale, SharedScale, Routes, Gamma, Inv, Y, WIDTH: tl.constexpr, TILE: tl.constexpr):
    """Parallelise the merge over columns while preserving route and rounding order."""
    tl.static_assert(WIDTH % TILE == 0)
    row = tl.program_id(0)
    col = tl.program_id(1) * TILE + tl.arange(0, TILE)
    total = tl.full((TILE,), 0.0, tl.float32)
    for slot in tl.range(8, loop_unroll_factor=1):
        route = row * 8 + slot
        expert = tl.load(Routes + route)
        x = tl.load(Down + route * WIDTH + col).to(tl.float32)
        norm = x * tl.load(Inv + row * 9 + slot) * tl.load(Scale + expert * WIDTH + col)
        total += norm.to(tl.bfloat16).to(tl.float32) * tl.load(Gamma + route)
    other = tl.load(Shared + row * WIDTH + col).to(tl.float32)
    shared = other * tl.load(Inv + row * 9 + 8) * tl.load(SharedScale + col)
    out = total.to(tl.bfloat16).to(tl.float32) + shared.to(tl.bfloat16).to(tl.float32)
    tl.store(Y + row * WIDTH + col, out.to(tl.bfloat16))
