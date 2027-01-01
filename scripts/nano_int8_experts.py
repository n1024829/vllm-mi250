"""ADR 0003 offline W1 probe. No model or arithmetic selector registration."""

import triton
import triton.language as tl

OPTIONS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False, allow_flush_denorm=False)


@triton.jit
def pack(X, Q, Step):
    """One power-of-two step per 32 BF16 elements, shared by all ten routes."""
    g = tl.program_id(0)
    i = g * 32 + tl.arange(0, 32)
    # Widen by bits. Numeric interpreter casts can flush BF16 subnormals.
    bits = tl.load(X + i).to(tl.uint16, bitcast=True).to(tl.int32) << 16
    x = bits.to(tl.float32, bitcast=True)
    peak = tl.max(bits & 0x7FFFFFFF, 0)
    exponent = tl.where(peak == 0, 127, tl.maximum(1, (peak >> 23) - 6))
    step = (exponent << 23).to(tl.float32, bitcast=True)
    inv = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    v = tl.abs(x) * inv
    base = tl.floor(v).to(tl.int32)
    frac = v - base.to(tl.float32)
    up = (frac > 0.5) | ((frac == 0.5) & ((base & 1) != 0))
    code = tl.minimum(127, base + up.to(tl.int32))
    tl.store(Q + i, tl.where(x < 0, -code, code).to(tl.int8))
    tl.store(Step + g, step)


@triton.jit
def _expand(pairs):
    # Low nibble first. Both signs of zero become the integer zero.
    word = tl.full(pairs.shape, 0, tl.int32)
    for i in tl.static_range(4):
        code = (pairs >> (4 * i)) & 15
        mag = (-932957680 >> ((code & 7) * 4)) & 15  # 0xc8643210
        byte = tl.where(code < 8, mag, -mag) & 255
        word = word | (byte << (8 * i))
    return word


@triton.jit
def _tree(x, B: tl.constexpr):
    # Adjacent pairs within each group of eight.
    a, b = tl.split(tl.reshape(x, (B, 4, 2)))
    c, d = tl.split(tl.reshape(a + b, (B, 2, 2)))
    e, f = tl.split(c + d)
    return e + f


@triton.jit
def project(Q, Step, W, S, Ids, Y, N: tl.constexpr, B: tl.constexpr, EMULATE: tl.constexpr):
    """Each lane reads four signed activations and two packed weight bytes."""
    slot = tl.program_id(0)
    token = slot // 10
    expert = tl.load(Ids + slot).to(tl.int32)
    col = tl.program_id(1) * B + tl.arange(0, B)
    row = expert * N + col
    z = tl.full((B,), 0.0, tl.float32)
    for tile in range(3):
        k = tile * 64 + tl.arange(0, 64)
        x = tl.load(Q + token * 192 + k)
        pairs = tl.load(W + row[:, None] * 192 + k[None, :]).to(tl.int32)
        w = _expand(pairs)
        if EMULATE:
            # Interpreter only. The device test requires the signed instruction.
            dot = tl.full((B, 64), 0, tl.int32)
            for i in tl.static_range(4):
                a = (x >> (8 * i)).to(tl.int8).to(tl.int32)
                b = (w >> (8 * i)).to(tl.int8).to(tl.int32)
                dot += a[None, :] * b
        else:
            dot = tl.inline_asm_elementwise(
                "v_dot4_i32_i8 $0, $1, $2, 0",
                constraints="=v,v,v",
                args=[w, x[None, :]],
                dtype=tl.int32,
                is_pure=True,
                pack=1,
            )
        partial = _tree(dot, B * 8)
        g = tile * 8 + tl.arange(0, 8)
        step = tl.load(Step + token * 24 + g)
        scale = tl.load(S + row[:, None] * 24 + g[None, :]).to(tl.int32)
        bits = tl.where(scale == 0, 0x00400000, scale << 23)
        power = bits.to(tl.float32, bitcast=True)
        value = tl.reshape(partial, (B, 8)).to(tl.float32) * 0.5
        z += _tree(value * power * step[None, :], B)
    # Explicit nearest-even BF16 store, including halfway cases.
    bits = z.to(tl.uint32, bitcast=True)
    high = (bits + 0x7FFF + ((bits >> 16) & 1)) >> 16
    tl.store(Y + slot * N + col, high.to(tl.uint16).to(tl.bfloat16, bitcast=True))


def bind(x, ids, up, out):
    """Validate a frozen capture once, then return a replay with private scratch."""
    import torch

    from scripts.nano_grouped_screen import routes

    w, s = up
    rows = len(x)
    experts, n, _ = w.shape
    if not (1 <= experts <= 512 and n in (4, 4096) and rows in (1, 2, 4, 384, 504, 512)):
        raise ValueError("Invalid W1 screen shape")
    tensors = [
        (x, (rows, 768), torch.bfloat16),
        (ids, (rows, 10), torch.int32),
        (w, (experts, n, 384), torch.uint8),
        (s, (experts, n, 24), torch.uint8),
        (out, (rows * 10, n), torch.bfloat16),
    ]
    for t, shape, dtype in tensors:
        if t.shape != shape or t.dtype != dtype or t.device != x.device or not t.is_contiguous():
            raise ValueError("Invalid W1 capture")
    if len({t.untyped_storage().data_ptr() for t, _, _ in tensors}) != len(tensors):
        raise ValueError("Aliased capture")
    frozen = routes(ids, "recorded")
    if frozen.max() >= experts or not torch.isfinite(x).all() or (s == 255).any():
        raise ValueError("Unsafe W1 capture")
    words = w.view(torch.uint16)
    q = torch.empty_like(x, dtype=torch.int8)
    steps = x.new_empty((rows, 24), dtype=torch.float32)

    def replay():
        prep = pack[(rows * 24,)](x, q, steps, **OPTIONS)
        kernel = project[(rows * 10, n // 4)](
            q.view(torch.int32), steps, words, s, frozen, out, N=n, B=4, EMULATE=False, **OPTIONS
        )
        return prep, kernel

    return replay, q, steps
