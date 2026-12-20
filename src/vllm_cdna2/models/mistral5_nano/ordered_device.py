"""Standalone Nano TP1 kernel checks. No registration or changes to model defaults."""

import torch
import triton
import triton.language as tl

OPTS = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)


@triton.jit
def _sum_lanes(lanes, B: tl.constexpr):
    # Each of eight lanes sums its four partials before the final serial sum.
    idx = tl.arange(0, B)
    acc = tl.full((), 0.0, tl.float32)
    for j in tl.static_range(8):
        v = tl.full((), 0.0, tl.float32)
        for i in tl.static_range(B // 8):
            v = v + tl.sum(tl.where(idx == i * 8 + j, lanes, 0.0), 0)
        acc = acc + v
    return acc


@triton.jit
def _rms_scale(X, S, N: tl.constexpr, EPS: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, 32)
    acc = tl.full((32,), 0.0, tl.float32)
    for chunk in range(0, N, 512):
        partial = tl.full((32,), 0.0, tl.float32)
        for i in tl.static_range(min(16, N // 32)):
            col = chunk + 32 * i + d
            x = tl.load(X + row * N + col, col < N, other=0.0).to(tl.float32)
            partial = partial + x * x
        acc = acc + partial
    total = _sum_lanes(acc, 32)
    mean = (total.to(tl.float64) / N).to(tl.float32)
    root = tl.sqrt((mean + EPS).to(tl.float64)).to(tl.float32)
    tl.store(S + row, (1.0 / root.to(tl.float64)).to(tl.float32))


def rms(x, weight, eps=1.0e-5):
    n = x.size(-1)
    if n not in (64, 768, 1536, 3072) or not x.is_cuda or eps != 1.0e-5:
        raise ValueError("Expected the Nano TP1 RMS contract")
    x = x.contiguous().float()
    scale = torch.empty((*x.shape[:-1], 1), dtype=torch.float32, device=x.device)
    _rms_scale[(scale.numel(),)](x, scale, n, eps, **OPTS)
    return (x * scale * weight.float()).bfloat16()


@triton.jit
def _normalize(X, Y):
    row = tl.program_id(0)
    d = tl.arange(0, 8)
    lanes = tl.full((8,), 0.0, tl.float32)
    for i in tl.static_range(16):
        t = tl.load(X + row * 128 + 8 * i + d).to(tl.float32)
        lanes = lanes + t * t
    length = tl.sqrt(_sum_lanes(lanes, 8).to(tl.float64)).to(tl.float32)
    col = row * 128 + tl.arange(0, 128)
    x = tl.load(X + col).to(tl.float32)
    tl.store(Y + col, (x.to(tl.float64) / tl.maximum(length, 1.0e-12).to(tl.float64)).to(tl.float32))


def normalize(t):
    u = torch.empty(t.shape, device=t.device, dtype=torch.float32)
    _normalize[(u.numel() // 128,)](t.contiguous(), u, **OPTS)
    return u


@triton.jit
def _step(M, Key, V, Beta, Dst, J: tl.constexpr, DIVIDE: tl.constexpr = False):
    h = tl.program_id(0)
    v = tl.program_id(1) * 16 + tl.arange(0, 16)
    k0 = (h * 3 + J) * 128 if J < 3 else h * 128
    row = (h * 64 + v) * 128
    dot = tl.full((16,), 0.0, tl.float32)
    for c in range(128):
        k = tl.load(Key + k0 + c)
        x = tl.load(M + row + c)
        dot = tl.fma(x, k, dot)
    if J < 3:
        err = tl.load(V + (h * 3 + J) * 64 + v).to(tl.float32) - dot
        step = tl.load(Beta + h * 3 + J) * err
        d = tl.arange(0, 128)
        at = row[:, None] + d[None, :]
        x = tl.load(M + at)
        key = tl.load(Key + k0 + d)
        tl.store(Dst + at, x + step[:, None] * key[None, :])
    elif DIVIDE:
        # CPU division uses a scalar rounded to the dtype of the dot product.
        divisor = tl.full((16,), 128.0**0.5, tl.float32)
        scaled = (dot.to(tl.float64) / divisor.to(tl.float64)).to(tl.float32)
        tl.store(Dst + h * 64 + v, scaled.to(tl.bfloat16))
    else:
        tl.store(Dst + h * 64 + v, (dot * (128.0**-0.5)).to(tl.bfloat16))


def recurrent(state, q, k, v, beta, decay_factor, *, snapshots=None, divide=False, wave64=False):
    if (
        state.shape != (24, 64, 128)
        or state.dtype != torch.float32
        or not state.is_cuda
        or k.shape != (24, 3, 128)
        or q.shape != (24, 128)
        or v.shape != (24, 3, 64)
        or beta.shape != (24, 3)
        or decay_factor.shape != (24,)
    ):
        raise ValueError("Expected a single TP1 GDP token")
    if wave64 and divide and snapshots is None:
        # The prefill kernel uses the same row strides, division and final-only
        # state contract. Keep the caller's cache untouched until GDP commits.
        from vllm_cdna2.models.mistral5_nano.prefill import _chunk

        y = torch.empty((24, 64), device=state.device, dtype=torch.bfloat16)
        final = torch.empty_like(state, memory_format=torch.contiguous_format)
        _chunk[(24,)](
            state.contiguous(),
            normalize(q),
            normalize(k),
            v.contiguous(),
            beta.contiguous(),
            decay_factor.contiguous(),
            y,
            final,
            1,
            RELOAD=True,
            **OPTS,
        )
        return y, final
    m = (state * decay_factor[:, None, None]).contiguous()
    keys, query = normalize(k), normalize(q)
    v, beta = v.contiguous(), beta.contiguous()
    if snapshots is not None:
        snapshots.append(m)
    for j in range(3):
        tmp = torch.empty_like(m)
        _step[(24, 4)](m, keys, v, beta, tmp, j, **OPTS)
        m = tmp
        if snapshots is not None:
            snapshots.append(m)
    y = torch.empty((24, 64), device=m.device, dtype=torch.bfloat16)
    _step[(24, 4)](m, query, v, beta, y, 3, divide, **OPTS)
    return y, m
