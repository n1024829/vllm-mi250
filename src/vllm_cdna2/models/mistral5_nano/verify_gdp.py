# SPDX-License-Identifier: Apache-2.0
"""Two-row Nano verification. Share each BF16 weight across both ordered sums."""

import triton
import triton.language as tl

from vllm_cdna2.models.mistral5_nano.short_gdp import OPTIONS, ROWS, WIDTH

GROUP_COUNTS = (8, 16, 24, 32)


@triton.jit
def _project(X, Q, Key, V, Beta, Decay, Gate, Y, K: tl.constexpr, M: tl.constexpr, GROUPS: tl.constexpr):
    tl.static_assert(K == 3072)
    tl.static_assert(M == 18528)
    tl.static_assert(K % (8 * GROUPS) == 0)
    # All six allocations start on an eight-output boundary.
    first = tl.program_id(0) * 8
    key_start: tl.constexpr = 3072
    v_start: tl.constexpr = key_start + 9216
    beta_start: tl.constexpr = v_start + 4608
    decay_start: tl.constexpr = beta_start + 72
    gate_start: tl.constexpr = decay_start + 24
    if first < key_start:
        base = Q + first * K
    elif first < v_start:
        base = Key + (first - key_start) * K
    elif first < beta_start:
        base = V + (first - v_start) * K
    elif first < decay_start:
        base = Beta + (first - beta_start) * K
    elif first < gate_start:
        base = Decay + (first - decay_start) * K
    else:
        base = Gate + (first - gate_start) * K

    rows = tl.arange(0, 8)
    tokens = tl.arange(0, 2)
    acc = tl.full((2, 8, 8), 0.0, tl.float32)
    for i in range(K // (8 * GROUPS)):
        # Issue independent reads before consuming the group. Each lane
        # still accumulates groups in its original left-to-right order.
        inputs = ()
        weights = ()
        for j in tl.static_range(GROUPS):
            col = (i * GROUPS + j) * 8 + tl.arange(0, 8)
            inputs += (tl.load(X + tokens[:, None] * K + col[None, :]),)
            weights += (tl.load(base + rows[:, None] * K + col[None, :]),)
        for j in tl.static_range(GROUPS):
            xf = (inputs[j].to(tl.uint32) << 16).to(tl.float32, bitcast=True)
            wf = (weights[j].to(tl.uint32) << 16).to(tl.float32, bitcast=True)
            acc = acc + wf[None, :, :] * xf[:, None, :]

    lo, hi = tl.split(tl.permute(tl.reshape(acc, (16, 2, 4)), (0, 2, 1)))
    one, two = tl.split(tl.reshape(lo + hi, (16, 2, 2)))
    p, q = tl.split(one + two)
    dst = tokens[:, None] * M + first + rows[None, :]
    tl.store(Y + dst, tl.reshape(p + q, (2, 8)))


def launch(x, weights, groups):
    """Caller checks TP1, two-row target verification and the six weight names."""
    import torch

    if not (
        type(groups) is int
        and groups in GROUP_COUNTS
        and x.is_cuda
        and x.shape == (2, WIDTH)
        and x.dtype == torch.bfloat16
        and x.is_contiguous()
        and len(weights) == len(ROWS)
        and all(
            w.device == x.device and w.shape == (n, WIDTH) and w.dtype == x.dtype and w.is_contiguous()
            for w, n in zip(weights, ROWS, strict=True)
        )
    ):
        raise ValueError(
            "Expected two contiguous Nano BF16 rows, six ordered matrices and a supported group count"
        )
    y = torch.empty((2, sum(ROWS)), dtype=torch.float32, device=x.device)
    args = [t.view(torch.uint16) for t in (x, *weights)]
    compiled = _project[(sum(ROWS) // 8,)](*args, y, WIDTH, sum(ROWS), groups, **OPTIONS)
    return y, compiled


def project(x, weights, groups):
    y, kernel = launch(x, weights, groups)
    if kernel.n_spills:
        raise RuntimeError("Shared Nano verification projection spilled")
    parts = y.bfloat16().split((sum(ROWS[:3]), *ROWS[3:]), dim=-1)
    return tuple(part.contiguous() for part in parts)
