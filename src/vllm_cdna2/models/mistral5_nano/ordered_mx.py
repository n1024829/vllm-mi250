"""Experimental serial TP1 MX projections for the Nano numerical study."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5 import mistral5_launch as launch
from vllm_cdna2.models.mistral5.mistral5_ops import _weights


@triton.jit
def _projection(
    X,
    W,
    S,
    Ids,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    MODE: tl.constexpr,
    REPEAT: tl.constexpr,
    B: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * B + tl.arange(0, B)
    if MODE == "packed":
        expert = tl.load(Ids + token).to(tl.int64)
        names = expert * N + rows[:, None]
    else:
        names = rows[:, None].to(tl.int64)
    sums = tl.full((B, 8), 0.0, tl.float32)
    for start in range(0, K, 32):
        a = tl.load(X + token // REPEAT * K + start + tl.arange(0, 32))
        w = _weights(W, S, names, start, K, B, 32, MODE)
        vals = w.to(tl.float32) * a[None, :].to(tl.float32)
        lo, hi = tl.split(tl.permute(tl.reshape(vals, (B, 2, 16)), (0, 2, 1)))
        v1, v2 = tl.split(tl.permute(tl.reshape(lo, (B, 2, 8)), (0, 2, 1)))
        v3, v4 = tl.split(tl.permute(tl.reshape(hi, (B, 2, 8)), (0, 2, 1)))
        sums = sums + v1 + v2 + v3 + v4
    left, right = tl.split(tl.permute(tl.reshape(sums, (B, 2, 4)), (0, 2, 1)))
    a0, a1 = tl.split(tl.reshape(left + right, (B, 2, 2)))
    left, r = tl.split(a0 + a1)
    tl.store(Y + token * N + rows, (left + r).to(tl.bfloat16))


@triton.jit
def _accumulate(sums, w, a, B: tl.constexpr):
    vals = w.to(tl.float32) * a[None, :].to(tl.float32)
    lo, hi = tl.split(tl.permute(tl.reshape(vals, (B, 2, 16)), (0, 2, 1)))
    v1, v2 = tl.split(tl.permute(tl.reshape(lo, (B, 2, 8)), (0, 2, 1)))
    v3, v4 = tl.split(tl.permute(tl.reshape(hi, (B, 2, 8)), (0, 2, 1)))
    x1, x2 = tl.split(tl.permute(tl.reshape(v1, (B, 2, 4)), (0, 2, 1)))
    x3, x4 = tl.split(tl.permute(tl.reshape(v2, (B, 2, 4)), (0, 2, 1)))
    x5, x6 = tl.split(tl.permute(tl.reshape(v3, (B, 2, 4)), (0, 2, 1)))
    x7, x8 = tl.split(tl.permute(tl.reshape(v4, (B, 2, 4)), (0, 2, 1)))
    return sums + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8


@triton.jit
def _finish(sums, B: tl.constexpr):
    left, right = tl.split(tl.permute(tl.reshape(sums, (B, 2, 2)), (0, 2, 1)))
    a0, a1 = tl.split(left)
    a2, a3 = tl.split(right)
    return (a0 + a1 + a2 + a3).to(tl.bfloat16)


@triton.jit
def _expert_sums(
    X,
    W,
    S,
    Ids,
    K: tl.constexpr,
    N: tl.constexpr,
    REPEAT: tl.constexpr,
    B: tl.constexpr,
    TILED: tl.constexpr,
    STORAGE: tl.constexpr = 0,
):
    """BF16 bmm in the pinned CPU build uses four ordered partial sums."""
    token = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * B + tl.arange(0, B)
    expert = tl.load(Ids + token).to(tl.int64)
    if TILED:
        # One wave can read a subrange of a physical tile. K still advances
        # by the full stored stride, including the other waves' columns.
        stride: tl.constexpr = STORAGE if STORAGE else B
        tl.static_assert(stride % B == 0 and N % stride == 0)
        first = tl.program_id(1) * B
        base = (expert * N + first // stride * stride) * (K // 32)
        names = base + first % stride + tl.arange(0, B)[:, None]
    else:
        names = expert * N + rows[:, None]
    sums = tl.full((B, 4), 0.0, tl.float32)
    for start in range(0, K, 32):
        a = tl.load(X + token // REPEAT * K + start + tl.arange(0, 32))
        if TILED:
            w = _weights(W, S, names + (start // 32) * stride, 0, 32, B, 32, "packed")
        else:
            w = _weights(W, S, names, start, K, B, 32, "packed")
        vals = w.to(tl.float32) * a[None, :].to(tl.float32)
        lo, hi = tl.split(tl.permute(tl.reshape(vals, (B, 2, 16)), (0, 2, 1)))
        v1, v2 = tl.split(tl.permute(tl.reshape(lo, (B, 2, 8)), (0, 2, 1)))
        v3, v4 = tl.split(tl.permute(tl.reshape(hi, (B, 2, 8)), (0, 2, 1)))
        x1, x2 = tl.split(tl.permute(tl.reshape(v1, (B, 2, 4)), (0, 2, 1)))
        x3, x4 = tl.split(tl.permute(tl.reshape(v2, (B, 2, 4)), (0, 2, 1)))
        x5, x6 = tl.split(tl.permute(tl.reshape(v3, (B, 2, 4)), (0, 2, 1)))
        x7, x8 = tl.split(tl.permute(tl.reshape(v4, (B, 2, 4)), (0, 2, 1)))
        sums = sums + x1 + x2 + x3 + x4 + x5 + x6 + x7 + x8
    return sums


@triton.jit
def _expert_four(
    X,
    W,
    S,
    Ids,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    REPEAT: tl.constexpr,
    B: tl.constexpr,
    TILED: tl.constexpr = False,
    STORAGE: tl.constexpr = 0,
):
    token = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * B + tl.arange(0, B)
    sums = _expert_sums(X, W, S, Ids, K, N, REPEAT, B, TILED, STORAGE)
    left, right = tl.split(tl.permute(tl.reshape(sums, (B, 2, 2)), (0, 2, 1)))
    a0, a1 = tl.split(left)
    a2, a3 = tl.split(right)
    tl.store(Y + token * N + rows, (a0 + a1 + a2 + a3).to(tl.bfloat16))


@triton.jit
def _expert_stream(
    X,
    W,
    S,
    Ids,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    REPEAT: tl.constexpr,
    B: tl.constexpr,
):
    """Single-token ordered projection with BK=128 loads split to four K groups."""
    token = tl.program_id(0).to(tl.int64)
    rows = tl.program_id(1) * B + tl.arange(0, B)
    expert = tl.load(Ids + token).to(tl.int64)
    names = expert * N + rows[:, None]
    base = token // REPEAT * K
    sums = tl.full((B, 4), 0.0, tl.float32)
    for start in range(0, K, 128):
        w = _weights(W, S, names, start, K, B, 128, "packed")
        a = tl.load(X + base + start + tl.arange(0, 128))
        w_lo, w_hi = tl.split(tl.permute(tl.reshape(w, (B, 2, 64)), (0, 2, 1)))
        a_lo, a_hi = tl.split(tl.permute(tl.reshape(a, (2, 64)), (1, 0)))
        w0, w1 = tl.split(tl.permute(tl.reshape(w_lo, (B, 2, 32)), (0, 2, 1)))
        a0, a1 = tl.split(tl.permute(tl.reshape(a_lo, (2, 32)), (1, 0)))
        sums = _accumulate(sums, w0, a0, B)
        sums = _accumulate(sums, w1, a1, B)
        w2, w3 = tl.split(tl.permute(tl.reshape(w_hi, (B, 2, 32)), (0, 2, 1)))
        a2, a3 = tl.split(tl.permute(tl.reshape(a_hi, (2, 32)), (1, 0)))
        sums = _accumulate(sums, w2, a2, B)
        sums = _accumulate(sums, w3, a3, B)
    tl.store(Y + token * N + rows, _finish(sums, B))


@triton.jit
def _expert_groups(
    X,
    W,
    S,
    Owners,
    Slots,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    REPEAT: tl.constexpr,
    B: tl.constexpr,
):
    """Decode one weight group and apply it to up to four contiguous routes."""
    i = tl.program_id(0).to(tl.int64)
    routes = tl.num_programs(0).to(tl.int64)
    owner = tl.load(Owners + i).to(tl.int64)
    previous = tl.load(Owners + i - 1, mask=i > 0, other=-1).to(tl.int64)
    if (i % 4 != 0) & (owner == previous):
        return
    end = tl.minimum(((i // 4) + 1) * 4, routes)

    j1 = i + 1
    member1 = j1 < end
    owner1 = tl.load(Owners + j1, mask=member1, other=-1).to(tl.int64)
    member1 = member1 & (owner1 == owner)
    slot1 = tl.load(Slots + j1, mask=member1, other=0).to(tl.int64)
    valid1 = member1 & (slot1 >= 0) & (slot1 < routes)

    j2 = i + 2
    member2 = member1 & (j2 < end)
    owner2 = tl.load(Owners + j2, mask=member2, other=-1).to(tl.int64)
    member2 = member2 & (owner2 == owner)
    slot2 = tl.load(Slots + j2, mask=member2, other=0).to(tl.int64)
    valid2 = member2 & (slot2 >= 0) & (slot2 < routes)

    j3 = i + 3
    member3 = member2 & (j3 < end)
    owner3 = tl.load(Owners + j3, mask=member3, other=-1).to(tl.int64)
    member3 = member3 & (owner3 == owner)
    slot3 = tl.load(Slots + j3, mask=member3, other=0).to(tl.int64)
    valid3 = member3 & (slot3 >= 0) & (slot3 < routes)

    slot0 = tl.load(Slots + i).to(tl.int64)
    valid0 = (slot0 >= 0) & (slot0 < routes)
    rows = tl.program_id(1) * B + tl.arange(0, B)
    names = owner * N + rows[:, None]
    acc0 = tl.full((B, 4), 0.0, tl.float32)
    acc1 = tl.full((B, 4), 0.0, tl.float32)
    acc2 = tl.full((B, 4), 0.0, tl.float32)
    acc3 = tl.full((B, 4), 0.0, tl.float32)
    for start in range(0, K, 32):
        w = _weights(W, S, names, start, K, B, 32, "packed")
        if valid0:
            a0 = tl.load(X + slot0 // REPEAT * K + start + tl.arange(0, 32))
            acc0 = _accumulate(acc0, w, a0, B)
        if valid1:
            a1 = tl.load(X + slot1 // REPEAT * K + start + tl.arange(0, 32))
            acc1 = _accumulate(acc1, w, a1, B)
        if valid2:
            a2 = tl.load(X + slot2 // REPEAT * K + start + tl.arange(0, 32))
            acc2 = _accumulate(acc2, w, a2, B)
        if valid3:
            a3 = tl.load(X + slot3 // REPEAT * K + start + tl.arange(0, 32))
            acc3 = _accumulate(acc3, w, a3, B)
    if valid0:
        tl.store(Y + slot0 * N + rows, _finish(acc0, B))
    if valid1:
        tl.store(Y + slot1 * N + rows, _finish(acc1, B))
    if valid2:
        tl.store(Y + slot2 * N + rows, _finish(acc2, B))
    if valid3:
        tl.store(Y + slot3 * N + rows, _finish(acc3, B))


@triton.jit
def _expert_pairs(
    X,
    W,
    S,
    Owners,
    Slots,
    Y,
    K: tl.constexpr,
    N: tl.constexpr,
    REPEAT: tl.constexpr,
    B: tl.constexpr,
    TILED: tl.constexpr = False,
    STORAGE: tl.constexpr = 0,
):
    # Ten slots per row guarantees a partner, even for an odd row count.
    i = tl.program_id(0)
    expert = tl.load(Owners + i).to(tl.int64)
    paired = expert == tl.load(Owners + (i ^ 1)).to(tl.int64)
    if paired & ((i & 1) != 0):
        return
    rows = tl.program_id(1) * B + tl.arange(0, B)
    if TILED:
        stride: tl.constexpr = STORAGE if STORAGE else B
        tl.static_assert(stride % B == 0 and N % stride == 0)
        first = tl.program_id(1) * B
        base = (expert * N + first // stride * stride) * (K // 32)
        names = base + first % stride + tl.arange(0, B)[:, None]
    else:
        names = expert * N + rows[:, None]
    slot0 = tl.load(Slots + i)
    left = tl.full((B, 4), 0.0, tl.float32)
    if paired:
        slot1 = tl.load(Slots + i + 1)
        right = tl.full((B, 4), 0.0, tl.float32)
        for start in range(0, K, 32):
            if TILED:
                w = _weights(W, S, names + (start // 32) * stride, 0, 32, B, 32, "packed")
            else:
                w = _weights(W, S, names, start, K, B, 32, "packed")
            cols = start + tl.arange(0, 32)
            a = tl.load(X + slot0 // REPEAT * K + cols)
            b = tl.load(X + slot1 // REPEAT * K + cols)
            left = _accumulate(left, w, a, B)
            right = _accumulate(right, w, b, B)
        tl.store(Y + slot1 * N + rows, _finish(right, B))
    else:
        for start in range(0, K, 32):
            if TILED:
                w = _weights(W, S, names + (start // 32) * stride, 0, 32, B, 32, "packed")
            else:
                w = _weights(W, S, names, start, K, B, 32, "packed")
            a = tl.load(X + slot0 // REPEAT * K + start + tl.arange(0, 32))
            left = _accumulate(left, w, a, B)
    tl.store(Y + slot0 * N + rows, _finish(left, B))


def projector(
    *,
    experts=False,
    panels=False,
    four=False,
    max_rows=1,
    tiles=(0, 0),
    dispatch=None,
    single=None,
    expert_tile=16,
    reuse=False,
    expert_dispatch=None,
    stream=False,
    groups=False,
):
    if four and not experts:
        raise ValueError("Four-lane accumulation is specific to the expert bmm")
    if len(tiles) != 2 or any(b not in (0, 8, 16, 32) for b in tiles) or (any(tiles) and not four):
        raise ValueError("Expected ordered W1 and W2 tile widths")
    if single is not None and (
        tiles != (32, 32) or len(single) != 2 or any(w not in (8, 16, 32) for w in single)
    ):
        raise ValueError("Single-row widths require two 32-column banks")
    if expert_tile not in (8, 16, 32) or ((expert_tile != 16 or reuse) and not four):
        raise ValueError("Expected ordered four-way expert options")
    if expert_tile != 16 and (any(tiles) or single is not None):
        raise ValueError("Expert tile width conflicts with Petit tiles")
    if not isinstance(stream, bool) or not isinstance(groups, bool):
        raise ValueError("Expected boolean MXFP4 experiment switches")
    if (stream or groups) and not (experts and four):
        raise ValueError("MXFP4 experiments require the ordered four-way expert bmm")
    if (stream or groups) and (any(tiles) or single is not None or expert_tile != 16 or reuse):
        raise ValueError("MXFP4 experiments require default Petit, single and expert layout")
    layout_dispatch = dispatch if any(tiles) else None
    if expert_dispatch is not None:
        m2_dispatch = expert_dispatch
    elif dispatch is not None and not any(tiles) and single is None:
        m2_dispatch = dispatch
    else:
        m2_dispatch = None
    base = launch.project

    def project(x, w, s, ids, out, mode, *, repeat=1, routing=None):
        if mode == "bf16" or (mode == "packed" and not experts):
            return base(x, w, s, ids, out, mode, repeat=repeat, routing=routing)
        n, k = out.shape[1], x.shape[1]
        packed = mode == "packed"
        tile = tiles[0 if repeat == 10 else 1] if packed else 0
        if tile:
            geometry = (512, n // tile, k // 32, tile)
            valid = (
                w.shape == (*geometry, 16)
                and s.shape == geometry
                and w.dtype == s.dtype == torch.uint8
                and x.dtype == out.dtype == torch.bfloat16
                and ids.dtype == torch.int32
                and all(t.device == x.device for t in (w, s, ids, out))
            )
        elif packed:
            valid = w.shape == (512, n, k // 2) and s.shape == (512, n, k // 32)
        else:
            valid = w.shape[-2:] == (n, k) and s.shape[-2:] == (n, k // 32)
        route_allowed = packed and ((reuse and 16 < len(ids) <= 512) or (groups and 2 <= len(ids) <= 512))
        if groups and packed and not 1 <= len(ids) <= 512:
            raise ValueError("Grouped projection supports one to 512 rows")
        if groups and packed and len(ids) > 1 and routing is None:
            raise ValueError("Grouped projection requires sorted expert routes")
        if groups and packed and len(ids) > 1 and n % 16:
            raise ValueError("Grouped projection expects complete 16-column output tiles")
        if (
            (routing is not None and not route_allowed)
            or not 1 <= len(out) <= max_rows * (10 if packed else 1)
            or k % 32
            or n % 8
            or len(x) * repeat != len(out)
            or mode not in ("trunc_signed", "lookup", "packed")
            or not valid
            or (
                packed
                and (repeat not in (1, 10) or ids.shape != (len(out) // 10, 10) or ids.numel() != len(out))
            )
            or not all(v.is_contiguous() and v.is_cuda for v in (x, w, s, ids, out))
        ):
            raise ValueError("Invalid ordered TP1 projection")
        if packed and four:
            adaptive = single is not None and len(out) == 10
            if adaptive:
                width = single[0 if repeat == 10 else 1]
            elif tile:
                width = tile
            elif len(ids) == 1 and n % expert_tile == 0:
                width = expert_tile
            else:
                width = 16
            if n % width:
                raise ValueError("Expected complete expert tiles")
            options = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
            if routing is not None:
                # Route invariants (sorted owners, permutation slots, bounds)
                # come from Ordered.expert_routes() via torch.sort. Validate
                # metadata only here so the hot path has no host readback/sync.
                try:
                    owners, slots = routing
                except (TypeError, ValueError) as exc:
                    raise ValueError("Invalid sorted expert routes") from exc
                if (
                    not isinstance(owners, torch.Tensor)
                    or not isinstance(slots, torch.Tensor)
                    or owners.dtype != torch.int32
                    or slots.dtype != torch.int64
                    or any(
                        t.shape != (len(out),) or t.device != ids.device or not t.is_contiguous()
                        for t in (owners, slots)
                    )
                ):
                    raise ValueError("Invalid sorted expert routes")
                if groups:
                    _expert_groups[(len(out), n // 16)](
                        x,
                        w,
                        s,
                        owners,
                        slots,
                        out,
                        k,
                        n,
                        repeat,
                        16,
                        **options,
                    )
                    name = "groups"
                else:
                    _expert_pairs[(len(out), n // width)](
                        x,
                        w,
                        s,
                        owners,
                        slots,
                        out,
                        k,
                        n,
                        repeat,
                        width,
                        bool(tile),
                        0,
                        **options,
                    )
                    name = "pairs"
            else:
                if stream and len(ids) == 1 and not tile and not adaptive and n % 16 == 0 and k % 128 == 0:
                    _expert_stream[(len(out), n // 16)](
                        x,
                        w,
                        s,
                        ids,
                        out,
                        k,
                        n,
                        repeat,
                        16,
                        **options,
                    )
                    name = "stream"
                else:
                    _expert_four[(len(out), n // width)](
                        x,
                        w,
                        s,
                        ids,
                        out,
                        k,
                        n,
                        repeat,
                        width,
                        bool(tile),
                        STORAGE=tile if adaptive else 0,
                        **options,
                    )
                    name = f"tile{width}"
            if layout_dispatch is not None:
                layout_dispatch[("w1" if repeat == 10 else "w2", width if adaptive else tile)] += 1
            if m2_dispatch is not None:
                m2_dispatch[name] += 1
            return
        if panels:
            from vllm_cdna2.models.mistral5_nano.ordered_panel import project as run

            return run(x, w, s, ids, out, mode, repeat)
        _projection[(len(out), n // 8)](
            x, w, s, ids, out, k, n, mode, repeat, 8, num_warps=1, num_stages=1, enable_fp_fusion=False
        )

    return project


@contextmanager
def ordered_mx(*, experts=False, panels=False, four=False):
    with patch.object(launch, "project", projector(experts=experts, panels=panels, four=four)):
        yield
