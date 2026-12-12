"""TP1 Mini experiments. Import only from an explicitly staged single-token build."""
import torch
from vllm.triton_utils import tl, triton
from cdna2_inkling.ops.cdna2 import _e2m1, _e4m3, _quantize_rows


@triton.jit
def _mini_one(A, W, S, RowMax, WeightMax, Den, Ids, Out,
              K: tl.constexpr, N: tl.constexpr, REPEAT: tl.constexpr, NV: tl.constexpr,
              BN: tl.constexpr, BK: tl.constexpr, VECTOR: tl.constexpr, COMPACT: tl.constexpr):
    # One routed slot per program along axis 1. Slot order is the exact
    # argsort order, including on ties. The unsharded bank needs no map.
    slot = tl.program_id(1)
    src = slot // REPEAT
    e = tl.load(Ids + slot).to(tl.int32)
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    wrow = e * N + n
    group: tl.constexpr = 16 if NV else 32
    pack: tl.constexpr = 2 if NV else 1
    if VECTOR:
        sums = tl.full((BN, BK), 0, tl.float32)
    else:
        acc = tl.full((16, BN), 0, tl.float32)
    for start in range(0, K, BK):
        col = start + tl.arange(0, BK)
        a = tl.load(A + src * K + col)
        if COMPACT:
            # Read each packed byte and each scale just once per tile.
            pos = start // pack + tl.arange(0, BK // pack)
            raw = tl.load(W + wrow[:, None] * (K // pack) + pos[None, :])
            idx = start // group + tl.arange(0, BK // group)
            s = tl.load(S + wrow[:, None] * (K // group) + idx[None, :])
            if NV:
                pair = tl.join(raw & 15, raw >> 4)
                q = _e2m1(tl.reshape(pair, (BN, BK)).to(tl.int32))
                scale = _e4m3(s)
                w = tl.reshape(tl.reshape(q, (BN, BK // 16, 16)) * scale[:, :, None],
                               (BN, BK)).to(tl.float16)
            else:
                exponent = s.to(tl.int32)
                scale = tl.where(exponent == 0, tl.full((), 2.0**-127, tl.float32),
                                 (exponent << 23).to(tl.float32, bitcast=True))
                scale = tl.where(exponent == 255, float("nan"), scale)
                q = tl.reshape(_e4m3(raw), (BN, BK // 32, 32))
                w = tl.reshape(q * scale[:, :, None], (BN, BK)).to(tl.bfloat16)
        else:
            raw = tl.load(W + wrow[:, None] * (K // pack) + col[None, :] // pack)
            s = tl.load(S + wrow[:, None] * (K // group) + col[None, :] // group)
            if NV:
                nibble = (raw.to(tl.int32) >> ((col[None, :] & 1) * 4)) & 15
                w = (_e2m1(nibble) * _e4m3(s)).to(tl.float16)
            else:
                exponent = s.to(tl.int32)
                scale = tl.where(exponent == 0, tl.full((), 2.0**-127, tl.float32),
                                 (exponent << 23).to(tl.float32, bitcast=True))
                scale = tl.where(exponent == 255, float("nan"), scale)
                w = (_e4m3(raw) * scale).to(tl.bfloat16)
        if VECTOR:
            sums += w.to(tl.float32) * a[None, :].to(tl.float32)
        else:
            # Preserve the control's MFMA reduction order. Broadcast from
            # registers, without materializing 15 padded source rows.
            acc = tl.dot(tl.broadcast_to(a[None, :], (16, BK)), tl.trans(w), acc)
    if VECTOR:
        result = tl.sum(sums, 1)
    else:
        result = tl.sum(tl.where(tl.arange(0, 16)[:, None] == 0, acc, 0.0), 0)
    if NV:
        outer = (tl.load(RowMax + src) * tl.load(WeightMax + e)) * tl.div_rn(1.0, 1536.0 * tl.load(Den))
        result = result * outer
    tl.store(Out + slot * N + n, result.to(tl.bfloat16))


def launch(act, weight, scales, row_max, amax, denominator, ids, out, repeat, kind, bn, bk):
    nv = amax is not None
    k, n = act.shape[1], weight.shape[1]
    assert n % bn == k % bk == 0 and ids.is_contiguous()
    _mini_one[(n // bn, 8)](act, weight.view(torch.uint8), scales.view(torch.uint8), row_max,
                            amax if nv else row_max, denominator if nv else row_max, ids, out,
                            k, n, repeat, nv, bn, bk, kind == "vector", kind == "compact",
                            num_warps=2, num_stages=1, enable_fp_fusion=False)


def project_one(x, weight, scales, amax, denominator, ids, repeat, spec):
    m, k = x.shape
    nv = amax is not None
    assert x.is_contiguous() and (m, k, repeat) in ((1, 2304, 8), (8, 1152, 1))
    assert weight.shape == (128, 2304, k // (2 if nv else 1)) and ids.shape == (1, 8)
    act = torch.empty_like(x, dtype=torch.float16 if nv else torch.bfloat16)
    maxima = x.new_empty(m, dtype=torch.float32)
    _quantize_rows[(m,)](x, act, maxima, k, triton.next_power_of_2(k), nv, enable_fp_fusion=False)
    out = x.new_empty((8, 2304), dtype=torch.bfloat16)
    kind, bn, bk = spec[0 if nv else 1]
    launch(act, weight, scales, maxima, amax, denominator, ids, out, repeat, kind, bn, bk)
    return out
