"""CPU oracle for opt-in FP16 arithmetic on Nano MXFP4 experts.

No Triton or device imports: the draft CPU tier exercises this specification
without the pinned runtime.
"""

import math

import torch

BM = 16
BN = 32

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_NIBBLE = tuple(math.copysign(_E2M1[code & 7], -1.0 if code & 8 else 1.0) for code in range(16))


def decode_weights(raw, scales):
    """Decode FP4 bytes to exact FP16 E2M1 operands and FP32 group scales.

    ``raw`` has shape ``(..., K // 2)`` and ``scales`` has shape
    ``(..., K // 32)``. Low nibbles come first. The publisher scale is kept
    separate so small E8M0 exponents do not underflow FP16.
    """
    if (
        not isinstance(raw, torch.Tensor)
        or not isinstance(scales, torch.Tensor)
        or raw.dtype != torch.uint8
        or scales.dtype != torch.uint8
        or not raw.is_contiguous()
        or not scales.is_contiguous()
        or raw.ndim < 1
        or scales.ndim < 1
        or raw.shape[:-1] != scales.shape[:-1]
        or scales.shape[-1] * 32 != raw.shape[-1] * 2
        or raw.shape[-1] < 1
    ):
        raise ValueError("Expected aligned MXFP4 bytes and complete scale groups")
    table = torch.tensor(_NIBBLE, dtype=torch.float16, device=raw.device)
    codes = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2).long()
    weights = table[codes]
    u = scales.to(torch.int64)
    power = (u << 23).to(torch.int32).view(torch.float32)
    tiny = torch.full_like(power, 2.0**-127)
    nan = torch.full_like(power, float("nan"))
    factors = torch.where(u == 0, tiny, torch.where(u == 255, nan, power))
    return weights, factors


def validate(x, w, s, out, repeat, routing):
    if not isinstance(x, torch.Tensor) or x.ndim != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("Expected a contiguous BF16 activation matrix")
    device = x.device
    if not isinstance(out, torch.Tensor) or out.ndim != 2 or out.dtype != torch.bfloat16:
        raise ValueError("Expected a BF16 output matrix")
    if out.device != device or not out.is_contiguous():
        raise ValueError("Output must share the activation device and be contiguous")
    if not isinstance(w, torch.Tensor) or w.ndim != 3 or w.dtype != torch.uint8:
        raise ValueError("Expected a packed rank-three MXFP4 weight bank")
    if not isinstance(s, torch.Tensor) or s.ndim != 3 or s.dtype != torch.uint8:
        raise ValueError("Expected rank-three MXFP4 scale bytes")
    if w.device != device or s.device != device or not w.is_contiguous() or not s.is_contiguous():
        raise ValueError("MXFP4 operands must share the activation device and be contiguous")
    if type(repeat) is not int or repeat not in (1, 10):
        raise ValueError("FP16 MXFP4 projection expects repeat 1 or 10")
    rows, k = x.shape
    out_rows, n = out.shape
    e, wn, wk = w.shape
    if not (rows and k and n and e) or wk * 2 != k or wn != n:
        raise ValueError("Mismatched projection operands")
    if k % 32 or n % 32:
        raise ValueError("Expected complete 32-value MX groups and output tiles")
    if tuple(s.shape) != (e, n, k // 32) or w.shape != (e, n, k // 2):
        raise ValueError("Mismatched packed weight or scale geometry")
    if out_rows != rows * repeat or out_rows % 10:
        raise ValueError("Mismatched output rows")
    if (
        not isinstance(routing, (tuple, list))
        or len(routing) != 3
        or not all(isinstance(t, torch.Tensor) for t in routing)
    ):
        raise ValueError("Expected aligned routing slots, owners and end")
    slots, owners, end = routing
    if (
        slots.dtype != torch.int32
        or owners.dtype != torch.int32
        or end.dtype != torch.int32
        or slots.device != device
        or owners.device != device
        or end.device != device
        or not slots.is_contiguous()
        or not owners.is_contiguous()
        or not end.is_contiguous()
        or end.numel() != 1
        or slots.numel() != BM * owners.numel()
        or not owners.numel()
    ):
        raise ValueError("Mismatched routing buffers")
    if end.device.type == "cpu":
        end_value = int(end.item())
        if not 0 <= end_value <= slots.numel() or end_value % BM:
            raise ValueError("Invalid routing end")
    return rows, k, n, e, out_rows


def accumulate(x, w, s, out_rows, n, routing, repeat):
    slots, owners, end = routing
    end_value = int(end.item())
    if not 0 <= end_value <= slots.numel() or end_value % BM:
        raise ValueError("Invalid routing end")
    result = torch.zeros((out_rows, n), dtype=torch.float32)
    cache = {}
    for block in range(end_value // BM):
        expert = int(owners[block].item())
        if not 0 <= expert < w.shape[0]:
            raise ValueError("Invalid expert owner")
        live = slots[block * BM : (block + 1) * BM].tolist()
        active = [(slot, slot // repeat) for slot in live if 0 <= slot < out_rows]
        if not active:
            continue
        if expert not in cache:
            cache[expert] = decode_weights(w[expert], s[expert])
        weight, factors = cache[expert]
        slots_t = torch.tensor([slot for slot, _ in active], dtype=torch.long)
        src = torch.tensor([source for _, source in active], dtype=torch.long)
        a = x[src].to(torch.float16).float()
        wf = weight.float()
        groups = x.shape[1] // 32
        for first in range(0, n, BN):
            cols = slice(first, first + BN)
            tile = wf[cols]
            acc = torch.zeros((len(active), tile.shape[0]), dtype=torch.float32)
            for group in range(groups):
                start = group * 32
                products = a[:, start : start + 32] @ tile[:, start : start + 32].T
                acc += products * factors[cols, group][None, :]
            result[slots_t, cols] = acc
    return result


def reference(x, w, s, out, routing, repeat):
    """CPU oracle for the FP16 kernel's arithmetic and route-slot contract."""
    _rows, _k, n, _e, out_rows = validate(x, w, s, out, repeat, routing)
    out.copy_(accumulate(x, w, s, out_rows, n, routing, repeat).to(torch.bfloat16))
