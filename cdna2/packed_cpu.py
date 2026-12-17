"""Bounded PyTorch reference for prepared CDNA2 expert operands."""
import torch


def decode(p, raw, scale, global_scale=None):
    """Decode a slice of one expert bank using PyTorch's FP8 conversion."""
    if p.fmt == "mxfp8":
        q = raw.view(torch.float8_e4m3fn).float()
    else:
        positive = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], dtype=torch.float32)
        codes = torch.stack((raw & 15, raw >> 4), dim=-1).flatten(-2)
        q = torch.cat((positive, -positive))[codes.long()]
    q = q.reshape(len(raw), -1, p.group)
    if p.fmt == "modelopt_nvfp4":
        block = scale.view(torch.float8_e4m3fn).float() * global_scale
        result = (q * block.unsqueeze(-1)).bfloat16()
    elif p.fmt == "nvfp4":
        result = (q * scale.view(torch.float8_e4m3fn).float().unsqueeze(-1)).half()
    else:
        result = torch.ldexp(q.double(), scale.int().unsqueeze(-1) - 127)
        result.masked_fill_((scale == 255).unsqueeze(-1), float("nan"))
        result = result.bfloat16()
    return result.reshape(len(raw), p.k)


def reference(p, x, weight, scales, routing, row_max, weight_max, denominator):
    slots, owners, padded = routing
    end = padded.item()
    if not 0 <= end <= len(slots) or end % 16:
        raise ValueError("Invalid padded length")
    rows = len(x) * p.repeat
    active, seen = {}, set()
    for i, e in enumerate(owners[:end // 16].tolist()):
        if e == -1:
            continue
        if not 0 <= e < p.experts:
            raise ValueError("Invalid expert index")
        for r in slots[i * 16:i * 16 + 16].tolist():
            if r == rows:
                continue
            if not 0 <= r < rows or r in seen:
                raise ValueError("Invalid or repeated route slot")
            seen.add(r)
            active.setdefault(e, []).append(r)
    out = torch.zeros((rows, p.n), dtype=torch.bfloat16)
    for e, ids in active.items():
        source = torch.tensor(ids) // p.repeat
        values = x[source].float()
        if p.fmt == "nvfp4":
            outer = (row_max[source] * weight_max[e]) * (1536 * denominator).reciprocal()
        for first in range(0, p.n, 256):
            cols = slice(first, first + 256)
            global_scale = weight_max[e] if p.fmt == "modelopt_nvfp4" else None
            w = decode(p, weight[e, cols], scales[e, cols], global_scale)
            if p.fmt == "mxfp4":
                # Follow the eager routed BF16 matrix-vector operation. A
                # multi-row FP32 GEMM changes the reduction order on this CPU.
                result = torch.bmm(w.expand(len(ids), -1, -1), x[source, :, None]).squeeze(-1)
            else:
                result = values @ w.float().T
            if p.fmt == "nvfp4":
                result *= outer[:, None]
            elif p.fmt in ("modelopt_nvfp4", "quark_mxfp4") and row_max is not None:
                result *= row_max[ids, None]
            out[ids, cols] = result.bfloat16()
    return out
