"""Diagnostic-only checks for the packed Nano expert comparison on identical operands."""

from scripts.nano_mxfp4_qualify import diff_stats
from vllm_cdna2.models.mistral5_nano.nano_full import require


def routes(ids, pattern):
    """Retain recorded slot order or replace only the expert assignment."""
    import torch

    require(
        ids.ndim == 2
        and ids.shape[1] == 10
        and 0 < len(ids) <= 512
        and ids.dtype == torch.int32
        and ((0 <= ids) & (ids < 512)).all()
        and (ids.sort(dim=1).values.diff(dim=1) > 0).all(),
        "Invalid recorded expert IDs",
    )
    if pattern == "recorded":
        return ids.clone()
    if pattern == "skew":
        return ids[:1].expand_as(ids).contiguous()
    require(pattern == "disjoint", "Unknown route pattern")
    # Adjacent groups are disjoint. After 512 assignments the bank wraps.
    return torch.arange(ids.numel(), device=ids.device, dtype=ids.dtype).view_as(ids) % 512


def check_tiles(ids, routing, width):
    """Prove that every live slot occurs once under its actual expert owner."""
    import torch

    slots, owners, end = routing
    n = ids.numel()
    require(
        width in (16, 32)
        and slots.ndim == owners.ndim == 1
        and len(slots) == width * len(owners)
        and end.shape == (1,)
        and slots.dtype == owners.dtype == end.dtype == torch.int32,
        "Invalid expert layout",
    )
    used = int(end.item())
    require(n <= used <= len(slots) and used % width == 0, "Invalid expert extent")
    active = (slots[:used] >= 0) & (slots[:used] < n)
    live = slots[:used][active].long()
    require(
        torch.equal(live.sort().values, torch.arange(n, device=live.device))
        and torch.equal(owners.repeat_interleave(width)[:used][active], ids.flatten()[live]),
        "Incorrect expert permutation",
    )
    return dict(
        tokens=len(ids),
        active_experts=ids.unique().numel(),
        live=n,
        padding=used - n,
        launched=len(slots),
        route_bytes=sum(t.numel() * t.element_size() for t in routing),
    )


def inspect_dots(x, bank, ids, repeat, ordered, trial):
    """Recompute the first and largest disputed W1 or W2 dot using the same prepared input."""
    import torch

    from vllm_cdna2.models.mistral5.mistral5_fast import _decode_pairs

    raw, scale = bank
    k = x.shape[1]
    require(
        repeat in (1, 10)
        and len(x) * repeat == ids.numel()
        and ordered.shape == trial.shape == (ids.numel(), raw.shape[1])
        and x.dtype == ordered.dtype == trial.dtype == torch.bfloat16
        and torch.isfinite(x).all()
        and torch.isfinite(ordered).all()
        and torch.isfinite(trial).all(),
        "Invalid expert operands",
    )
    record = diff_stats(torch, ordered, trial)
    if not record["mismatch_words"]:
        return record
    maximum = int((ordered.float() - trial.float()).abs().argmax())
    probes = []
    for pos in sorted({record["first_mismatch_index"], maximum}):
        slot, col = divmod(pos, raw.shape[1])
        expert = int(ids.flatten()[slot])
        a = x[slot // repeat].cpu().double()
        w = _decode_pairs(raw[expert, col : col + 1].cpu(), scale[expert, col : col + 1].cpu())
        prod = a * w[0].double()
        ref = prod.sum()
        # Gamma_k bounds the FP32 reduction. Account for the final BF16 store too.
        ku = k * 2**-24
        error = ku / (1 - ku) * prod.abs().sum()
        limit = error + (ref.abs() + error) * 2**-8 + torch.finfo(torch.bfloat16).tiny
        values = [float(t[slot, col]) for t in (ordered, trial)]
        require(all(abs(y - ref) <= limit for y in values), "Unexplained expert dot error")
        nearest = float(ref.float().bfloat16())
        probes.append(dict(index=pos, matches=[v == nearest for v in values], bound=float(limit)))
    return dict(**record, probes=probes)
