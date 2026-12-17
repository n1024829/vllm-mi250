"""Quark MXFP4 W4A4 adapter for Mistral's local routed expert projections."""
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import ml4, packed

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, eq=False)
class Bank:
    """Contiguous low-nibble-first E2M1 and E8M0 per 32. Validate before capture."""
    weight: "Tensor"
    weight_scale: "Tensor"

    def __post_init__(self):
        import torch

        w, s = self.weight, self.weight_scale
        if not isinstance(w, torch.Tensor) or w.ndim != 3 or w.dtype != torch.uint8 or not w.is_contiguous():
            raise ValueError("Expected contiguous U8 packed weights [E,N,K/2]")
        p = self.projection(1)
        if (not isinstance(s, torch.Tensor) or s.device != w.device or not s.is_contiguous()
                or s.dtype != torch.uint8 or s.shape != p.scale_shape):
            raise ValueError("Expected one contiguous E8M0 scale per 32 weights")
        if s.max().item() == 255:
            raise ValueError("Reserved E8M0 scale")

    def projection(self, repeat):
        e, n, half = self.weight.shape
        return packed.Projection("quark_mxfp4", e, n, half * 2, repeat)

    @classmethod
    def gate_up(cls, gate, up):
        import torch

        if (not isinstance(gate, cls) or not isinstance(up, cls)
                or gate.weight.shape != up.weight.shape or gate.weight.device != up.weight.device):
            raise ValueError("Gate/up layout mismatch")
        return cls(torch.cat([gate.weight, up.weight], dim=1),
                   torch.cat([gate.weight_scale, up.weight_scale], dim=1))


def prepare(x, bank):
    """Dynamic Quark 'even' scale selection and E2M1 ties-to-even, returned as BF16."""
    import torch

    packed._check_input(x, bank.weight)
    if (x.dtype != torch.bfloat16 or x.device != bank.weight.device or not x.is_contiguous()
            or x.shape[1] != bank.weight.shape[2] * 2 or not 0 < x.numel() < 2**31):
        raise ValueError("Invalid Quark activation matrix")
    if x.is_cuda:
        from .quark_ops import qdq
        with torch.cuda.device(x.device):
            out = torch.empty_like(x)
            groups = x.numel() // 32
            qdq[((groups+7)//8,)](x, out, groups, BLOCK=8, num_warps=2, enable_fp_fusion=False)
            return out
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite activation")
    a = x.float().view(-1, 32)
    peak = a.abs().amax(1, keepdim=True)
    # Carry into the next exponent at 1.75 * 2**e, then subtract E2M1 emax.
    exponent = ((peak.view(torch.int32) + (1 << 21)) >> 23) - 127 - 2
    scale = torch.exp2(exponent.clamp_min(-127).float())
    v = a.abs() / scale
    # Round the significand on each binade, including the half-unit grid below 1.
    step = torch.where(v < 2, .5, torch.where(v < 4, 1., 2.))
    mag = (torch.round(v / step) * step).clamp_max(6)
    result = torch.copysign(mag * scale, a).view_as(x).bfloat16()
    if not torch.isfinite(result).all():
        raise ValueError("MXFP4 activation exceeds BF16 range")
    return result


def prepare_down(pairs, bank):
    """Fuse SiLU, multiplication and dynamic W2 quantisation. CPU provides the two-step control."""
    import torch

    if not isinstance(bank, Bank):
        raise ValueError("Expected a Quark W2 bank")
    packed._check_input(pairs, bank.weight)
    k = bank.weight.shape[2] * 2
    if (pairs.dtype != torch.bfloat16 or pairs.device != bank.weight.device or not pairs.is_contiguous()
            or pairs.shape[1] != 2*k or not 0 < pairs.numel() < 2**31):
        raise ValueError("Invalid Quark gate/up matrix")
    if not pairs.is_cuda:
        return prepare(ml4.activate(pairs), bank)
    from .quark_ops import silu_qdq
    with torch.cuda.device(pairs.device):
        out = pairs.new_empty((len(pairs), k))
        silu_qdq[(len(pairs), (k+255)//256)](pairs, out, K=k, BLOCK=8, num_warps=2, enable_fp_fusion=False)
        return out


def project(x, bank, routing, repeat=1, *, gains=None, variant="lookup", prepared=False):
    """Accept an aligned route or a flat int32 tensor of four local IDs for one token.

    Use prepared=True only with the output of prepare() or prepare_down().
    """
    import torch

    if not isinstance(bank, Bank) or type(prepared) is not bool:
        raise ValueError("Expected a Quark bank and boolean prepared flag")
    p = bank.projection(repeat)
    p.schedule(variant)
    packed._check_input(x, bank.weight)
    if isinstance(routing, torch.Tensor):
        routing = (None, routing, None)
    packed._validate(p, x, bank.weight, bank.weight_scale, routing, gains, None, None)
    if routing[0] is None and not x.is_cuda:
        # CPU reference keeps its independent sorted-slot implementation.
        ids = [i if 0 <= i < p.experts else -1 for i in routing[1].tolist()]
        routing = tuple(torch.tensor(v, dtype=torch.int32) for v in packed.align(ids, 0, p.experts))
    a = x if prepared else prepare(x, bank)
    return packed._apply(p, a, bank.weight, bank.weight_scale, routing, gains, None, None, variant)


def routed(x, w13, w2, routing, gains, *, variant="lookup", fuse=False):
    """Return the summed local routed branch only. Caller owns shared experts and collectives."""
    import torch

    if (type(fuse) is not bool or not isinstance(w13, Bank) or not isinstance(w2, Bank)
            or not isinstance(gains, torch.Tensor) or gains.ndim != 2 or gains.shape[0] != len(x)
            or gains.device != x.device or gains.dtype != torch.float32 or not gains.is_contiguous()
            or not 0 < gains.shape[1] or w13.weight.shape[0] != w2.weight.shape[0]
            or w13.weight.shape[1] != w2.weight.shape[2] * 4 or w2.weight.shape[1] != x.shape[1]):
        raise ValueError("Incompatible routed expert banks or gains")
    if isinstance(routing, torch.Tensor) and gains.shape != (1, 4):
        raise ValueError("Compact routing needs one token with four slots")
    pairs = project(x, w13, routing, gains.shape[1], variant=variant)
    act = prepare_down(pairs, w2) if fuse else prepare(ml4.activate(pairs), w2)
    down = project(act, w2, routing, gains=gains.flatten(), variant=variant, prepared=True)
    return down.view(len(x), gains.shape[1], -1).sum(1, dtype=torch.float32).bfloat16()
