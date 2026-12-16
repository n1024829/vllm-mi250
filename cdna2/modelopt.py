"""Calibrated ModelOpt NVFP4 routed experts for the shared CDNA2 projection.

Only the W4A4, contiguous, unswizzled ModelOpt layout is accepted. Construct
banks once, before graph capture. Alignment and remote ownership are supplied
by the caller. No vLLM model or quantisation registration happens here.
"""
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from . import packed

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True, eq=False)
class Bank:
    """One local bank, e.g. concatenated [gate; up] rows or down rows.

    The two scalar fields are *checkpoint* scales. Input calibration must
    be identical across the bank. A fused bank may supply [E, 2] globals
    only when the two halves agree. No fallback to a different calibration.
    """
    weight: "Tensor"
    weight_scale: "Tensor"
    weight_scale_2: "Tensor"
    input_scale: "Tensor"
    inverse_input: "Tensor" = field(init=False, repr=False)

    def __post_init__(self):
        import torch

        w, s = self.weight, self.weight_scale
        if not isinstance(w, torch.Tensor) or w.ndim != 3 or w.dtype != torch.uint8 or not w.is_contiguous():
            raise ValueError("Expected contiguous U8 packed weights [E,N,K/2]")
        p = self.projection(1)
        if (not isinstance(s, torch.Tensor) or s.device != w.device or not s.is_contiguous()
                or s.dtype not in (torch.uint8, torch.float8_e4m3fn) or s.shape != p.scale_shape):
            raise ValueError("Expected one contiguous E4M3 scale per 16 weights")
        if s.view(torch.uint8).max().item() > 126:
            raise ValueError("Expected finite nonnegative E4M3 block scales")
        for name in ("weight_scale_2", "input_scale"):
            t = getattr(self, name)
            allowed = [(p.experts,), (p.experts, 2)]
            if name == "input_scale":
                allowed.extend([(), (1,)])
            if (not isinstance(t, torch.Tensor) or t.device != w.device or t.dtype != torch.float32
                    or tuple(t.shape) not in allowed or not t.is_contiguous()
                    or not (torch.isfinite(t) & (t > 0)).all().item()):
                raise ValueError(f"Invalid ModelOpt {name}")
            if t.ndim == 2:
                if p.n % 2 or not torch.equal(t[:, 0], t[:, 1]):
                    raise ValueError(f"Gate/up {name} mismatch")
                t = t[:, 0].contiguous()
            if name == "input_scale":
                t = t.reshape(-1)
                if not torch.equal(t, t[:1].expand_as(t)):
                    raise ValueError("ModelOpt input scales differ across experts")
                t = t[:1]
                inverse = 1.0 / t
                if not torch.isfinite(inverse).all().item() or not (inverse > 0).all().item():
                    raise ValueError("Unrepresentable activation scale")
                object.__setattr__(self, "inverse_input", inverse)
            object.__setattr__(self, name, t)

    def projection(self, repeat):
        e, n, half = self.weight.shape
        return packed.Projection("modelopt_nvfp4", e, n, half * 2, repeat)

    @classmethod
    def gate_up(cls, gate, up):
        """Combine separate publisher w1 and w3 banks in vLLM row order."""
        import torch

        if (gate.weight.shape != up.weight.shape or gate.weight.device != up.weight.device
                or not torch.equal(gate.weight_scale_2, up.weight_scale_2)
                or not torch.equal(gate.input_scale, up.input_scale)):
            raise ValueError("Gate/up layout or calibration mismatch")
        return cls(torch.cat([gate.weight, up.weight], dim=1),
                   torch.cat([b.weight_scale.view(torch.uint8) for b in (gate, up)], dim=1),
                   gate.weight_scale_2, gate.input_scale)


def prepare(x, bank):
    """BF16 activation QDQ with a single calibrated multiplier per projection."""
    import torch

    packed._check_input(x, bank.weight)
    if (x.dtype != torch.bfloat16 or x.device != bank.weight.device or not x.is_contiguous()
            or x.shape[1] != bank.weight.shape[2] * 2 or not 0 < x.numel() < 2**31):
        raise ValueError("Invalid ModelOpt activation matrix")
    g = bank.inverse_input
    if x.is_cuda:
        # Same kernel as the pinned ModelOpt emulation control, including
        # E4M3 saturation, zero blocks and the order of both divisions.
        from vllm.model_executor.layers.quantization.utils.nvfp4_emulation_utils import ref_nvfp4_quant_dequant
        with torch.cuda.device(x.device):
            return ref_nvfp4_quant_dequant(x, g, 16)
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite activation")
    a = x.float().view(len(x), -1, 16)
    scale = g * (a.abs().amax(-1, keepdim=True) * (1.0 / 6.0))
    scale = scale.clamp_max(448.).to(torch.float8_e4m3fn).float()
    normalized = a * torch.where(scale == 0, 0., g / scale)
    v = normalized.abs()
    q = torch.zeros_like(v)
    for threshold, value, inclusive in ((.25, .5, False), (.75, 1., True), (1.25, 1.5, False),
                                         (1.75, 2., True), (2.5, 3., False), (3.5, 4., True), (5., 6., False)):
        q.masked_fill_(v >= threshold if inclusive else v > threshold, value)
    return (torch.where(normalized < 0, -q, q) * (scale / g)).reshape_as(x).bfloat16()


def project(x, bank, routing, repeat=1, *, gains=None, variant="lookup", prepared=False):
    """One projection in slot order. W2 gains multiply FP32 sums before BF16 storage.

    Pass prepared=True only when x is already the result of prepare().
    As in packed.project, the device route must come from a trusted aligner.
    """
    if not isinstance(bank, Bank) or type(prepared) is not bool:
        raise ValueError("Expected a calibrated ModelOpt bank and boolean prepared flag")
    p = bank.projection(repeat)
    p.schedule(variant)
    packed._check_input(x, bank.weight)
    packed._validate(p, x, bank.weight, bank.weight_scale, routing, gains, bank.weight_scale_2, None)
    a = x if prepared else prepare(x, bank)
    return packed._apply(p, a, bank.weight, bank.weight_scale, routing, gains, bank.weight_scale_2, None, variant)


def activate(pairs):
    """Contiguous gate then up. Keep the device control's SiLU implementation."""
    import torch

    if pairs.is_cuda:
        from vllm.model_executor.layers.fused_moe.activation import MoEActivation, apply_moe_activation
        y = pairs.new_empty((len(pairs), pairs.shape[1] // 2))
        apply_moe_activation(MoEActivation.SILU, y, pairs)
        return y
    gate, up = pairs.chunk(2, dim=-1)
    return (torch.nn.functional.silu(gate.float()) * up.float()).bfloat16()


def routed(x, w13, w2, routing, gains, *, variant="lookup"):
    """Return the summed local routed branch only. Caller owns shared experts and collectives."""
    import torch

    if (not isinstance(gains, torch.Tensor) or gains.ndim != 2 or gains.shape[0] != len(x)
            or gains.device != x.device or gains.dtype != torch.float32 or not gains.is_contiguous()
            or not 0 < gains.shape[1] or w13.weight.shape[0] != w2.weight.shape[0]
            or w13.weight.shape[1] != w2.weight.shape[2] * 4 or w2.weight.shape[1] != x.shape[1]):
        raise ValueError("Incompatible routed expert banks or gains")
    pairs = project(x, w13, routing, gains.shape[1], variant=variant)
    down = project(activate(pairs), w2, routing, gains=gains.flatten(), variant=variant)
    return down.view(len(x), gains.shape[1], -1).sum(1, dtype=torch.float32).bfloat16()
