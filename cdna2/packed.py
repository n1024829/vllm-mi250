"""Opt-in grouped expert projections for CDNA2. No vLLM registration.

The caller owns routing, nonlinearities, gain placement and collectives. Each
projection consumes local [expert, output, input] weights and returns BF16 in
original route-slot order. CPU tensors explicitly exercise the reference path.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Projection:
    fmt: str
    experts: int
    n: int
    k: int
    repeat: int

    def __post_init__(self):
        if self.fmt not in ("nvfp4", "modelopt_nvfp4", "mxfp8", "mxfp4", "quark_mxfp4"):
            raise ValueError("Unsupported packed weight format")
        if any(type(i) is not int or not 0 < i < 2**31 for i in (self.experts, self.n, self.k, self.repeat)):
            raise ValueError("Expected positive integer projection dimensions")
        if self.k % self.group or self.experts * self.n * (self.k // self.pack) >= 2**63:
            raise ValueError("Incomplete scale group or overflowing packed bank")

    @property
    def group(self):
        return 16 if self.fmt in ("nvfp4", "modelopt_nvfp4") else 32

    @property
    def pack(self):
        return 1 if self.fmt == "mxfp8" else 2

    @property
    def weight_shape(self):
        return self.experts, self.n, self.k // self.pack

    @property
    def scale_shape(self):
        return self.experts, self.n, self.k // self.group

    def schedule(self, variant="lookup", *, aligned=True):
        """Use direct arithmetic for incomplete tiles and unaligned data.

        Packed FP16 rebias is a separate NVFP4 experiment. It requires
        preserved FP16 subnormals and must be requested explicitly.
        """
        if variant not in ("direct", "lookup", "packed") or type(aligned) is not bool:
            raise ValueError("Unknown packed projection schedule")
        if variant == "packed" and self.group != 16:
            raise ValueError("Packed FP16 rebias only applies to NVFP4")
        bk = 128 if self.group == 16 and variant != "direct" else 64
        if self.k % bk or self.n % 32 or not aligned:
            # Avoid scalar register spills in the generic MXFP8 specialization.
            variant, bk = "direct", 32 if self.fmt == "mxfp8" and not aligned else 64
        return dict(FMT=self.fmt, E=self.experts, K=self.k, N=self.n, REPEAT=self.repeat,
                    BM=16, BN=32, BK=bk, VARIANT=variant)


def align(ids, first, experts):
    """CPU fixture layout matching a compact, local 16-row MoE aligner.

    ids is a sequence of global expert numbers flattened in slot order.
    Non-local experts and -1 (padding) leave zero slots on this rank.
    """
    if type(first) is not int or first < 0 or type(experts) is not int or experts <= 0:
        raise ValueError("Invalid expert shard")
    groups = {}
    for slot, expert in enumerate(ids):
        if type(expert) is not int or expert < -1:
            raise ValueError("Expected integer expert IDs or -1")
        if first <= expert < first + experts:
            groups.setdefault(expert - first, []).append(slot)
    slots, owners = [], []
    for expert, rows in sorted(groups.items()):
        rows.extend([len(ids)] * (-len(rows) % 16))
        slots.extend(rows)
        owners.extend([expert] * (len(rows) // 16))
    return slots, owners, [len(slots)]


def _check_input(x, weight):
    import torch

    if (not isinstance(x, torch.Tensor) or x.ndim != 2 or not isinstance(weight, torch.Tensor)
            or weight.ndim != 3):
        raise ValueError("Expected a matrix and a rank-three weight bank")
    if x.device.type != "cpu" and (
        not x.is_cuda or not torch.version.hip
        or torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0] != "gfx90a"
    ):
        raise ValueError("Expected CPU or ROCm gfx90a tensors")


def _validate(p, x, weight, scales, routing, row_max, weight_max, denominator, *, quantize=False):
    import torch

    def check(t, shape, dtypes):
        if not isinstance(dtypes, tuple):
            dtypes = (dtypes,)
        if (not isinstance(t, torch.Tensor) or t.device != x.device or t.dtype not in dtypes
                or t.shape != shape or not t.is_contiguous()):
            raise ValueError(f"Expected contiguous {shape} on {x.device} with dtype in {dtypes}")

    nv = p.fmt == "nvfp4"
    if not 0 < x.shape[0] * p.repeat < 2**31:
        raise ValueError("Expected a nonempty matrix with int32 route slots")
    check(x, (len(x), p.k), torch.float16 if nv and not quantize else torch.bfloat16)
    byte, fp8 = torch.uint8, torch.float8_e4m3fn
    check(weight, p.weight_shape, (byte, fp8) if p.fmt == "mxfp8" else byte)
    check(scales, p.scale_shape, (byte, fp8) if p.group == 16 else byte)
    if p.fmt in ("modelopt_nvfp4", "quark_mxfp4"):
        # Both Mistral paths use FP32 slot gains. Only ModelOpt has globals.
        if quantize or denominator is not None or (row_max is not None and p.repeat != 1):
            raise ValueError("Expected prepared inputs and gains only on W2")
        if row_max is not None:
            check(row_max, (len(x),), torch.float32)
        if p.fmt == "modelopt_nvfp4":
            check(weight_max, (p.experts,), torch.float32)
        elif weight_max is not None:
            raise ValueError("Quark MXFP4 has no global scale")
    elif nv:
        if not quantize:
            check(row_max, (len(x),), torch.float32)
        check(weight_max, (p.experts,), torch.float32)
        check(denominator, (1,), torch.float32)
    elif any(t is not None for t in (row_max, weight_max, denominator)):
        raise ValueError("MX projections have no outer factors")
    if not isinstance(routing, (tuple, list)) or len(routing) != 3 or not isinstance(routing[1], torch.Tensor):
        raise ValueError("Expected sorted slots, expert indices and padded count")
    slots, owners, padded = routing
    check(owners, (owners.numel(),), torch.int32)
    check(slots, (16 * owners.numel(),), torch.int32)
    check(padded, (1,), torch.int32)
    if slots.numel() >= 2**31:
        raise ValueError("Routing exceeds int32 storage")


def project(p, x, weight, scales, routing, *, row_max=None, weight_max=None, denominator=None,
            variant="lookup"):
    """Run a prepared projection. Routing must come from a trusted 16-row aligner.

    Each live slot occurs once. Trailing allocation after padded[0] is unused.
    NVFP4 uses FP16 operands with the Inkling outer epilogue. MX uses BF16.
    No tensor values are read on the host during device dispatch.
    """
    if not isinstance(p, Projection):
        raise ValueError("Expected a Projection")
    if p.fmt == "modelopt_nvfp4":
        raise ValueError("Use cdna2.modelopt for calibrated ModelOpt projections")
    if p.fmt == "quark_mxfp4":
        raise ValueError("Use cdna2.quark for dynamic MXFP4 projections")
    _check_input(x, weight)
    _validate(p, x, weight, scales, routing, row_max, weight_max, denominator)
    return _apply(p, x, weight, scales, routing, row_max, weight_max, denominator, variant)


def _apply(p, x, weight, scales, routing, row_max, weight_max, denominator, variant):
    import torch

    slots, owners, padded = routing
    rows = len(x) * p.repeat
    buffers = (x, weight, scales, row_max, weight_max, denominator, slots, owners, padded)
    params = p.schedule(variant, aligned=all(t is None or t.data_ptr() % 16 == 0 for t in buffers))
    w, s = weight.view(torch.uint8), scales.view(torch.uint8)
    if x.device.type == "cpu":
        from .packed_cpu import reference
        return reference(p, x, w, s, routing, row_max, weight_max, denominator)
    with torch.cuda.device(x.device):
        from .packed_ops import grouped_mm
        out = x.new_zeros((rows, p.n), dtype=torch.bfloat16)
        if owners.numel():
            grouped_mm[(owners.numel(), (p.n + 31) // 32)](
                x, w, s, row_max, weight_max, denominator, slots, owners, padded, out, rows,
                **params, num_warps=2, num_stages=1, enable_fp_fusion=False)
        return out


def inkling_project(x, weight, scales, amax, denominator, routing, rows, repeat, *,
                    prepared=None, variant="lookup"):
    """Inkling W13/W2 adapter, also accepting already prepared Fusion A inputs."""
    import torch

    _check_input(x, weight)
    nv = amax is not None
    p = Projection("nvfp4" if nv else "mxfp8", weight.shape[0], weight.shape[1], x.shape[1], repeat)
    if type(rows) is not int or rows != len(x) * repeat:
        raise ValueError("Invalid Inkling slot count")
    p.schedule(variant)
    _validate(p, x, weight, scales, routing, prepared if nv else None, amax, denominator,
              quantize=prepared is None)
    if prepared is not None:
        if (repeat != 1 or not isinstance(prepared, torch.Tensor)
                or prepared.dtype != torch.float32 or prepared.shape != (rows,)
                or not prepared.is_contiguous() or prepared.device != x.device):
            raise ValueError("Expected W2 preparation with matching row maxima")
        act, maxima = x, prepared
    elif x.device.type == "cpu":
        from .hf_reference import round_inputs
        act, maxima = round_inputs(torch, x, nv)
        if nv:
            maxima = maxima.flatten()
    else:
        # Reuse the plugin's exact four-over-six MAE / MX rounding rules.
        from cdna2_inkling.ops.cdna2 import _quantize_rows
        act = torch.empty_like(x, dtype=torch.float16 if nv else torch.bfloat16)
        maxima = x.new_empty(len(x), dtype=torch.float32)
        with torch.cuda.device(x.device):
            _quantize_rows[(len(x),)](x, act, maxima, p.k, 1 << (p.k - 1).bit_length(),
                                      nv, enable_fp_fusion=False)
    return _apply(p, act, weight, scales, routing, maxima if nv else None, amax, denominator, variant)


def ergo_project(x, weight, scales, routing, repeat, *, variant="lookup"):
    """Native MXFP4 routed branch only. Ergo owns squared ReLU and its RMS merge."""
    _check_input(x, weight)
    p = Projection("mxfp4", weight.shape[0], weight.shape[1], x.shape[1], repeat)
    _validate(p, x, weight, scales, routing, None, None, None)
    return _apply(p, x, weight, scales, routing, None, None, None, variant)
