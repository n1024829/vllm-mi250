"""Opt-in CPU execution of Mistral 5 projections, experts and verification windows."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from vllm_cdna2.kernels.common.reference.reference import e2m1
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu

# Mini trunc_signed. Sign extend before shifting, then clear the spurious
# exponent bit. The table stores E4M3 / 256, including both signed zeros.
_codes = np.arange(256, dtype=np.uint8)
_HALF = (
    ((_codes.view(np.int8).astype(np.int16) << 7).view(np.uint16) & 0xBFFF)
    .view(np.float16)
    .astype(np.float32)
)
TILE = 256
WIDTHS = (1, 2, 4)


def _pair_table():
    """One 32-bit load yields two BF16 words in low-nibble-first order.

    E2M1 times an E8M0 power is exact in BF16, including scale code zero.
    Overflow produces infinity. Callers reject the reserved code 255.
    """
    pairs = np.array([(e2m1(i & 15), e2m1(i >> 4)) for i in range(256)], np.float32)
    scales = np.arange(255, dtype=np.uint32) << 23
    scales[0] = 0x400000
    with np.errstate(over="ignore"):
        values = pairs[None] * scales.view(np.float32)[:, None, None]
    return (values.view(np.uint32) >> 16).astype(np.uint16).view(np.uint32).ravel()


_PAIR = _pair_table()


def activation_table(*, routed, device="cpu"):
    """One 128 KiB BF16 table per clamp convention, built before replay."""
    x = torch.arange(65536, dtype=torch.int32, device=device).short().view(cpu.BF)
    return cpu.activate(x, 16.0, routed=routed)


@dataclass(frozen=True)
class BFLinear:
    """Keep the checkpoint mapped and widen at most TILE rows at a time."""

    weight: torch.Tensor

    def __call__(self, x):
        a = x.float()
        out = x.new_empty((len(a), len(self.weight)), dtype=cpu.BF)
        for i in range(0, len(self.weight), TILE):
            matrix = self.weight[i : i + TILE].float()
            for j, token in enumerate(a):
                out[j, i : i + TILE] = matrix @ token
        return out


@dataclass(frozen=True)
class MXLinear:
    """Owned byte storage. Eligibility is determined once, before reuse."""

    raw: torch.Tensor
    codes: torch.Tensor
    variant: str

    @classmethod
    def pack(cls, weight, scale):
        if (
            weight.ndim != 2
            or weight.dtype != cpu.BF
            or not weight.numel()
            or weight.device.type != "cpu"
            or scale.device.type != "cpu"
            or scale.shape != (len(weight), weight.shape[1] // 32)
        ):
            raise ValueError("Expected a CPU BF16 matrix with complete MX groups")
        raw = torch.empty_like(weight, dtype=torch.uint8, memory_format=torch.contiguous_format)
        codes = torch.empty(scale.shape, dtype=torch.uint8)
        for w, s, data, exps in zip(*(t.split(TILE) for t in (weight, scale, raw, codes)), strict=True):
            if not torch.isfinite(w).all():
                raise ValueError("Non-finite MXFP8 weight")
            q, e = cpu.mx_weight(w, s.contiguous())
            data.copy_(q.view(torch.uint8))
            exps.copy_(e)
        # mx_weight clamps finite inputs to [-448,448], excluding both NaN codes.
        lo, hi = torch.aminmax(codes)
        return cls(raw, codes, "trunc_signed" if lo >= 10 and hi <= 246 else "lookup")

    def tiles(self):
        for raw, codes in zip(self.raw.split(TILE), self.codes.split(TILE), strict=True):
            if self.variant == "trunc_signed":
                scale = ((codes.numpy().astype(np.uint32) + 8) << 23).view(np.float32)
                values = _HALF[raw.numpy()].reshape(*scale.shape, 32)
                values *= scale[..., None]
                yield torch.from_numpy(values.reshape(raw.shape))
            else:
                scale = (codes.int() << 23).view(torch.float32)
                yield (raw.view(cpu.FP8).float().view(*codes.shape, 32) * scale[..., None]).reshape_as(raw)

    def __call__(self, x):
        a = cpu.mx_input(x).float()
        return torch.cat([F.linear(a, w).to(cpu.BF) for w in self.tiles()], dim=-1)


def prepare(tensors):
    """Replace scaled weights and remove FP32 sidecars. No dense weight cache."""
    result = dict(tensors)
    for key, scale in tensors.items():
        if key.endswith(".qscale_weight"):
            name = key.removesuffix(".qscale_weight") + ".weight"
            result[name] = MXLinear.pack(result[name], scale)
            del result[key]
    # Only linear() consumers. Embeddings, router and vocab are also 2-D
    # tensors, but their callers access individual rows or use FP32 logits.
    for key, w in result.items():
        if (
            isinstance(w, torch.Tensor)
            and w.ndim == 2
            and w.dtype == cpu.BF
            and w.size(1) >= 32
            and key.endswith(".weight")
            and key not in ("output.weight", "tok_embeddings.weight")
            and key != "gate.weight"
            and not key.endswith(".gate.weight")
            and len(w) > TILE
        ):
            result[key] = BFLinear(w)
    return result


def _decode_pairs(raw, scale):
    high = scale.numpy().astype(np.uint16) << 8
    index = high[:, :, None] | raw.numpy().reshape(*high.shape, 16)
    words = _PAIR[index].view(np.uint16)
    return torch.from_numpy(words).view(cpu.BF).reshape(len(raw), -1)


def _expert_dot(a, raw, scale):
    if (
        raw.ndim != 2
        or raw.dtype != torch.uint8
        or scale.dtype != torch.uint8
        or raw.shape[1] * 2 != a.shape[1]
        or a.shape[1] % 32
        or scale.shape != (len(raw), a.shape[1] // 32)
        or (scale == 255).any()
    ):
        raise ValueError("Invalid MXFP4 expert")
    out = torch.empty(len(a), len(raw), dtype=cpu.BF)
    for i in range(0, len(raw), TILE):
        rows = slice(i, i + TILE)
        matrix = _decode_pairs(raw[rows], scale[rows])
        out[:, rows] = torch.bmm(matrix.expand(len(a), -1, -1), a[:, :, None]).squeeze(-1)
    return out


def routed_slots(x, ids, tensors, limit):
    """Read selected mapped expert slices directly, sharing decode across repeated IDs."""
    if (
        ids.ndim != 2
        or ids.shape[0] != len(x)
        or ids.dtype not in (torch.int32, torch.int64)
        or (ids < -1).any()
    ):
        raise ValueError("Invalid expert slots")
    a = cpu.mx_input(x)
    out = x.new_zeros(ids.numel(), x.shape[-1])
    active = {}
    for slot, e in enumerate(ids.flatten().tolist()):
        if e != -1:
            active.setdefault(e, []).append(slot)
    for e, slots in active.items():
        prefix = f"experts.{e}."
        if prefix + "w1.weight" not in tensors:
            raise ValueError(f"Missing routed expert {e}")
        rows = a if len(x) == len(slots) == 1 else a[torch.tensor(slots) // ids.shape[1]]
        for p in (1, 2):
            name = prefix + f"w{p}."
            rows = _expert_dot(rows, tensors[name + "weight"], tensors[name + "weight_scale"])
            if p == 1:
                rows = cpu.mx_input(cpu.activate(rows, limit, routed=True))
        out[slots] = rows
    return out.view(*ids.shape, -1)


@torch.inference_mode()
def routed(shortcut, gains, ids, t, cfg):
    latent = cpu.linear(shortcut, t, "routed_expert_down_proj")
    slots = routed_slots(latent, ids, t, cfg["squared_relu_tanh_clamp_scale"])
    mixed = (slots.float() * gains[..., None]).sum(1).to(cpu.BF)
    normed = cpu.rms(mixed, t["routed_expert_norm.weight"], cfg["norm_eps"])
    return cpu.linear(normed, t, "routed_expert_up_proj"), slots


def branches(shortcut, gains, ids, t, cfg, attention_and_shared):
    """Join only at the residual. The worker reads the pre-attention snapshot."""
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="m5-experts") as pool:
        worker = pool.submit(routed, shortcut, gains, ids, t, cfg)
        shared = attention_and_shared()
        return shared, worker.result()


def sparse_indices(query, weights, index_rows, topk, end, *, tile=2048):
    """Keep only the running top-k and a bounded tile of FP8 index keys.

    Previously selected positions precede every new row. Stable sorting
    therefore always resolves score ties to the earliest causal position.
    """
    if (
        not 0 < end <= len(index_rows)
        or topk <= 0
        or tile <= 0
        or index_rows.ndim != 2
        or index_rows.shape[1] != 132
    ):
        raise ValueError("Invalid sparse index geometry")
    q, scale = cpu.fp8_groups(query, 128, 1e-10)
    q, factors = q.float(), weights.float() * scale.flatten()
    keep = torch.empty(0)
    positions = torch.empty(0, dtype=torch.long)
    for start in range(0, end, tile):
        stop = min(start + tile, end)
        keys = cpu.unpack_rows(index_rows[start:stop])
        scores = factors @ (q @ keys.T).relu() / query.numel() ** 0.5
        merged = torch.cat((keep, scores))
        best = merged.argsort(descending=True, stable=True)[:topk]
        keep = merged[best]
        positions = torch.cat((positions, torch.arange(start, stop)))[best]
    return F.pad(positions, (0, topk - len(positions)), value=-1)


class Verifier:
    """Bounded GDP workspace. One history, four prefix states and no suffix replays."""

    def __init__(self, cfg):
        g = cfg["gdp"]
        h, d, v, r = (g[k] for k in ("n_v_heads", "qk_head_dim", "v_head_dim", "num_householder"))
        if r != 3 or g["conv_kernel_size"] != 4 or h != g["n_qk_heads"]:
            raise ValueError("Expected Mistral 5 GDP layout")
        self.cfg = cfg
        self.dims = h * d, h * r * d, h * r * v
        self.history = torch.zeros(3 + max(WIDTHS), sum(self.dims), dtype=cpu.BF)
        self.memory = torch.empty(max(WIDTHS), h, v, d)
        self.output = torch.empty(max(WIDTHS), h * v, dtype=cpu.BF)
        self.live = 0

    def verify(self, x, t, initial=None):
        self.live = 0
        if x.ndim != 2 or len(x) not in WIDTHS:
            raise ValueError("Expected verifier width 1, 2 or 4")
        h, v, d = self.memory.shape[1:]
        g = self.cfg["gdp"]
        if initial is None:
            self.history[:3].zero_()
            state = torch.zeros_like(self.memory[0])
        else:
            if (
                initial.conv.shape != self.history[:3].shape
                or initial.memory.shape != self.memory[0].shape
                or initial.conv.dtype != cpu.BF
                or initial.memory.dtype != torch.float32
            ):
                raise ValueError("Invalid initial GDP state")
            self.history[:3].copy_(initial.conv)
            state = initial.memory
        for part, dest in zip("qkv", self.history[3 : 3 + len(x)].split(self.dims, -1), strict=True):
            dest.copy_(cpu.linear(x, t, "w" + part))
        weights = torch.cat([t[p + "_conv1d.weight"] for p in "qkv"]).float()
        gate = cpu.linear(x, t, "wo_gate").float().view(-1, h, v)
        beta = cpu.linear(x, t, "w_beta").float().view(-1, h, 3)
        decay = cpu.linear(x, t, "w_decay")
        for i in range(len(x)):
            window = self.history[i : i + 4]
            q, k, val = F.silu((window.T.float() * weights).sum(-1)).to(cpu.BF).split(self.dims)
            log = cpu.decay_logits(t["decay.A_log"], decay[i], t["decay.dt_bias"], g["decay"]["lower_bound"])
            y, state = cpu.gdp_step(
                state, q.view(h, d), k.view(h, 3, d), val.view(h, 3, v), beta[i].sigmoid(), log
            )
            self.memory[i].copy_(state)
            self.output[i].copy_(
                cpu.rms(
                    y.float() * F.silu(gate[i]), t["o_norm.weight"].view(h, v), self.cfg["norm_eps"]
                ).flatten()
            )
        result = cpu.linear(self.output[: len(x)], t, "wo")
        self.live = len(x)
        return result

    def accept(self, drafts):
        # Token zero is the mandatory target token. Copy only the accepted
        # prefix so the next capture can overwrite every scratch address.
        if type(drafts) is not int or not 0 <= drafts < self.live:
            raise ValueError("No live verifier prefix for this acceptance length")
        return cpu.GDPState(self.history[1 + drafts : 4 + drafts].clone(), self.memory[drafts].clone())
