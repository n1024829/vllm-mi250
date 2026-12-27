"""CPU building blocks for the two pinned NemoChonk previews. No vLLM imports."""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from vllm_cdna2.kernels.common.nvfp4 import packed

BF = torch.bfloat16
FP8 = torch.float8_e4m3fn


def route(logits, bias, moe, padding=None):
    """Bias ranks experts only. Normalize the original sigmoid scores over the winners."""
    space = moe["router_bias_space"]
    if (
        space not in ("score", "logit")
        or logits.ndim != 2
        or bias.shape != logits.shape[1:]
        or logits.size(1) != moe["num_experts"]
        or not torch.isfinite(logits).all()
        or not torch.isfinite(bias).all()
    ):
        raise ValueError("Invalid router input")
    scores = logits.float().sigmoid()
    keys = (scores if space == "score" else logits.float()) + bias.float()
    ids = keys.argsort(dim=-1, descending=True, stable=True)[:, : moe["num_experts_per_tok"]]
    weights = scores.gather(1, ids)
    weights = weights / weights.sum(-1, keepdim=True) * moe["routed_scale"]
    if padding is not None:
        if padding.shape != (len(logits),) or padding.dtype != torch.bool:
            raise ValueError("Expected one padding flag per token")
        ids = ids.masked_fill(padding[:, None], -1)
        weights = weights.masked_fill(padding[:, None], 0)
    if not torch.isfinite(weights).all():
        raise ValueError("Degenerate router weights")
    return weights, ids.int()


def activate(x, limit, *, routed):
    # The eager routed path rounds the clamp to BF16 before squaring. The shared
    # and dense MLP kernel squares in FP32 and then stores BF16.
    y = limit * torch.tanh(x.float() / limit)
    return (y.to(BF) if routed else y).relu().square().to(BF)


def fp8_groups(x, group=32, floor=0.0):
    if x.shape[-1] % group or not torch.isfinite(x).all():
        raise ValueError("Expected finite, complete FP8 groups")
    blocks = x.float().unflatten(-1, (-1, group))
    peak = blocks.abs().amax(-1).clamp_min(floor)
    # Round amax / 448 upward to a power of two, retaining zero for empty groups.
    bits = (peak / 448).view(torch.int32)
    scales = ((bits + 0x7FFFFF) & 0x7F800000).view(torch.float32)
    safe = torch.where(scales > 0, scales.reciprocal(), 0.0)
    q = (blocks * safe[..., None]).clamp(-448, 448).to(FP8)
    return q.flatten(-2), scales


def mx_input(x):
    q, s = fp8_groups(x)
    return (q.float() * s.repeat_interleave(32, -1)).to(BF)


def mx_weight(w, scale):
    """Nano stores these matrices as BF16 with explicit FP32 power-of-two scales."""
    n, k = w.shape
    if (
        k % 32
        or scale.shape != (n, k // 32)
        or scale.dtype != torch.float32
        or not torch.isfinite(scale).all()
        or not (scale >= torch.finfo(torch.float32).tiny).all()
        or (scale.contiguous().view(torch.int32) & 0x7FFFFF).any()
    ):
        raise ValueError("Expected positive normal E8M0 weight scales")
    q = (w.reshape(n, -1, 32).float() / scale[..., None]).clamp(-448, 448).to(FP8)
    return q.reshape_as(w), (scale.view(torch.int32) >> 23).byte()


def linear(x, tensors, key):
    w = tensors[key + ".weight"]
    if not isinstance(w, torch.Tensor):
        from vllm_cdna2.models.mistral5.mistral5_fast import BFLinear, MXLinear

        if not isinstance(w, (BFLinear, MXLinear)):
            raise TypeError("Expected a tensor or a prepared projection")
        return w(x)
    scale = tensors.get(key + ".qscale_weight")
    if scale is None:
        # Keep the same FP32 reduction order across prefill and restored suffixes.
        matrix = w.float()
        return torch.stack([matrix @ token for token in x.float()]).to(BF)
    q, _ = mx_weight(w, scale)
    y = q.float() * scale.repeat_interleave(32, -1)
    return F.linear(mx_input(x).float(), y).to(BF)


def rms(x, weight, eps=1e-5):
    x = x.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.float()).to(BF)


def wide_read(streams, logits, weight, eps):
    factors = logits.float().sigmoid().to(BF)
    return rms((streams.float() * factors.float()[:, None]).sum(-2).to(BF), weight, eps)


def wide_write(streams, update, tensors, key, max_forget):
    write = 2 * tensors[key + ".writer.write_logit"].float().sigmoid()
    retain = 1 - max_forget * (-tensors[key + ".writer.discount.retention_logit"].float()).sigmoid()
    return (streams.float() * retain[:, None] + update.float().unsqueeze(-2) * write[:, None]).to(BF)


def bank(tensors, experts, part):
    names = [f"experts.{i}.w{part}" for i in experts]
    w, s = (torch.stack([tensors[key + suffix] for key in names]) for suffix in (".weight", ".weight_scale"))
    if (
        w.dtype != torch.uint8
        or s.dtype != torch.uint8
        or s.shape != (*w.shape[:2], w.size(-1) // 16)
        or w.size(-1) % 16
        or (s == 255).any()
    ):
        raise ValueError("Invalid MXFP4 bank")
    return w, s


def expert_slots(x, ids, experts, up, down, limit):
    """Compact the staged experts without losing global router order or padding."""
    local = {e: i for i, e in enumerate(experts)}
    if len(local) != len(experts) or -1 in local:
        raise ValueError("Invalid local expert mapping")
    try:
        slots = [-1 if i == -1 else local[i] for i in ids.flatten().tolist()]
    except KeyError as exc:
        raise ValueError(f"Missing routed expert {exc}") from exc
    routing = tuple(
        torch.tensor(a, dtype=torch.int32, device=x.device) for a in packed.align(slots, 0, len(local))
    )

    def project(a, pair, repeat):
        p = packed.Projection("mxfp4", len(local), pair[0].shape[1], a.shape[1], repeat)
        return packed.project(p, mx_input(a), *pair, routing)

    hidden = project(x, up, ids.shape[1])
    out = project(activate(hidden, limit, routed=True), down, 1)
    return out.reshape(*ids.shape, x.shape[-1])


def fp8_rows(x):
    """Pack the FP8 values followed by little-endian FP32 scales, one per 128 values."""
    if x.ndim != 2 or x.shape[1] not in (128, 512):
        raise ValueError("Expected index keys or concatenated K/V")
    q, scale = fp8_groups(x, 128, 1e-10 if x.size(1) == 128 else 0.0)
    return torch.cat((q.view(torch.uint8), scale.contiguous().view(torch.uint8)), dim=1)


def unpack_rows(rows):
    if rows.ndim != 2 or rows.dtype != torch.uint8 or rows.shape[1] not in (132, 528):
        raise ValueError("Invalid FP8 cache rows")
    n = rows.shape[1] // 132 * 128
    q = rows[:, :n].view(FP8).float()
    scale = rows[:, n:].contiguous().view(torch.float32)
    return q * scale.repeat_interleave(128, -1)


def sparse_indices(query, weights, index_rows, topk, end):
    """Single causal query. Only use the request prefix ending at exclusive position end."""
    if not 0 < end <= len(index_rows) or topk <= 0:
        raise ValueError("Invalid attention prefix")
    q, scale = fp8_groups(query, 128, 1e-10)
    logits = (q.float() @ unpack_rows(index_rows[:end]).T).relu()
    scores = (weights.float() * scale.flatten()) @ logits / query.numel() ** 0.5
    ids = scores.argsort(descending=True, stable=True)[:topk]
    return F.pad(ids, (0, topk - len(ids)), value=-1)


def sparse_mqa(query, cache, ids, end):
    if (
        not 0 < end <= len(cache)
        or ids.ndim != 1
        or ids.dtype not in (torch.int32, torch.int64)
        or (ids < -1).any()
        or (ids >= end).any()
    ):
        raise ValueError("Invalid or non-causal sparse position")
    live = ids[ids >= 0]
    if not len(live) or live.unique().numel() != len(live):
        raise ValueError("Expected unique live positions")
    k, v = unpack_rows(cache[live]).chunk(2, dim=-1)
    score = query.float() @ k.T / query.shape[-1] ** 0.5
    return (score.softmax(-1) @ v).to(BF)


@dataclass(frozen=True)
class GDPState:
    conv: torch.Tensor
    memory: torch.Tensor


def gdp_step(state, q, k, v, beta, log_decay):
    """Decay once, apply the ordered delta updates and read after the last one."""
    q = F.normalize(q.float(), dim=-1)
    k = F.normalize(k.float(), dim=-1)
    state = state * log_decay.exp()[:, None, None]
    for j in range(k.shape[1]):
        key = k[:, j]
        error = v[:, j].float() - torch.bmm(state, key.unsqueeze(-1)).squeeze(-1)
        state = state + (beta[:, j, None] * error).unsqueeze(-1) * key[:, None, :]
    y = torch.bmm(state, q.unsqueeze(-1)).squeeze(-1) / q.shape[-1] ** 0.5
    return y.to(BF), state


def decay_logits(a_log, decay, dt_bias, lower_bound):
    value = -a_log.float().exp() * F.softplus(decay.float() + dt_bias.float())
    return value if lower_bound is None else value.clamp_min(lower_bound)


def gdp(x, tensors, config, initial=None, *, project=None):
    """GDP at a chunk boundary. Return a separate snapshot for each possible accepted prefix."""
    if project is None:
        project = linear
    g = config["gdp"]
    h, d, v, r = (g[key] for key in ("n_v_heads", "qk_head_dim", "v_head_dim", "num_householder"))
    width = g["conv_kernel_size"]
    if x.ndim != 2 or not len(x) or h != g["n_qk_heads"]:
        raise ValueError("Expected nonempty sequence with matching GDP head counts")
    dims = (h * d, h * r * d, h * r * v)
    if initial is None:
        initial = GDPState(
            torch.zeros(width - 1, sum(dims), dtype=BF, device=x.device),
            torch.zeros(h, v, d, device=x.device),
        )
    if initial.conv.shape != (width - 1, sum(dims)) or initial.memory.shape != (h, v, d):
        raise ValueError("Unexpected GDP state")
    conv, memory = initial.conv, initial.memory
    weights = torch.cat([tensors[p + "_conv1d.weight"] for p in "qkv"]).float()
    raw = torch.cat([project(x, tensors, "w" + p) for p in "qkv"], dim=-1)
    decay = project(x, tensors, "w_decay")
    beta = project(x, tensors, "w_beta").view(-1, h, r).float()
    gate = project(x, tensors, "wo_gate").float().view(-1, h, v)
    outputs, snapshots = [], []
    for i, token in enumerate(raw):
        window = torch.cat((conv, token[None]))
        q, k, val = F.silu((window.T.float() * weights).sum(-1)).to(BF).split(dims)
        log_decay = decay_logits(
            tensors["decay.A_log"], decay[i], tensors["decay.dt_bias"], g["decay"]["lower_bound"]
        )
        y, memory = gdp_step(
            memory, q.view(h, d), k.view(h, r, d), val.view(h, r, v), beta[i].sigmoid(), log_decay
        )
        conv = window[1:].clone()
        snapshots.append(GDPState(conv, memory))
        outputs.append(
            rms(
                y.float() * F.silu(gate[i]), tensors["o_norm.weight"].view(h, v), config["norm_eps"]
            ).flatten()
        )
    return project(torch.stack(outputs), tensors, "wo"), snapshots
