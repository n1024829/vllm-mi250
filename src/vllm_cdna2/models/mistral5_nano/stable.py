"""Diagnostic TP1 arithmetic. Preserve storage boundaries, widen reductions.

All paths are opt-in. These routines are intentionally unsuitable for timing.
"""

import torch
import torch.nn.functional as F

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_fast as fast


def rms(x, weight, eps=1e-5):
    x = x.double()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + eps) * weight.double()).float().to(cpu.BF)


def wide_read(streams, logits, weight, eps):
    gains = logits.double().sigmoid().float().to(cpu.BF)
    mixed = (streams.double() * gains.double()[:, None]).sum(-2).float().to(cpu.BF)
    return rms(mixed, weight, eps)


def wide_write(streams, update, tensors, key, max_forget):
    write = 2 * tensors[key + ".writer.write_logit"].double().sigmoid().float()
    retain = 1 - max_forget * (-tensors[key + ".writer.discount.retention_logit"].double()).sigmoid().float()
    return (streams.float() * retain[:, None] + update.float().unsqueeze(-2) * write[:, None]).to(cpu.BF)


def activate(x, routed):
    y = (16 * (x.double() / 16).tanh()).float()
    return (y.to(cpu.BF) if routed else y).relu().square().to(cpu.BF)


def recurrent(state, q, k, v, beta, decay, a_log, bias):
    """Round the memory back to FP32 after decay and each ordered update."""
    q = F.normalize(q.double(), dim=-1).float()
    k = F.normalize(k.double(), dim=-1).float()
    beta = beta.double().sigmoid().float()
    factor = (-a_log.double().exp() * F.softplus(decay.double() + bias.double())).exp().float()
    state = state * factor[:, None, None]

    def project(key):
        return torch.bmm(state.double(), key.double().unsqueeze(-1)).squeeze(-1).float()

    for j in range(k.shape[1]):
        key = k[:, j]
        error = v[:, j].float() - project(key)
        state = state + (beta[:, j, None] * error).unsqueeze(-1) * key[:, None, :]
    return (project(q) / q.shape[-1] ** 0.5).to(cpu.BF), state


def route(x, weight, bias):
    logits = F.linear(x.double(), weight.double()).float()
    score = logits.double().sigmoid().float()
    ids = (score + bias.float()).argsort(dim=-1, descending=True, stable=True)[:, :10].contiguous()
    gains = score.gather(-1, ids).double()
    return (gains / gains.sum(-1, keepdim=True) * 3.16).float(), ids.int()


def mx_linear(x, packed):
    vector = cpu.mx_input(x)[0].double()
    if not isinstance(packed, fast.MXLinear):
        raise ValueError("Stable MX replay needs the prepared CPU bank")
    return torch.cat([tile.double() @ vector for tile in packed.tiles()]).float().to(cpu.BF)[None]


def expert_dot(x, raw, scale):
    if (
        raw.ndim != 2
        or raw.shape[1] * 2 != x.numel()
        or scale.shape != (len(raw), x.numel() // 32)
        or raw.dtype != torch.uint8
        or scale.dtype != torch.uint8
        or (scale == 255).any()
    ):
        raise ValueError("Invalid packed expert")
    vector = x.double().flatten()
    # Widen after decoding exact E2M1 x E8M0 weights. The cast between
    # projections is part of the checkpoint contract.
    return (
        torch.cat(
            [
                fast._decode_pairs(w, s).double() @ vector
                for w, s in zip(raw.split(512), scale.split(512), strict=True)
            ]
        )
        .float()
        .to(cpu.BF)[None]
    )


def experts(x, ids, gains, up, down):
    if x.is_cuda or len(x) != 1:
        raise ValueError("Stable expert audit requires one CPU row")
    a = cpu.mx_input(x)
    slots = []
    for e in ids[0].tolist():
        h = expert_dot(a, up[0][e], up[1][e])
        b = cpu.mx_input(activate(h, True))
        slots.append(expert_dot(b, down[0][e], down[1][e]))
    return (torch.stack(slots, 1).double() * gains.double()[..., None]).sum(1).float()


def logits(hidden, weight):
    return torch.cat(
        [F.linear(hidden.double(), tile.double()).float() for tile in weight.split(4096)], dim=-1
    )
