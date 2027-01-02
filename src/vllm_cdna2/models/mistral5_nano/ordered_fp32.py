"""Experimental Nano TP1 arithmetic for the pinned AVX2 CPU reference.

These eager operations are an executable specification for offline testing.
They do not modify the plugin or assume the same reductions on another CPU.
"""

from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu


def serial_sum(x):
    terms = x.unbind(-1)
    return sum(terms[1:], terms[0])


def rms_sum(x):
    """Four parallel groups of eight lanes, with 16 iterations per partial."""
    n = x.shape[-1]
    if x.dtype != torch.float32 or n not in (64, 768, 1536, 3072, 5632):
        raise ValueError("Unsupported TP1 RMS input")
    groups = x.square().unflatten(-1, (n // 32, 4, 8))
    parts = [serial_sum(chunk.movedim(-3, -1)) for chunk in groups.split(16, -3)]
    lanes = sum(parts[1:], parts[0])
    return serial_sum(serial_sum(lanes.transpose(-2, -1)))


def rms(x, weight, eps=1.0e-5):
    x = x.float()
    mean = rms_sum(x).unsqueeze(-1) / x.size(-1)
    # Round sqrt before the reciprocal. Keep the two multiplies separate.
    return (x * (mean + eps).sqrt().reciprocal() * weight.float()).to(cpu.BF)


def normalize(x):
    x = x.float()
    if x.size(-1) != 128:
        raise ValueError("Expected 128 key coordinates")
    lanes = serial_sum(x.square().unflatten(-1, (16, 8)).transpose(-2, -1))
    return x / serial_sum(lanes).sqrt().clamp_min(1.0e-12).unsqueeze(-1)


def dot(state, key):
    """One FP32 fused multiply-add per coordinate, left to right."""
    acc = state.new_zeros(state.shape[:-1])
    for col, scale in zip(state.unbind(-1), key.unbind(-1), strict=True):
        acc.addcmul_(col, scale.unsqueeze(-1))
    return acc


def recurrent(state, q, k, v, beta, log_decay):
    if state.dtype != torch.float32 or state.shape[-2:] != (64, 128) or k.size(-2) != 3:
        raise ValueError("Expected Nano FP32 memory and three updates")
    q, k = normalize(q), normalize(k)
    state = state * log_decay.exp()[:, None, None]
    for j in range(3):
        key = k[:, j]
        error = v[:, j].float() - dot(state, key)
        step = beta[:, j, None] * error
        state = state + step.unsqueeze(-1) * key[:, None, :]
    return (dot(state, q) / 128**0.5).to(cpu.BF), state


def coefficients(write_logit, retention_logit, limit=0.1):
    """Evaluate small, fixed layer parameters once on the reference CPU."""
    if (
        write_logit.shape != (3,)
        or retention_logit.shape != (3,)
        or write_logit.device.type != "cpu"
        or retention_logit.device.type != "cpu"
    ):
        raise ValueError("Expected three CPU writer logits")
    write = 2 * write_logit.float().sigmoid()
    retain = 1 - limit * (-retention_logit.float()).sigmoid()
    return torch.stack((write, retain))


def write(streams, update, gains):
    write, retain = gains
    return (streams.float() * retain[:, None] + update.float().unsqueeze(-2) * write[:, None]).to(cpu.BF)


@contextmanager
def ordered_block(values):
    """Scope the CPU substitutions to one layer in a standalone replay process."""
    suffix = ".writer.write_logit"
    gains = {
        k.removesuffix(suffix): coefficients(
            t, values[k.removesuffix(suffix) + ".writer.discount.retention_logit"]
        )
        for k, t in values.items()
        if k.endswith(suffix)
    }

    def apply(streams, update, bank, key, limit):
        if limit != 0.1:
            raise ValueError("Unexpected residual retention")
        return write(streams, update, gains[key])

    with ExitStack() as stack:
        stack.enter_context(patch.object(cpu, "wide_write", apply))
        stack.enter_context(patch.object(cpu, "rms", rms))
        stack.enter_context(patch.object(cpu, "gdp_step", recurrent))
        yield gains
