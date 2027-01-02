"""CPU capture for the measured Flash reference order on hosts with different BLAS dispatch."""

import numpy as np
import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5 import mistral5_fast as fast
from vllm_cdna2.models.mistral5_flash import MAX_ALIGNED_POSITIONS


def panel_dot(row, matrix):
    """Odd column first within each pair, restarting each FP32 sum at 1,024 columns."""
    if (
        row.ndim != 1
        or matrix.ndim != 2
        or matrix.shape[1] != len(row)
        or not len(row)
        or len(row) % 2
        or row.dtype != cpu.BF
        or matrix.dtype != cpu.BF
        or row.is_cuda
        or matrix.is_cuda
    ):
        raise ValueError("Expected paired CPU BF16 expert operands")
    products = (matrix.float() * row.float()).view(len(matrix), -1, 2).flip(-1).flatten(1).numpy()
    result = np.zeros(len(matrix), dtype=np.float32)
    for start in range(0, len(row), 1024):
        chunk = products[:, start : start + 1024]
        # NumPy cumsum with an explicit dtype rounds after every FP32 addition.
        np.cumsum(chunk, axis=1, out=chunk, dtype=np.float32)
        result += chunk[:, -1]
    return torch.from_numpy(result).bfloat16()


def _project(x, pair):
    outputs = []
    for row, w, s in zip(x, *pair, strict=True):
        chunks = zip(w.split(256), s.split(256), strict=True)
        outputs.append(torch.cat([panel_dot(row, fast._decode_pairs(a, b)) for a, b in chunks]))
    return torch.stack(outputs)


class Arithmetic:
    wide_read = staticmethod(cpu.wide_read)
    wide_write = staticmethod(cpu.wide_write)
    rms = staticmethod(cpu.rms)
    gdp = staticmethod(cpu.gdp)
    activate = staticmethod(cpu.activate)

    @staticmethod
    def mix(slots, gains):
        return (slots.float() * gains[..., None]).sum(1).bfloat16()

    @staticmethod
    def attention(q, k, v):
        if (
            q.shape != (32, 256)
            or not 1 <= len(k) <= MAX_ALIGNED_POSITIONS
            or k.shape != (len(k), 256)
            or k.shape != v.shape
        ):
            raise ValueError("Expected short Flash attention")
        # Match the reference host's 16 independent accumulators. Keep the CPU
        # softmax and value product independent of the aligned device kernels.
        products = (q.float()[:, None, :] * k.float()[None, :, :]).reshape(32, len(k), 16, 16)
        lanes = products[:, :, 0].clone()
        for i in range(1, 16):
            lanes.add_(products[:, :, i])
        for width in (8, 4, 2, 1):
            lanes = lanes.reshape(32, len(k), width, 2).sum(-1)
        return ((lanes.squeeze(-1) / 16).softmax(-1) @ v.float()).bfloat16()


class PinnedCPU:
    arithmetic = Arithmetic
    linear = staticmethod(cpu.linear)

    @staticmethod
    def gate(x, t, moe):
        return cpu.route(x.float() @ t["gate.weight"].float().T, t["router_biases"], moe)

    @staticmethod
    def expert_slots(x, ids, experts, up, down, limit):
        if ids.tolist() != [experts] or len(experts) != 10 or len(set(experts)) != 10 or min(experts) < 0:
            raise ValueError("Expected ten ordered Flash experts")
        first = _project(cpu.mx_input(x).expand(10, -1), up)
        return _project(cpu.mx_input(cpu.activate(first, limit, routed=True)), down)[None]
