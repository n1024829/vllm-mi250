"""Scalar reference for the Nano activation cast. No device cast or FP8 library."""

import math
from bisect import bisect_left

import torch

# Positive E4M3FN codes 0..126. The last code (127) denotes NaN.
LEVELS = tuple(
    m * 2.0**-9 if e == 0 else (8 + m) * 2.0 ** (e - 10) for code in range(127) for e, m in [divmod(code, 8)]
)


def rounded(x):
    magnitude = min(abs(x), LEVELS[-1])
    hi = bisect_left(LEVELS, magnitude)
    if hi:
        lower = magnitude - LEVELS[hi - 1]
        upper = LEVELS[hi] - magnitude
        if lower < upper or (lower == upper and hi % 2):
            hi -= 1
    return math.copysign(LEVELS[hi], x)


def group(values):
    assert len(values) == 32 and all(math.isfinite(x) for x in values)
    peak = max(map(abs, values))
    if peak == 0:
        return values
    # Smallest normal power of two covering the group. No FP32 division
    # by 448 or reinterpretation of float exponent fields.
    scale = 2.0 ** max(-126, math.frexp(peak)[1] - 10)
    while peak > 448 * scale:
        scale *= 2
    return [rounded(x / scale) * scale for x in values]


def oracle(x):
    assert x.dtype == torch.bfloat16 and x.device.type == "cpu" and x.shape[-1] % 32 == 0
    values = [group(block) for block in x.reshape(-1, 32).tolist()]
    y = torch.tensor(values, dtype=torch.float64).to(torch.bfloat16).reshape_as(x)
    assert torch.isfinite(y).all()
    return y


def inputs(rows, width):
    # Anchor every adjacent midpoint at unit scale, including the first
    # subnormal and the transition to the maximum finite significand.
    groups = [[0.0, -0.0] * 16]
    for e in (-134, -126, -8, 0, 7, 119):
        for peak in (446, 448, 450):
            groups.append([v * 2.0**e for v in (peak, -peak, 1, -1, 0.0, -0.0, 3, -3)] * 4)
    ties = [(a + b) / 2 for a, b in zip(LEVELS, LEVELS[1:])]
    for i in range(0, len(ties), 14):
        part = ties[i : i + 14]
        groups.append([448, -448, 0.0, -0.0, *part, *(-v for v in part)])
    values = torch.tensor(groups, dtype=torch.float64).to(torch.bfloat16)
    n = rows * width // 32
    return values.repeat((math.ceil(n / len(groups)), 1))[:n].reshape(rows, width)


def prepared(x, mode):
    from vllm_cdna2.models.mistral5 import mistral5_fast as fast

    if mode == "direct":
        return x, torch.empty(0, dtype=x.dtype)
    assert mode in ("dense", "routed")
    table = fast.activation_table(routed=mode == "routed")
    return table[x.view(torch.int16).long() & 65535], table
