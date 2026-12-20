import torch

from tests.helpers.dspark_pair import require


def observe(stats, values, nv):
    """Classify raw words, including subnormals, without FP comparisons."""
    require(values.dtype == (torch.float16 if nv else torch.bfloat16), "Wrong matrix operand dtype")
    normal, infinity = (1024, 0x7C00) if nv else (128, 0x7F80)
    bits = values.view(torch.int16) & 0x7FFF
    require(bits.numel() and int(bits.max()) < infinity, "Invalid activation")
    smallest = int(bits.masked_fill(bits == 0, infinity).min())
    if smallest < infinity:
        stats["min_nonzero_bits"] = min(stats.get("min_nonzero_bits", infinity), smallest)
    for key, amount in (
        ("calls", 1),
        ("words", bits.numel()),
        ("zero", int((bits == 0).sum())),
        ("subnormal", int(((bits > 0) & (bits < normal)).sum())),
    ):
        stats[key] = stats.get(key, 0) + amount
