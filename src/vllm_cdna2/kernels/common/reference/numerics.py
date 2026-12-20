"""Independent, small scalar fixtures. No candidate imports or GPU dependencies."""

import math
import struct
from bisect import bisect_left

from vllm_cdna2.kernels.common.reference.reference import E2M1, e4m3fn, matmul, stable_topk

E4M3 = tuple(e4m3fn(i) for i in range(127))
FMAX = float.fromhex("0x1.fffffep127")


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def bf16(x):
    (bits,) = struct.unpack("<I", struct.pack("<f", x))
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", rounded))[0]


def nearest(x, grid):
    """Nearest finite magnitude, ties to the even encoding. Preserve negative zero."""
    if not math.isfinite(x):
        raise ValueError("Non-finite activation")
    v = abs(x)
    high = min(bisect_left(grid, v), len(grid) - 1)
    low = max(0, high - 1)
    chosen = min((low, high), key=lambda i: (abs(grid[i] - v), i % 2))
    return math.copysign(grid[chosen], x)


def _pairwise(errors):
    while len(errors) > 1:
        errors = [f32(a + b) for a, b in zip(errors[::2], errors[1::2], strict=True)]
    return errors[0]


def activation(row, fmt):
    """Inkling MFMA values and the post-dot multiplier, following the locked recipe."""
    if fmt not in ("nvfp4", "mxfp8") or not row or any(not math.isfinite(v) for v in row):
        raise ValueError("Expected finite NVFP4 or MXFP8 Inkling inputs")
    row = [bf16(x) for x in row]
    nv = fmt == "nvfp4"
    size = 16 if nv else 32
    amax = max(map(abs, row))
    outer = f32(amax * f32(1 / 1536)) if nv else 1.0
    enc = f32(min(FMAX, 1536 / amax)) if amax else FMAX
    dec = f32(1 / enc)
    out = []
    for start in range(0, len(row), size):
        block = row[start : start + size]
        block += [0.0] * (size - len(block))
        peak = max(map(abs, block))
        if nv:

            def candidate(divisor):
                scale = nearest(f32(peak * f32(enc * f32(1 / divisor))), E4M3)
                divisor_value = f32(scale * dec)
                inv = f32(min(FMAX, 1 / divisor_value)) if divisor_value else FMAX
                values = [nearest(f32(x * inv), E2M1) * scale for x in block]
                error = _pairwise([abs(f32(f32(v * outer) - x)) for v, x in zip(values, block)])
                return error, values

            # Six precedes four so exact MAE ties choose six.
            out.extend(min(map(candidate, (6, 4)), key=lambda pair: pair[0])[1])
        else:
            raw = f32(peak * f32(1 / 448))
            mantissa, exponent = math.frexp(raw)
            power = max(-127, exponent - (mantissa == 0.5)) if raw else -127
            scale = 2.0**power
            out.extend(bf16(nearest(x / scale, E4M3) * scale) for x in block)
    return out[: len(row)], outer


def visits(config):
    loop = config.get("loop_config")
    if not loop:
        return [(i, 0) for i in range(config["num_hidden_layers"])]
    start, end, count = (loop[k] for k in ("core_start", "core_end", "num_passes"))
    if not 0 < start < end <= config["num_hidden_layers"] or count < 2:
        raise ValueError("Invalid loop geometry")
    return (
        [(i, 0) for i in range(start)]
        + [(i, p) for p in range(count) for i in range(start, end)]
        + [(i, 0) for i in range(end, config["num_hidden_layers"])]
    )


def shard_slots(ids, experts, ranks):
    if ranks < 1 or experts < 1 or experts % ranks or any(not 0 <= i < experts for i in ids):
        raise ValueError("Invalid EP shard")
    size = experts // ranks
    return [[(slot, i % size) for slot, i in enumerate(ids) if i // size == r] for r in range(ranks)]


def route(logits, bias, topk, scale, *, ergo=False):
    if not all(map(math.isfinite, [*logits, *bias, scale])) or scale <= 0:
        raise ValueError("Invalid router inputs")
    # Bias affects selection only. Log sigmoid avoids underflow for skewed Inkling inputs.
    logp = [min(x, 0) - math.log1p(math.exp(-abs(x))) for x in logits]
    ids = stable_topk([math.exp(p) + b for p, b in zip(logp, bias, strict=True)], topk)
    shift = 0 if ergo else max(logp[i] for i in ids)
    weights = [math.exp(logp[i] - shift) for i in ids]
    denom = math.fsum(weights) + (1e-20 if ergo else 0)
    return ids, [scale * p / denom for p in weights]


def expert(x, up, down, *, norm=None, gamma=1.0, caps=(4, 25)):
    """Small FP64 stage reference. Inkling interleaves gate/up and weights before down."""
    projected = matmul([x], up)[0]
    if norm is not None:
        activated = [max(0, v) ** 2 for v in projected]
    else:

        def cap(x, limit):
            return limit * math.tanh(x / limit) if limit > 0 else x

        activated = [
            cap(g, caps[0]) / (1 + math.exp(-g)) * cap(u, caps[1]) * gamma
            for g, u in zip(projected[::2], projected[1::2], strict=True)
        ]
    result = matmul([activated], down)[0]
    if norm is not None:
        rms = math.sqrt(math.fsum(x * x for x in result) / len(result) + 1e-12)
        result = [v / rms * s * gamma for v, s in zip(result, norm, strict=True)]
    return {"up": projected, "activation": activated, "down": result}


def combine(routed, shared=None):
    if not routed:
        raise ValueError("No expert results")
    merged = [math.fsum(column) for column in zip(*routed, strict=True)]
    if shared is not None:
        merged = [x + y for x, y in zip(merged, shared, strict=True)]
    return merged
