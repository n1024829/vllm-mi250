# Exponential coefficients from SLEEF, Copyright Naoki Shibata and contributors 2010 - 2025.
# Distributed under the Boost Software License 1.0, see LICENSE-SLEEF.txt.
"""AVX2-compatible sigmoid for the optional Nano TP1 router diagnostic.

The degree-seven exponential uses SLEEF's single-precision range reduction
and coefficients, evaluated in PyTorch. FP64 temporaries preserve the product
until a single FP32 rounding. See https://github.com/shibatch/sleef/blob/master/src/libm/sleefsimdsp.c
and the project's Boost Software License 1.0.
"""

import os
import struct

import torch


def _f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


_HIGH = 0.693145751953125
_LOW = _f32(0.6931471805599453 - _HIGH)
_POLY = tuple(
    map(
        _f32,
        (
            0.00019852761761285,
            0.00139304355252534,
            0.0083333607763052,
            0.0416664853692055,
            0.1666666716337204,
            0.5,
        ),
    )
)


def vector_exp(x):
    if x.dtype != torch.float32:
        raise ValueError("Expected FP32 inputs")
    n = torch.round(x * 1.4426950408889634)
    k = n.double()
    residual = (x.double() - k * _HIGH).float()
    residual = (residual.double() - k * _LOW).float()
    r = residual.double()
    p = torch.full_like(x, _POLY[0])
    for coefficient in _POLY[1:]:
        p = (p.double() * r + coefficient).float()
    mantissa = 1.0 + (r + (residual * residual).double() * p.double()).float()
    # Split the scale to keep each factor a normal power of two.
    first = n.clamp(-126, 127).int()
    second = (n - first.float()).clamp(-126, 127).int()
    e = mantissa * ((second + 127) << 23).view(torch.float32)
    e = e * ((first + 127) << 23).view(torch.float32)
    return torch.where(x > 100, torch.inf, torch.where(x < -104, 0.0, e))


def sigmoid(logits):
    if logits.dtype != torch.float32:
        raise ValueError("Expected FP32 router scores")
    return (1.0 + vector_exp(-logits)).double().reciprocal().float()


def vector_silu(x):
    # Match the independent FP32 convolution before rounding once to BF16.
    return (x.double() / (1.0 + vector_exp(-x)).double()).float()


softmax_dispatches = 0


def _use_fused_softmax(score, live):
    flag = os.getenv("VLLM_CDNA2_NANO_ORDERED_SOFTMAX", "0")
    if flag not in ("0", "1"):
        raise ValueError("Expected VLLM_CDNA2_NANO_ORDERED_SOFTMAX=0 or 1")
    return (
        flag == "1"
        and os.getenv("VLLM_CDNA2_NANO_4K") == "1"
        and torch.version.hip is not None
        and score.is_cuda
        and score.device == live.device
        and score.dtype == torch.float32
        and live.dtype == torch.bool
        and score.ndim == 3
        and score.size(1) == 16
        and 0 < len(score) <= 64
        and score.size(-1) in (16, 32, 64, 128, 256, 512, 1024, 2048)
        and score.is_contiguous()
        and live.is_contiguous()
        and not torch.cuda.is_current_stream_capturing()
    )


def vector_softmax(score, live):
    """Replicate the pinned AVX2 last-axis reduction on packed causal rows."""
    if score.size(-1) < 8 or score.size(-1) % 8 or live.shape != (len(score), score.size(-1)):
        raise ValueError("Expected padded attention rows")
    if _use_fused_softmax(score, live):
        from vllm_cdna2.models.mistral5_nano.ordered_softmax import _fused_softmax

        global softmax_dispatches
        result = _fused_softmax(score, live)
        softmax_dispatches += 1
        return result

    mask = live[:, None, :]
    peak = score.masked_fill(~mask, -torch.inf).amax(-1, keepdim=True)
    weights = vector_exp((score - peak).masked_fill(~mask, 0.0)).masked_fill(~mask, 0.0)
    # Accumulate consecutive eight-wide vectors, including a zero-filled tail.
    lanes = sum(weights.split(8, -1))
    short = sum(lanes.unbind(-1))
    for half in (4, 2, 1):
        lanes = lanes[..., :half] + lanes[..., half:]
    # PyTorch reduces fewer than eight live values in scalar order.
    total = torch.where(live.sum(-1, keepdim=True) < 8, short, lanes.squeeze(-1))
    return weights * total.double().reciprocal().float().unsqueeze(-1)
