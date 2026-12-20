# Exponential coefficients from SLEEF, Copyright Naoki Shibata and contributors 2010 - 2025.
# Distributed under the Boost Software License 1.0, see LICENSE-SLEEF.txt.
"""AVX2-compatible sigmoid for the optional Nano TP1 router diagnostic.

The degree-seven exponential uses SLEEF's single-precision range reduction
and coefficients, evaluated in PyTorch. FP64 temporaries preserve the product
until a single FP32 rounding. See https://github.com/shibatch/sleef/blob/master/src/libm/sleefsimdsp.c
and the project's Boost Software License 1.0.
"""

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


def sigmoid(logits):
    if logits.dtype != torch.float32:
        raise ValueError("Expected FP32 router scores")
    x = -logits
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
    e = torch.where(x > 100, torch.inf, torch.where(x < -104, 0.0, e))
    return (1.0 + e).double().reciprocal().float()
