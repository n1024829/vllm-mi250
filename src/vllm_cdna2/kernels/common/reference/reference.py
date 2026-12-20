"""Independent scalar decoders for canonical, row-major fixture layouts."""

from math import ceil, fsum, isfinite, ldexp, sqrt

E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def e2m1(code):
    return (-1.0 if code & 8 else 1.0) * E2M1[code & 7]


def e4m3fn(code):
    exponent, mantissa = (code >> 3) & 15, code & 7
    if exponent == 15 and mantissa == 7:
        return float("nan")
    magnitude = ldexp(
        mantissa / 8 if exponent == 0 else 1 + mantissa / 8, -6 if exponent == 0 else exponent - 7
    )
    return -magnitude if code & 128 else magnitude


def e8m0(code):
    return float("nan") if code == 255 else ldexp(1.0, code - 127)


def unpack(data, length):
    if length < 0 or len(data) != ceil(length / 2) or (length % 2 and data[-1] & 0xF0):
        raise ValueError("Incorrect FP4 row size")
    return [(data[i // 2] >> (4 * (i % 2))) & 15 for i in range(length)]


def pack(codes):
    if any(not 0 <= v < 16 for v in codes):
        raise ValueError("FP4 code outside 0–15")
    return bytes(
        codes[i] | ((codes[i + 1] if i + 1 < len(codes) else 0) << 4) for i in range(0, len(codes), 2)
    )


def decode(packed, scales, *, n, k, fmt, row_block=1, outer=1.0):
    """outer is the decoded multiplicative scale, after publisher-specific transforms."""
    if fmt not in {"nvfp4", "mxfp4", "mxfp8"}:
        raise ValueError(f"Unsupported format {fmt}")
    group = 16 if fmt == "nvfp4" else 32
    stride = k if fmt == "mxfp8" else ceil(k / 2)
    scale_stride = ceil(k / group)
    if min(n, k, row_block) < 1 or len(packed) != n * stride:
        raise ValueError("Incorrect packed matrix size")
    if len(scales) != ceil(n / row_block) * scale_stride:
        raise ValueError("Incorrect number of block scales")
    if not isfinite(outer) or outer <= 0 or (fmt != "nvfp4" and outer != 1.0):
        raise ValueError("Invalid outer scale")
    scale_decode = e4m3fn if fmt == "nvfp4" else e8m0
    value_decode = e4m3fn if fmt == "mxfp8" else e2m1
    numeric_scales = [scale_decode(code) for code in scales]
    if any(not isfinite(value) or value < 0 for value in numeric_scales):
        raise ValueError("Invalid block scale")
    result = []
    for r in range(n):
        raw = packed[r * stride : (r + 1) * stride]
        codes = raw if fmt == "mxfp8" else unpack(raw, k)
        values = [
            value_decode(code) * numeric_scales[r // row_block * scale_stride + c // group] * outer
            for c, code in enumerate(codes)
        ]
        if any(not isfinite(value) for value in values):
            raise ValueError("Non-finite decoded weight")
        result.append(values)
    return result


def matmul(inputs, weights):
    return [[fsum(a * b for a, b in zip(row, col, strict=True)) for col in weights] for row in inputs]


def stable_topk(scores, k):
    if not 0 < k <= len(scores) or any(not isfinite(x) for x in scores):
        raise ValueError("Invalid routing scores")
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:k]


def error_metrics(reference, actual):
    pairs = list(zip(reference, actual, strict=True))
    if not pairs:
        raise ValueError("Empty numeric comparison")
    if any(not isfinite(a) or not isfinite(b) for a, b in pairs):
        return {"nonfinite": sum(not isfinite(a) or not isfinite(b) for a, b in pairs)}
    diffs = [abs(a - b) for a, b in pairs]
    norm_a = sqrt(fsum(a * a for a, _ in pairs))
    norm_b = sqrt(fsum(b * b for _, b in pairs))
    return {
        "nonfinite": 0,
        "max_abs": max(diffs),
        "worst_index": diffs.index(max(diffs)),
        "relative_l2": sqrt(fsum(d * d for d in diffs)) / max(norm_a, 1e-30),
        "cosine": fsum(a * b for a, b in pairs) / (norm_a * norm_b) if norm_a and norm_b else None,
    }
