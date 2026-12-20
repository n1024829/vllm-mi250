from tests.helpers import mini_loader

LIMITS = {"nvfp4": (8, 126), "mxfp8": (10, 246)}


def eligible(fmt, raw, scales):
    """Validate the entire immutable host bank once, outside any timed region."""
    import numpy as np

    low, high = LIMITS[fmt]
    if any(a.dtype != np.uint8 or not a.size or not a.flags.c_contiguous for a in (raw, scales)):
        raise ValueError("Expected contiguous nonempty byte banks")
    if raw.shape[:-1] != scales.shape[:-1] or raw.shape[-1] != scales.shape[-1] * (
        8 if fmt == "nvfp4" else 32
    ):
        raise ValueError("Mismatched scale groups")
    if int(scales.min()) < low or int(scales.max()) > high:
        return False
    if fmt == "mxfp8":
        # Both signs of E4M3FN NaN are excluded. Bound host temporaries.
        data = raw.reshape(-1)
        step = 1 << 22
        for start in range(0, data.size, step):
            if np.any((data[start : start + step] & 127) == 127):
                return False
    return True


def fixtures(fmt):
    """Cover all 65,536 byte pairs, splitting out the control-only groups."""
    import numpy as np

    from vllm_cdna2.kernels.common.reference.reference import e4m3fn, e8m0

    nv = fmt == "nvfp4"
    low, high = LIMITS[fmt]
    codes = np.arange(256, dtype=np.uint8)
    legal = (codes >= low) & (codes <= high)
    for name, scale_ids in (("direct", codes[legal]), ("scale", codes[~legal]), ("nan", codes[legal])):
        if nv and name == "nan":
            continue
        raw = np.tile(codes, (len(scale_ids), 8)).reshape(-1, 32, 64)
        if not nv and name == "direct":
            raw[(raw & 127) == 127] -= 1
        scales = np.broadcast_to(scale_ids[:, None, None], (len(raw), 32, 8 if nv else 2)).copy()
        if eligible(fmt, raw, scales) != (name == "direct"):
            raise ValueError("Incorrect domain selection")
        if nv:
            expected = mini_loader.oracle(raw, scales).view(np.uint16)
        else:
            table = np.array([e4m3fn(i) for i in range(256)])
            power = np.array([e8m0(int(i)) for i in scale_ids])
            with np.errstate(over="ignore", invalid="ignore"):
                value = (table[raw] * power[:, None, None]).astype(np.float32)
            bits = value.view(np.uint32)
            rounded = (bits + 32767 + ((bits >> 16) & 1)) >> 16
            expected = np.where(np.isnan(value), 0x7FC0, rounded).astype(np.uint16)
        count = len(raw) * (254 if not nv and name == "direct" else 2 if name == "nan" else 256)
        yield name, raw, scales, expected, count


def compare_words(fmt, got, expected):
    """Compare all finite and infinite bits, including signed zero, and NaN positions."""
    import numpy as np

    if got.dtype != np.uint16 or expected.dtype != np.uint16 or got.shape != expected.shape:
        raise ValueError("Malformed operand output")
    inf = 0x7C00 if fmt == "nvfp4" else 0x7F80
    nan = (expected & 0x7FFF) > inf
    np.testing.assert_array_equal((got & 0x7FFF) > inf, nan)
    np.testing.assert_array_equal(got[~nan], expected[~nan])
