"""Generate component-only grouped loaders from the pinned Mini source."""
import ast
from hashlib import sha256
from textwrap import dedent, indent

from scripts import mini_loader

PICKS = {"nvfp4": "normal", "mxfp8": "trunc_signed"}
LIMITS = {"nvfp4": (8, 126), "mxfp8": (10, 246)}


def eligible(fmt, raw, scales):
    """Validate the entire immutable host bank once, outside any timed region."""
    import numpy as np

    low, high = LIMITS[fmt]
    if any(a.dtype != np.uint8 or not a.size or not a.flags.c_contiguous for a in (raw, scales)):
        raise ValueError("Expected contiguous nonempty byte banks")
    if raw.shape[:-1] != scales.shape[:-1] or raw.shape[-1] != scales.shape[-1] * (8 if fmt == "nvfp4" else 32):
        raise ValueError("Mismatched scale groups")
    if int(scales.min()) < low or int(scales.max()) > high:
        return False
    if fmt == "mxfp8":
        # Both signs of E4M3FN NaN are excluded. Bound host temporaries.
        data = raw.reshape(-1)
        step = 1 << 22
        for start in range(0, data.size, step):
            if np.any((data[start:start + step] & 127) == 127):
                return False
    return True


def mx_body(mode):
    # Reinterpret E4M3 / 256 as IEEE half. Widening normalises subnormal codes.
    start = """
u = raw.to(tl.int32)
h = ((u & 127) << 7) | ((u & 128) << 8)
x = h.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
"""
    if mode.endswith("_signed"):
        mode = mode.removesuffix("_signed")
        start = """
u = raw.to(tl.int8).to(tl.int16).to(tl.uint16, bitcast=True)
h = (u << 7) & 0xbfff
x = h.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
"""
    if mode == "trunc":
        # Finite E4M3 times an in-range power of two has no discarded bits.
        body = """
scale = ((s.to(tl.int32) + 8) << 23).to(tl.float32, bitcast=True)
y = tl.reshape(tl.reshape(x, (BN, BK // 32, 32)) * scale[:, :, None], (BN, BK))
bits = y.to(tl.uint32, bitcast=True) >> 16
"""
    elif mode == "offset":
        body = """
high = (x.to(tl.uint32, bitcast=True) >> 16).to(tl.int32)
delta = (s.to(tl.int32) - 119) * 128
scaled = tl.reshape(tl.reshape(high, (BN, BK // 32, 32)) + delta[:, :, None], (BN, BK))
bits = tl.where((u & 127) == 0, high, scaled)
"""
    else:
        raise ValueError(mode)
    return start + body + "w = bits.to(tl.uint16).to(tl.bfloat16, bitcast=True)\n"


def nv_body(mode):
    # Positive normal E4M3 scales use the same fraction and a bias eight larger.
    unpack = mini_loader.nibble("packed16").split("u = s.to", 1)[0]
    scale = """
scale = ((s.to(tl.uint16) + 64) << 7).to(tl.uint16).to(tl.float16, bitcast=True)
"""
    if mode == "normal":
        return unpack + scale + """
q = q0 * tl.full((), 16384., tl.float16)
w = tl.reshape(tl.reshape(q, (BN, BK // 16, 16)) * scale[:, :, None], (BN, BK))
"""
    if mode == "late":
        return unpack + scale + """
q = tl.reshape(tl.reshape(q0, (BN, BK // 16, 16)) * scale[:, :, None], (BN, BK))
w = q * tl.full((), 16384., tl.float16)
"""
    raise ValueError(mode)


def generate(base, fmt, mode):
    if sha256(base.encode()).hexdigest() != mini_loader.PIN:
        raise ValueError("Changed Mini grouped source")
    if mode == "control":
        return base
    if fmt == "nvfp4":
        if mode in ("packed16", "exact16"):
            return mini_loader.transform(base, mode)
        lo = base.index("                pair = tl.join(raw & 15, raw >> 4)")
        hi = base.index("            else:\n                exponent = s.to(tl.int32)", lo)
        body = nv_body(mode)
    elif fmt == "mxfp8":
        lo = base.index("                exponent = s.to(tl.int32)", base.index("        if LOADER:"))
        hi = base.index("        else:\n            raw = tl.load(W", lo)
        body = mx_body(mode)
    else:
        raise ValueError(fmt)
    result = base[:lo] + indent(body, " " * 16) + base[hi:]
    anchor = "    block = tl.program_id(0)"
    begin = result.index(anchor, result.index("def _grouped_mm("))
    guard = f"    tl.static_assert(LOADER == 2 and NV == {fmt == 'nvfp4'})\n"
    return result[:begin] + guard + result[begin:]


def labelled(text, mode):
    """Extract the very same decoder for exhaustive device and CPU comparisons."""
    lo = text.index("            if NV:\n", text.rindex("    for start in range(0, K, BK):"))
    hi = text.index("        else:\n            raw = tl.load(W", lo)
    probe = """
@triton.jit
def _decode(Packed, Scales, Out, BN: tl.constexpr, BK: tl.constexpr, NV: tl.constexpr, LOADER: tl.constexpr):
    pack: tl.constexpr = 2 if NV else 1
    group: tl.constexpr = 16 if NV else 32
    row = tl.program_id(0) * BN + tl.arange(0, BN)[:, None]
    raw = tl.load(Packed + row * (BK // pack) + tl.arange(0, BK // pack)[None, :])
    s = tl.load(Scales + row * (BK // group) + tl.arange(0, BK // group)[None, :])
"""
    probe += indent(dedent(text[lo:hi]), " " * 4)
    probe += "    tl.store(Out + row * BK + tl.arange(0, BK)[None, :], w)\n"
    return text.replace("def _grouped_mm(", f"def _grouped_mm_{mode}(") + probe


def units(text, path, mode):
    """Compile only the JIT functions from a checked, generated module."""
    import triton
    import triton.language as tl

    path.write_bytes(text.encode())
    tree = ast.parse(text)
    tree.body = [fn for fn in tree.body if isinstance(fn, ast.FunctionDef)
                 and any(ast.unparse(d) == "triton.jit" for d in fn.decorator_list)]
    env = dict(__name__=path.stem, triton=triton, tl=tl)
    exec(compile(tree, str(path), "exec"), env)
    return dict(grouped=env["_grouped_mm_" + mode], decode=env["_decode"], quantize=env["_quantize_rows"])


def fixtures(fmt):
    """Cover all 65,536 byte pairs, splitting out the control-only groups."""
    import numpy as np
    from cdna2.reference import e4m3fn, e8m0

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
            expected = np.where(np.isnan(value), 0x7fc0, rounded).astype(np.uint16)
        count = len(raw) * (254 if not nv and name == "direct" else 2 if name == "nan" else 256)
        yield name, raw, scales, expected, count


def compare_words(fmt, got, expected):
    """Compare all finite and infinite bits, including signed zero, and NaN positions."""
    import numpy as np

    if got.dtype != np.uint16 or expected.dtype != np.uint16 or got.shape != expected.shape:
        raise ValueError("Malformed operand output")
    inf = 0x7c00 if fmt == "nvfp4" else 0x7f80
    nan = (expected & 0x7fff) > inf
    np.testing.assert_array_equal((got & 0x7fff) > inf, nan)
    np.testing.assert_array_equal(got[~nan], expected[~nan])
