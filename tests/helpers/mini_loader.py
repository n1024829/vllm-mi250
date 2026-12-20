"""Offline source experiments on Mini's verified grouped expert. Does not modify any site."""
from hashlib import sha256
from pathlib import Path
import ast
import textwrap

from dataclasses import dataclass
from collections import Counter
from random import Random

OPS = 'cdna2_inkling/ops/cdna2.py'
PIN = 'ef09edd52dc4281efa7dcdbf76a10f05b74652928f389997bfe6cdb223b4a8b9'
VARIANTS = ('control', 'packed16', 'exact16')
SOURCE_PINS = {
    "control": PIN,
    "packed16": "e1677067dde3b469294b9f694d1a28f9c776e286f79c562e6d301c6b7af97bfe",
    "exact16": "473fb5e7c854660d3d0931393fd4a5911e8b0bb691ff65f9a4168f0abc6c7770",
    "singleton": "0d22e64d1d68e2ca1829cf921cadc31c4ac86afe2c2565c2e2eaca48ebb3bc90",
}


def nibble(mode):
    """E2M1 expands at 2^-14 of true magnitude, E4M3 at 2^-8. Restore both before dot."""
    if mode == 'packed16':
        # Place low nibble at bit 0 and high nibble at bit 16. Expand both together.
        body = '''
repl = raw.to(tl.uint32) * 0x1001
hb = ((repl & 0x00070007) << 9) | ((repl & 0x00080008) << 12)
both = tl.join(hb.to(tl.uint16), (hb >> 16).to(tl.uint16))
q0 = tl.reshape(both, (BN, BK)).to(tl.float16, bitcast=True)
'''
    elif mode == 'exact16':
        # Simpler reference with lower register pressure.
        body = '''
codes = tl.reshape(tl.join(raw & 15, raw >> 4), (BN, BK)).to(tl.int32)
hb = ((codes & 7) << 9) | ((codes & 8) << 12)
q0 = hb.to(tl.uint16).to(tl.float16, bitcast=True)
'''
    else:
        raise ValueError(mode)
    return body + '''
u = s.to(tl.int32)
sb = tl.where((u & 127) == 127, 0x7e00, (u & 127) << 7) | ((u & 128) << 8)
s0 = sb.to(tl.uint16).to(tl.float16, bitcast=True)
q = q0 * tl.full((), 16384.0, tl.float16)
scale = s0 * tl.full((), 256.0, tl.float16)
w = tl.reshape(tl.reshape(q, (BN, BK // 16, 16)) * scale[:, :, None], (BN, BK)).to(tl.float16)
'''


def source(site, mode):
    data = (site / OPS).read_bytes()
    if sha256(data).hexdigest() != PIN:
        raise ValueError("Verified input does not match pinned SHA-256")
    result = transform(data.decode(), mode)
    if sha256(result.encode()).hexdigest() != SOURCE_PINS[mode]:
        raise ValueError("Review changed generated source SHA-256")
    return result


def transform(src, mode):
    if mode == 'control':
        return src
    if mode == 'singleton':
        # Independent padding screen. Only for the pinned NVFP4 LOADER=2,
        # BM=16 path and validated prefix-packed slots. No host readback.
        # Reduction order changes, so reject on the first differing bit.
        return singleton(src)
    lo = src.index('                pair = tl.join(raw & 15, raw >> 4)')
    hi = src.index('            else:\n                exponent = s.to(tl.int32)', lo)
    replacement = '                if LOADER == 3:\n' + textwrap.indent(nibble(mode), ' ' * 20) + '                else:\n' + textwrap.indent(src[lo:hi], ' ' * 4)
    return src[:lo] + replacement + src[hi:]


def singleton(src):
    anchor = "    acc = tl.full((BM, BN), 0, tl.float32)"
    start = src.index("        wrow = e * N")
    end = src.index("        acc = tl.dot", start)
    body = src[start:end]
    assert src.count(anchor) == 1
    grouped = src.index("    for start in range(0, K, BK):", src.index(anchor))
    return src[:grouped] + """    if (tl.load(Sorted + block * BM) < R) & (tl.load(Sorted + block * BM + 1) >= R):
        slot = tl.load(Sorted + block * BM).to(tl.int64)
        one = slot // REPEAT
        single = tl.full((BN,), 0, tl.float32)
        for start in range(0, K, BK):
            col = start + k
            a = tl.load(A + one * K + col)
""" + textwrap.indent(body, '    ') + """            single += tl.sum(a[None, :].to(tl.float32) * w.to(tl.float32), 1)
        maximum = tl.load(RowMax + one)
        factor = (maximum * tl.load(WeightMax + e)) * tl.div_rn(1.0, 1536.0 * tl.load(Den))
        tl.store(Out + slot * N + n, (single * factor).to(tl.bfloat16))
        return
""" + src[grouped:]


def units(site, output, mode, *, labelled=False):
    import triton
    import triton.language as tl
    text = source(site, mode)
    lo = text.index('            if NV:\n', text.rindex('    for start in range(0, K, BK):'))
    body = text[lo:text.index('            else:\n                exponent = s.to(tl.int32)', lo)]
    text += "\n\n@triton.jit\ndef _decode(Packed, Scales, Out, BN: tl.constexpr, BK: tl.constexpr, NV: tl.constexpr, LOADER: tl.constexpr):\n"
    text += '''    i = tl.program_id(0)
    raw = tl.load(Packed + i * BN * (BK // 2) + tl.arange(0, BN)[:, None] * (BK // 2) + tl.arange(0, BK // 2)[None, :])
    s = tl.load(Scales + i * BN * (BK // 16) + tl.arange(0, BN)[:, None] * (BK // 16) + tl.arange(0, BK // 16)[None, :])
'''
    text += textwrap.indent(textwrap.dedent(body), ' ' * 4)
    text += '    tl.store(Out + i * BN * BK + tl.arange(0, BN)[:, None] * BK + tl.arange(0, BK)[None, :], w)\n'
    name = "_grouped_mm_" + mode if labelled else "_grouped_mm"
    text = text.replace("def _grouped_mm(", "def " + name + "(")
    tree = ast.parse(text)
    tree.body = [fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and any(ast.unparse(d).startswith('triton.jit') for d in fn.decorator_list)]
    gen = output / 'cache' / (mode+'.py')
    gen.parent.mkdir(parents=True, exist_ok=True)
    gen.write_text(text)
    env = dict(triton=triton, tl=tl, __name__='nibble_'+mode)
    exec(compile(tree, str(gen), 'exec'), env)
    env["_grouped_mm"] = env[name]
    return env


def oracle(raw, scales):
    import numpy as np
    # Independent float64 sign/magnitude evaluation. Keep the sign on zero.
    p = np.stack((raw & 15, raw >> 4), axis=-1).reshape(*raw.shape[:-1], raw.shape[-1]*2)
    q = np.array([0, .5, 1, 1.5, 2, 3, 4, 6])[p & 7] * np.where((p & 8) != 0, -1., 1.)
    e = (scales & 127).astype(np.int64) >> 3
    m = scales & 7
    sc = np.where(e == 0, m / 512., (1 + m / 8.) * np.exp2(e - 7))
    sc[(scales & 127) == 127] = np.nan
    sc *= np.where((scales & 128) != 0, -1., 1.)
    return (q * np.repeat(sc, 16, axis=-1)).astype(np.float16)


def compare(w, reference):
    import numpy as np
    assert w.shape == reference.shape and w.dtype == reference.dtype == np.float16
    ref_finite = np.isfinite(reference)
    np.testing.assert_array_equal(np.isnan(w), np.isnan(reference))
    np.testing.assert_array_equal(w[ref_finite].view('u2'), reference[ref_finite].view('u2'))
    return int(np.count_nonzero(w.view('u2') != reference.view('u2')))



@dataclass(frozen=True)
class Loaders:
    w13: str = "control"
    w2: str = "control"

    def __post_init__(self):
        if self.w13 not in VARIANTS or self.w2 not in VARIANTS:
            raise ValueError("Unsupported loader")


def select(config, repeat, nv, rows, k, n, args):
    """Inspect actual component buffers, never tensor values or graph state."""
    if not nv or rows not in (64, 128) or n != 2304 or (repeat, k) not in ((1, 1152), (8, 2304)):
        return "control"
    choice = config.w13 if repeat == 8 else config.w2
    if choice == "control":
        return choice
    shapes = ((rows // repeat, k), (128, n, k // 2), (128, n, k // 16),
              (rows // repeat,), (128,), (1,), None, None, (1,), (rows, n))
    types = ("float16", "uint8", "uint8", "float32", "float32", "float32",
             "int32", "int32", "int32", "bfloat16")
    for i, (x, shape, dtype) in enumerate(zip(args, shapes, types, strict=True)):
        if (str(x.dtype).split(".")[-1] != dtype or not x.is_contiguous() or x.device != args[0].device
                or not x.data_ptr() or x.data_ptr() % 16):
            return "control"
        if shape is None:
            if len(x.shape) != 1 or x.shape[0] < rows * (16 if i == 6 else 1):
                return "control"
        elif tuple(x.shape) != shape:
            return "control"
    return choice


def parameters(mode, repeat, nv, rows):
    if mode not in (*VARIANTS, "singleton") or repeat not in (1, 8) or rows not in (8, 64, 128):
        raise ValueError("Unknown component specialization")
    if mode != "control" and (not nv or rows not in (64, 128)):
        raise ValueError("Outside component experiment")
    opts = dict(num_warps=2, num_stages=1, enable_fp_fusion=False)
    if rows == 8:
        opts["waves_per_eu"] = 3
    return dict(K=2304 if repeat == 8 else 1152, N=2304, REPEAT=repeat, NV=nv, BM=16,
                BN=32, BK=128 if nv else 64, LOADER=3 if mode in VARIANTS[1:] else 2), opts


def routes(pattern, rows, seed=8411):
    rng = Random(seed)
    if rows not in (8, 64, 128):
        raise ValueError("Not a decode shape")
    if pattern == "repeated":
        return [e for _ in range(rows // 8) for e in rng.sample(range(8), 8)]
    if pattern == "skewed":
        return [e for _ in range(rows // 8) for e in rng.sample(range(4), 4) + rng.sample(range(4, 128), 4)]
    if pattern == "dispersed":
        return rng.sample(range(128), rows)
    if pattern == "uniform":
        return [e for _ in range(rows // 8) for e in rng.sample(range(128), 8)]
    raise ValueError(pattern)


def costs(ids, repeat, nv):
    """Synthetic logical reads for one projection, excluding cache/transaction effects."""
    histogram = Counter(ids)
    useful = len(ids)
    if any(e < 0 or e >= 128 for e in ids) or max(histogram.values()) > 16:
        raise ValueError("Expected at most 16 rows per expert")
    blocks, singles = len(histogram), sum(c == 1 for c in histogram.values())
    k = 2304 if repeat == 8 else 1152
    before = blocks * 16
    # Includes scale fragments. The activation is requested once per N tile.
    return dict(rows=useful, blocks=blocks, skipped=useful-blocks, singletons=singles,
                executed_rows=before, wasted_rows=before-useful, efficiency=useful/before,
                weights_scales=blocks * 2304 * (k//2+k//16 if nv else k+k//32),
                activation_reads=useful*72*k*2, output_writes=useful*2304*2,
                singleton_executed_rows=before-singles*15 if nv else None,
                singleton_extra_probe_bytes=blocks*72*2*4 if nv else None)
