"""Offline-only 4/2/1 and 3/2/1 tile experiments. Never install in a serving site."""
import argparse
from collections import Counter
from pathlib import Path
import re
from unittest.mock import patch

from cdna2 import fusion
from cdna2.io import save, sha
from scripts.mini_load_sites import OPS


def extend(op, limit=4):
    """Reuse the reviewed decoder. The four-way variant splits residual triples."""
    if limit not in (3, 4):
        raise ValueError("Unsupported tile count")
    base = op[op.index("@triton.jit\ndef _paired_mm("):op.index("@triton.jit\ndef _prefill_next(")].strip()
    quad = base.replace("_paired_mm(", "_four_mm(")
    quad = fusion.replace(quad, "    if width == 1:\n        _packed_mm(A,",
                          f"    if width < {limit}:\n        _paired_mm(Width, A,")
    # Duplicate the independent second accumulator and its masked epilogue only.
    def copies(block):
        return "\n".join(re.sub(r"\b(r|src|acc|a|amax|outer)2\b", rf"\g<1>{j}", block)
                         .replace("(block + 1)", f"(block + {j-1})") for j in range(2, limit+1))
    for first, end in [("    r2 = tl.load", "\n    n ="), ("        a2 = tl.load", "\n        wrow ="),
                       ("        acc2 = tl.dot", "\n"), ("    if NV:\n        amax2 =", None)]:
        i = quad.index(first)
        j = len(quad) if end is None else quad.index(end, i)
        quad = quad[:i]+copies(quad[i:j])+quad[j:]
    plan = op[op.index("@triton.jit\ndef _pair_plan("):op.index("    leader = ", op.index("def _pair_plan("))]
    # Only a residual triple under the four-way policy needs another leader.
    tail = "((pos == 2) & (nxt != e)).to(tl.int32)" if limit == 4 else "0"
    plan = plan.replace("_pair_plan(", "_four_plan(") + f"""    last = tl.load(Experts + i + {limit-1}, i + {limit-1} < end, other=-1)
    pos = (i - head) % {limit}
    first = tl.where(e == last, {limit}, 1 + (nxt == e).to(tl.int32))
    tail = {tail}
    tl.store(Width + i, tl.where(e < 0, 0, tl.where(pos == 0, first, tail)), i < Blocks)
"""
    return op+"\n\n"+plan+"\n\n"+quad+"\n"


def reference(experts, limit=4):
    result = [0]*len(experts)
    i = 0
    while i < len(experts) and experts[i] >= 0:
        w = next(w for w in (limit, 2, 1) if experts[i:i+w] == [experts[i]]*w)
        result[i] = w
        i += w
    return result


def compile_trial(ns, out):
    import triton
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    from prefill_compile import inspect
    objects = {}

    def emit(key, fn, types, constants, warps):
        sig = dict(zip((a for a in fn.arg_names if a not in constants), types, strict=True))
        src = ASTSource(fn, signature=sig, constexprs=constants,
                        attrs={(i,): [["tt.divisibility", 16]] for i in range(len(types))})
        obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64),
                             options=dict(num_warps=warps, num_stages=1, enable_fp_fusion=False))
        stats = inspect(obj, out/key)
        objects[key] = dict(stats=stats, sha256=sha(out/(key+".hsaco")))
        print(key, stats["vgpr_count"], stats["scratch"], stats["mfma"], flush=True)

    for blocks in (248, 376):
        for name in ("_pair_plan", "_four_plan"):
            emit(name+str(blocks), ns[name], ["*i32"]*3, dict(Blocks=blocks), 4)
    for nv in (False, True):
        for repeat, k in ((8, 2304), (1, 1152)):
            types = ["*i32", "*fp16" if nv else "*bf16", "*u8", "*u8", *["*fp32"]*3,
                     *["*i32"]*3, "*bf16", "i32"]
            emit(f"four_{nv}_{repeat}", ns["_four_mm"], types,
                 dict(K=k, N=2304, REPEAT=repeat, NV=nv, BM=16, BN=32, BK=128 if nv else 64, LOADER=2), 2)
    return objects


def replay(ns, checkpoint, limit):
    import numpy as np
    import triton.runtime.interpreter as ti
    from prefill_interpret import aligned, buf, dot, plan, reference as project, weights, cast, bf, unpack, quantize
    rng = np.random.default_rng(181218)
    cases = []
    for n in (256, 512):
        for pattern in ("balanced", "hot", "random", "skew"):
            ids = np.array([rng.choice(128, 8, replace=False) if pattern == "random" else
                            (np.arange(8)+(8*i if pattern == "balanced" else
                             i % 17 if pattern == "skew" else 0)) % 128 for i in range(n)], np.int32)
            route = aligned(ids)
            widths = plan(ns["_four_plan"], route)
            count = int(route[2][0])//16
            expected = reference(route[1][:count].tolist(), limit)+[0]*(len(widths)-count)
            np.testing.assert_array_equal(widths, expected)
            cases.append(dict(n=n, pattern=pattern, tiles=count, groups=sum(w > 0 for w in expected),
                              paired=sum((v+31)//32 for v in Counter(ids.ravel()).values())))
    words = 0
    with (patch.object(ti.InterpreterBuilder, "cast_impl", cast),
          patch.object(ti.InterpreterBuilder, "create_dot", dot), np.errstate(invalid="ignore", divide="ignore")):
        # Mixed leaders and a partially filled tile. Full K, selected columns.
        ids = np.array([(np.arange(8)+(i//(39 if limit == 3 else 43))*3) % 128 for i in range(256)], np.int32)
        route = aligned(ids)
        widths = plan(ns["_four_plan"], route)
        assert {1, 2, limit} <= set(widths.tolist())
        for nv in (True, False):
            for rep, name, k in ((8, "w13", 2304), (1, "w2", 1152)):
                w, s, peak, den = weights(checkpoint, nv, name, 2272)
                bits, scale = quantize(unpack(bf(rng.standard_normal((ids.size//rep, k), dtype=np.float32))), nv)
                act = bits.view(np.float16) if nv else bits
                if not nv:
                    scale = np.zeros(len(act), np.float32)
                expected = project(ids, act.astype(np.float32) if nv else unpack(bits), scale,
                                   (w, s, peak, den), nv, rep)
                out = np.full((ids.size+1, 32), 0x7fff, np.uint16)
                ns["_four_mm"][(len(widths), 1)](
                    buf(widths), buf(act, not nv), buf(w), buf(s), buf(scale), buf(peak), buf(den),
                    *map(buf, route), buf(out, True), ids.size, K=k, N=32, REPEAT=rep, NV=nv,
                    BM=16, BN=32, BK=128 if nv else 64, LOADER=2)
                np.testing.assert_array_equal(out[:-1], expected)
                assert (out[-1] == 0x7fff).all()
                words += expected.size
    return dict(cases=cases, exact_words=words)


if __name__ == "__main__":
    import os
    from prefill_compile import kernels
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("builds", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--tiles", type=int, choices=(3, 4), default=4)
    args = parser.parse_args()
    if not __debug__:
        raise ValueError("Assertions required")
    source = args.builds/"prefill/site"
    dest = args.out/"trial/site"
    for name in (OPS, "cdna2_inkling/ops/linear.py"):
        path = dest/name
        path.parent.mkdir(parents=True, exist_ok=True)
        text = (source/name).read_text(encoding="utf8")
        path.write_text(extend(text, args.tiles) if name == OPS else text, encoding="utf8")
    ns = kernels(args.out, "trial")
    report = dict(device_execution=False, source=sha(dest/OPS), tiles=args.tiles)
    if os.environ.get("TRITON_INTERPRET") == "1":
        report["replay"] = replay(ns, args.checkpoint, args.tiles)
    else:
        report["objects"] = compile_trial(ns, args.out)
    save(args.out/"summary.json", report)
