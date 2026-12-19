"""Run separately under the offline gfx90a compiler and CPU interpreter."""
import argparse
import os
from pathlib import Path
from unittest.mock import patch

import triton

from cdna2.io import save, sha
from cdna2.models import checkpoint_check
from prefill_compile import kernels, inspect
from scripts.mini_load_sites import prepare


def compile_all(builds, out, *, batch=False):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    compiled = {}
    variants = (("wide", "_packed_mm", True, 64), ("bf16", "_packed_mm", True, 32),
                              ("prefill", "_prefill_next", True, 32), ("prefill", "_paired_mm", True, 32),
                              ("prefill", "_paired_mm", False, 32))
    for arm, name, nv, bn in ((("batch", "_packed_mm", True, 32),) if batch else variants):
        fn = kernels(builds, arm)[name]
        for repeat, k in ((8, 2304), (1, 1152)):
            types = ["*fp16" if nv else "*bf16", "*u8", "*u8", "*fp32", "*fp32", "*fp32",
                     "*i32", "*i32", "*i32", "*bf16", "i32"]
            if name == "_paired_mm":
                types.insert(0, "*i32")
            const = dict(K=k, N=2304, REPEAT=repeat, NV=nv, BM=16, BN=bn, BK=128 if nv else 64, LOADER=2)
            sig = dict(zip((a for a in fn.arg_names if a not in const), types, strict=True))
            # R is 40 or 120 at odd direct-four loads and always aligned otherwise.
            for align in ([16, 8] if arm in ("bf16", "batch") else [16]):
                label = f"{arm}{name}_{nv}_{repeat}_{align}"
                attrs = {(i,): [["tt.divisibility", 16]] for i, t in enumerate(types) if t != "i32" or align == 16}
                src = ASTSource(fn, signature=sig, constexprs=const, attrs=attrs)
                obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64),
                                     options=dict(num_warps=2, num_stages=1, enable_fp_fusion=False))
                stats = inspect(obj, out/label)
                print(label, stats["vgpr_count"], stats["scratch"], stats["mfma"], flush=True)
                assert stats["mfma"] and not stats["scratch"] and not stats["vgpr_spill_count"]
                compiled[label] = dict(stats=stats, sha256=sha(out/(label+".hsaco")))
    return compiled


def replay(builds, checkpoint, *, batch=False):
    import numpy as np
    import triton.runtime.interpreter as ti
    from prefill_interpret import aligned, audit, buf, dot, plan, reference, weights, cast, bf, unpack, quantize
    assert not checkpoint_check(checkpoint, hash_weights=True)
    rng = np.random.default_rng(181218)
    result = []
    arms = ("bf16", "batch") if batch else ("bf16", "prefill", "wide", "direct4")
    ns = {a: kernels(builds, a) for a in arms}
    with (patch.object(ti.InterpreterBuilder, "cast_impl", cast),
          patch.object(ti.InterpreterBuilder, "create_dot", dot), np.errstate(invalid="ignore", divide="ignore")):
        sizes = (5, 8, 10, 15, 16, 20) if batch else (24, 32, 5, 10, 15, 20, 256, 512)
        for tokens in sizes:
            for nv in ([True, False] if tokens >= 256 else [True]):
                for repeat, proj, full in ((8, "w13", 2304), (1, "w2", 1152)):
                    wide = tokens in (24, 32)
                    arm = "batch" if batch else "wide" if wide else "prefill" if tokens >= 256 else "direct4"
                    cols = 64 if wide else 32
                    tile = 128 if nv else 64
                    k = full
                    slices = [weights(checkpoint, nv, proj, pos) for pos in range(2304-cols, 2304, 32)]
                    amax, den = slices[0][2:]
                    w = np.concatenate([s[0] for s in slices], 1)[:, :, :k//(2 if nv else 1)].copy()
                    s = np.concatenate([s[1] for s in slices], 1)[:, :, :k//(16 if nv else 32)].copy()
                    ids = np.array([np.roll([0, 2, 5, 17, 63, 91, 123, 127 if j % 37 else 126], j % 8)
                                    for j in range(tokens)], np.int32)
                    route = aligned(ids)
                    if batch:
                        blocks = len(route[1])
                    else:
                        widths = plan(ns["prefill"]["_pair_plan"], route)
                        audit(ids, route, widths)
                        blocks = len(widths)
                    bits, peaks = quantize(unpack(bf(rng.standard_normal((ids.size//repeat, k), dtype=np.float32))), nv)
                    act = bits.view(np.float16) if nv else bits
                    x = act.astype(np.float32) if nv else unpack(bits)
                    if not nv:
                        peaks = np.zeros(len(act), np.float32)
                    expected = np.concatenate([reference(ids, x, peaks,
                        (w[:, j:j+32], s[:, j:j+32], amax, den), nv, repeat) for j in range(0, cols, 32)], 1)
                    key = ("_packed_mm" if tokens < 256 else
                           "_prefill_next" if nv and tokens == 256 else "_paired_mm")
                    for site, name, bn in (("bf16", "_grouped_mm", 32), (arm, key, cols)):
                        output = np.full((ids.size+1, cols), 0x7fff, np.uint16)
                        ns[site][name][(blocks, cols//bn)](
                            *([buf(widths)] if name == "_paired_mm" else []), buf(act, not nv),
                            buf(w), buf(s), buf(peaks), buf(amax), buf(den), *map(buf, route), buf(output, True),
                            ids.size, K=k, N=cols, REPEAT=repeat, NV=nv, BM=16, BN=bn, BK=tile, LOADER=2)
                        np.testing.assert_array_equal(output[:-1], expected, err_msg=f"{arm}/{name}")
                        assert (output[-1] == 0x7fff).all() and not ((expected & 0x7f80) == 0x7f80).any()
                    result.append(dict(arm=arm, rows=tokens, projection=proj, nv=nv, kernel=key,
                                       k=k, columns=cols, exact_words=int(expected.size)))
                    print(result[-1], flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("builds", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--batch", action="store_true")
    args = parser.parse_args()
    assert __debug__ and triton.__version__ == "3.9.0"
    if not __debug__:
        raise RuntimeError("Assertions required")
    if args.batch:
        from scripts.mini_batch_sites import prepare
    report = dict(device_execution=False, builds=prepare(args.builds), compiler=triton.__version__, source=sha(__file__))
    args.output.mkdir(parents=True)
    if os.environ.get("TRITON_INTERPRET") == "1":
        report["replay"] = replay(args.builds, args.checkpoint, batch=args.batch)
    else:
        report["objects"] = compile_all(args.builds, args.output, batch=args.batch)
    save(args.output/"summary.json", report)
