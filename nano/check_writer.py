"""Compile the isolated Nano write or execute it with the CPU interpreter."""
import argparse
from itertools import product
from pathlib import Path
import re
import tempfile
from unittest.mock import patch

import numpy as np
import triton

from cdna2.io import save, sha
from ordered_writer import OPTIONS, residual_write


def compile_writer():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from fusion_compile import inspect

    results = {}
    for update, expanded in product(("bf16", "fp32"), (False, True)):
        sig = dict(Streams="*bf16", Update="*"+update, Gains="*fp32", Out="*bf16")
        src = ASTSource(residual_write, signature=sig, constexprs=dict(BLOCK=256, EXPANDED=expanded),
                        attrs={(i,): [["tt.divisibility", 16]] for i in range(4)})
        obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=OPTIONS)
        with tempfile.TemporaryDirectory() as folder:
            stats = inspect(obj, Path(folder)/update, update)
        if (any(stats[k] != 0 for k in ("vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size",
                                        "scratch_ops", "fma_ir")) or not stats["bf16_ir"]
                or re.search(r"\bv_\w*(?:fma|mad)\w*_f32|\bv_\w+_f64", obj.asm["amdgcn"])):
            raise ValueError("Unexpected scratch, contraction or FP64 instructions")
        results[update+("_expanded" if expanded else "")] = stats
    return results


def interpret(path):
    from fusion_interpret import buf, cast, ti
    from fusion_reference import bf, unpack

    def check(x, u, gains, expected, expanded=False):
        if (x.shape != (len(u), 3, 3072) or u.shape[1:] != (3072,)
                or gains.shape != (2, 3) or gains.dtype != np.float32 or x.dtype != np.uint16
                or u.dtype not in (np.uint16, np.float32) or expected.dtype != np.uint16
                or not len(x) or expected.shape != x.shape):
            raise ValueError("Bad fixture")
        out = buf(np.full_like(x, 65535), True)
        if expanded:
            np.testing.assert_array_equal(x, np.broadcast_to(x[:, :1], x.shape))
            x = x[:, 0].copy()
        with patch.object(ti.InterpreterBuilder, "cast_impl", cast):
            residual_write[(len(x), 12)](buf(x, True), buf(u, u.dtype == np.uint16),
                                         buf(gains), out, BLOCK=256, EXPANDED=expanded)
        np.testing.assert_array_equal(out.a, expected)
        return int(out.a.size)

    rng = np.random.default_rng(2061)
    x = bf(rng.standard_normal((3, 3, 3072), dtype=np.float32))
    u = rng.standard_normal((3, 3072), dtype=np.float32)
    g = np.array([[.02, .1, .7], [.98, .91, .92]], np.float32)
    results = {}
    for key, update in (("bf16", bf(u)), ("fp32", u)):
        z = unpack(update) if key == "bf16" else update
        ref = bf(unpack(x)*g[1, :, None] + z[:, None, :]*g[0, :, None])
        results[key] = check(x, update, g, ref)
        shared = np.broadcast_to(x[:, :1], x.shape)
        results[key+"_expanded"] = check(shared, update, g,
            bf(unpack(shared)*g[1, :, None]+z[:, None, :]*g[0, :, None]), True)
    if path:
        with np.load(path, allow_pickle=False) as data:
            args = [data[k] for k in ("streams", "update", "gains", "expected")]
            results["frozen"] = check(*args)
            results["frozen_expanded"] = check(*args, expanded=True)
            results["fixture"] = sha(path)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("compile", "interpret"))
    cli.add_argument("output", type=Path)
    cli.add_argument("--fixture", type=Path)
    args = cli.parse_args()
    if args.output.exists() or (args.fixture and args.mode != "interpret"):
        cli.error("Use fresh output and supply fixtures only to the interpreter")
    stats = compile_writer() if args.mode == "compile" else interpret(args.fixture)
    save(args.output, dict(cpu_only=True, triton=triton.__version__, mode=args.mode, results=stats,
                           kernel=sha(Path(__file__).with_name("ordered_writer.py"))))
    print(stats)
