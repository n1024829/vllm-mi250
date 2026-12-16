"""Desktop Triton checks for an isolated compact plan. No device execution."""
import argparse
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2.io import read, save, sha
from cdna2.verifier import PATTERNS, SEED, histogram, kernels, routes
from scripts.compact_plan import _compact
from scripts.mini_sensitivity import FIXTURES, fixtures
from prefill_compile import inspect


def compile_plans(ns, dest):
    report = {}
    for r in (64, 128):
        for fn in (ns["_verify_plan"], _compact):
            label = fn.__name__ + str(r)
            src = ASTSource(fn, signature={k:"*i32" for k in fn.arg_names[:4]}, constexprs={"R":r},
                            attrs={(j,): [["tt.divisibility", 16]] for j in range(4)})
            obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64),
                                 options=dict(num_warps=1, num_stages=1, enable_fp_fusion=False))
            stats = inspect(obj, dest/label)
            stats["static_instructions"] = len(re.findall(
                r"^\s*(?:s_|v_|global_|flat_|buffer_|ds_|scratch_)\w+", obj.asm["amdgcn"], re.M))
            stats["plan_bytes"] = (17*r+1)*4
            stats["grid"] = 1 if fn is _compact else r
            stats["spills"] = sum(stats[k] for k in ("vgpr_spill_count", "sgpr_spill_count", "scratch",
                                                       "private_segment_fixed_size"))
            report[label] = stats
    return report


def exercise(ns):
    from fusion_interpret import buf, cast
    from prefill_interpret import aligned, dot
    from mini_loader_interpret import fixture
    import triton.runtime.interpreter as ti
    from verifier_interpret import dense, plan

    result = dict(layouts=0, projections=0, words=0, rejected=0, linear=[])
    rng = np.random.default_rng(SEED)
    for width in (8, 16):
        r = width * 8
        storage = [np.full(n+2, -333, np.int32) for n in (16*r, r, 1)]
        slots, owners, end = layout = tuple(a[1:-1] for a in storage)

        def replay(ids, valid=True):
            _compact[(1,)](buf(ids), *map(buf, layout), R=r)
            assert all(a[0] == a[-1] == -333 for a in storage)
            if not valid:
                assert end[0] == 0 and (owners == -1).all()
                result["rejected"] += 1
                return
            active = histogram(ids.tolist())["active"]
            target = aligned(ids)
            assert end[0] == target[2][0] == active*16
            assert np.array_equal(slots[:end[0]], target[0][:end[0]])
            assert np.array_equal(owners[:active], target[1][:active]) and (owners[active:] == -1).all()
            result["layouts"] += 1

        cases = [routes(width, p) for p in PATTERNS]
        for key, record in read(FIXTURES)["observed"].items():
            if int(key.split("/")[1]) == width:
                cases.extend(fixtures(width, **record))
        for rows in cases:
            ids = np.array(rows, np.int32)
            replay(ids)
            plan(ns, ids)
        for v in (-1, 128, ids[0, 1]):
            bad = ids.copy()
            bad[0,0] = v
            replay(bad, False)
            replay(ids)
        with patch.object(ti.InterpreterBuilder, "cast_impl", cast), patch.object(
                ti.InterpreterBuilder, "create_dot", dot):
            # Real K, 32 output columns including the cross-fragment cancellation witness.
            for nv in (True, False):
                banks = {}
                for repeat in (8, 1):
                    dispersed, values = fixture(repeat, r, "dispersed", nv)
                    act, w, scales, peak, wm, den = values[:6]
                    banks[repeat] = (act, w[:, :32].copy(), scales[:, :32].copy(), peak, wm, den)
                    del values, w, scales
                for ids in (dispersed, np.array(cases[-1], np.int32), np.array(cases[3], np.int32), dispersed):
                    ids = ids.reshape(width, 8)
                    replay(ids)
                    baseline, _ = plan(ns, ids)
                    for repeat, (act, w, scales, peak, wm, den) in banks.items():
                        outputs = []
                        for route in (baseline, layout):
                            out = np.full((r+2, 32), 0x7fff, np.uint16)
                            ns["_grouped_mm"][(r, 1)](
                                buf(act, not nv), *map(buf, (w, scales, peak, wm, den, *route)),
                                buf(out[1:-1], True), r, K=act.shape[1], N=32, REPEAT=repeat,
                                NV=nv, BM=16, BN=32, BK=128 if nv else 64, LOADER=2)
                            assert (out[[0,-1]] == 0x7fff).all() and not (out[1:-1] == 0x7fff).any()
                            outputs.append(out)
                        np.testing.assert_array_equal(*outputs)
                        result["words"] += r*32
                        result["projections"] += 1
            from cdna2.linear_timing import shapes
            for s, n, k, fp in shapes():
                result["linear"].append(dense(ns, rng, width, s, min(n, 64+(n%64 or 64)), k, fp))
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("compile", "interpret"))
    cli.add_argument("site", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.mkdir(parents=True)
    ns = kernels(args.site, args.output)
    data = compile_plans(ns, args.output) if args.mode == "compile" else exercise(ns)
    save(args.output/"summary.json", dict(device_execution=False, triton=triton.__version__, seed=SEED,
         source=sha(Path(__file__).with_name("compact_plan.py")), results=data))
    print(data if args.mode == "interpret" else {k:(v["static_instructions"], v["spills"]) for k,v in data.items()})


if __name__ == "__main__":
    main()
