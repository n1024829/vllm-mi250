"""Compile or interpret the selectors taken directly from the staged wheels."""
import argparse
import os
from pathlib import Path

import numpy as np
import triton

from cdna2.io import save, sha
from dspark_interpret import Buffer
from prefill_compile import inspect, kernels
from scripts.dspark_pair import require
from scripts.mini_wave64_sites import ARMS, KERNEL, prepare


def compile_one(fn, packed, path):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    signature = dict(Scores="*fp32", Logits="*fp32", Ids="*i64", Selected="*fp32")
    src = ASTSource(fn, signature=signature, constexprs={"PACK": packed},
                    attrs={(i,): [["tt.divisibility", 16]] for i in range(4)})
    obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64),
                         options=dict(num_warps=1, num_stages=1, enable_fp_fusion=False))
    stats = inspect(obj, path)
    return dict(stats=stats, object_sha256=sha(path.with_suffix(".hsaco")))


def replay(fn, packed, fixture):
    with np.load(fixture, allow_pickle=False) as data:
        scores, logits = data["scores"], data["logits"]
        require(scores.shape == logits.shape == (1232, 128) and scores.dtype == logits.dtype == np.float32
                and np.isfinite(scores).all() and np.isfinite(logits).all(), "Bad Mini score rows")
        reference = np.argsort(-scores, axis=1, kind="stable")[:, :8]
        raw = np.take_along_axis(logits, reference, axis=1)
        ids = np.full((len(scores), 8), -1, dtype=np.int64)
        selected = np.full(ids.shape, np.nan, dtype=np.float32)
        fn[(len(scores),)](*map(Buffer, (scores, logits, ids, selected)), packed, num_warps=1)
        require(np.array_equal(ids, reference) and np.array_equal(ids, data["ids"])
                and np.array_equal(selected.view(np.int32), raw.view(np.int32))
                and np.array_equal(selected.view(np.int32), data["selected"].view(np.int32)),
                "Selector differs from stable sort")
        ordered = np.sort(scores, axis=1)
        return dict(rows=len(ids), exact_ids=ids.size, exact_logits=ids.size,
                    ties=int((ordered[:, -8] == ordered[:, -9]).sum()), fixture=sha(fixture))


def run(builds, output, fixture):
    sites = prepare(builds)
    interpret = os.environ["TRITON_INTERPRET"] == "1"
    dest = output / ("replay" if interpret else "compile")
    dest.mkdir(parents=True)
    results = {}
    for arm in ARMS[1:]:
        fn = kernels(builds, arm)["_wave64_select8"]
        packed = arm == "packed"
        results[arm] = replay(fn, packed, fixture) if interpret else compile_one(fn, packed, dest/arm)
        print(arm, results[arm], flush=True)
    save(dest/"summary.json", dict(sites=sites, source=sha(KERNEL), compiler=triton.__version__,
                                   device_execution=False, results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("builds", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("fixture", type=Path)
    args = parser.parse_args()
    run(args.builds, args.output, args.fixture)
