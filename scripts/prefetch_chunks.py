"""Full-K CPU replay of the prioritized prefill variants with captured route layouts."""

import argparse
import hashlib
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton.runtime.interpreter as ti

from cdna2.io import read, save, sha
from cdna2.models import checkpoint_check
from fusion_interpret import buf, cast
from fusion_reference import bf, quantize, unpack
from prefill_interpret import aligned, audit, dot, plan, reference, weights
from scripts.prefetch_traffic import validate
from scripts.prefetch_variants import load


def project(ns, checkpoint, rng, ids, nv, repeat):
    projection, k = ("w13", 2304) if repeat == 8 else ("w2", 1152)
    column = 2272 if repeat == 8 else 1152
    bank = weights(checkpoint, nv, projection, column)
    layout = aligned(ids)
    widths = plan(ns["_pair_plan"], layout)
    audit(ids, layout, widths)
    fn = "_pair_int_next" if nv else "_pair_lut_next"
    x = bf(rng.standard_normal((ids.size // repeat, k), dtype=np.float32))
    bits, maxima = quantize(unpack(x), nv)
    act = bits.view(np.float16) if nv else bits
    expected = reference(ids, act.astype(np.float32) if nv else unpack(bits), maxima, bank, nv, repeat)
    if not nv:
        maxima = np.zeros(len(act), np.float32)
    out = np.full((ids.size + 1, 32), 0x7FFF, np.uint16)
    ns[fn][(len(widths), 1)](
        buf(widths),
        buf(act, not nv),
        buf(bank[0]),
        buf(bank[1]),
        buf(maxima),
        buf(bank[2]),
        buf(bank[3]),
        *map(buf, layout),
        buf(out, True),
        ids.size,
        K=k,
        N=32,
        REPEAT=repeat,
        NV=nv,
        BM=16,
        BN=32,
        BK=128 if nv else 64,
        LOADER=2,
    )
    np.testing.assert_array_equal(out[:-1], expected)
    assert (out[-1] == 0x7FFF).all() and not ((expected & 0x7F80) == 0x7F80).any()
    return dict(
        tokens=len(ids),
        projection=projection,
        k=k,
        column=column,
        nv=nv,
        kernel=fn,
        paired=int((widths == 2).sum()),
        single=int((widths == 1).sum()),
        words=int(expected.size),
        sha256=hashlib.sha256(expected).hexdigest(),
    )


def run(site, dest, checkpoint, routes, target):
    if checkpoint_check(checkpoint, hash_weights=True):
        raise ValueError("Unexpected checkpoint")
    dest.mkdir(parents=True)
    ns = load(site, dest)
    values, _, schedule = validate(read(routes), target / "trajectories.json")
    rng = np.random.default_rng(1215)
    rows = []
    report = dict(
        cpu_only=True,
        complete=False,
        generated=sha(dest / "components.py"),
        routes_sha256=sha(routes),
        expert=rows,
    )
    for tokens in (512, 256):
        for layer in (0, 20):
            ids = values[f"chunk{tokens}"][schedule.index((layer, 0))].astype(np.int32)
            for repeat in (8, 1):
                rows.append(project(ns, checkpoint, rng, ids, layer == 0, repeat))
                print(tokens, layer, repeat, rows[-1]["paired"], flush=True)
                save(dest / "summary.json", report)
    report["complete"] = True
    save(dest / "summary.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("site", "dest", "checkpoint", "routes", "target"):
        cli.add_argument(key, type=Path)
    with (
        patch.object(ti.InterpreterBuilder, "cast_impl", cast),
        patch.object(ti.InterpreterBuilder, "create_dot", dot),
    ):
        run(**vars(cli.parse_args()))
