"""Distinguish FP32 summation orders and stress reduced Small TP8 without any weights."""
import argparse
from functools import partial
from pathlib import Path

import torch

from cdna2 import dspark_cpu
from cdna2 import small_dspark_cpu as draft
from cdna2 import small_dspark_numerics as numeric
from cdna2.io import save


def probe(k):
    """Retain +1 only if two opposite large values cancel before the unit enters the sum."""
    data = torch.ones(8, k, dtype=draft.BF)
    changed = dict(bf16=0, fp32=0, carry=0)
    terms = torch.cat([torch.arange(1, 129), torch.arange(k//8-4, k//8+68)])
    tested = 0
    for j in (1, 2, 4, 7, 8, 16, 32, 64, 128, k//8, k//8+1, k//8+64, k-64):
        positions = terms[terms != j]
        w = torch.zeros(len(positions), k, dtype=draft.BF)
        w[:, 0], w[:, j] = 2.**30, -(2.**30)
        w[torch.arange(len(w)), positions] = 1.
        expected = torch.nn.functional.linear(data, w)
        tested += len(w)
        for policy in changed:
            y = numeric.projection(data.chunk(8, 1), w.chunk(8, 1), "o_proj.weight", attention=policy)
            changed[policy] += int((y != expected).any(0).sum())
    return dict(width=k, arrangements=tested, changed=changed)


def sweep():
    policies = {
        "original": {},
        "fp32": dict(projection=partial(numeric.projection, attention="fp32", mlp="fp32")),
        "aligned": dict(projection=numeric.projection, attend=numeric.masked, joint_rnn=True),
    }
    lengths = [1, 4, 5, 6, 15, 16, 17, 33]
    rows = []
    for i in range(128):
        length = lengths[i % len(lengths)]
        args = numeric.reduced(2000+i, length)
        control = dspark_cpu.reference(*args)
        results = {}
        for name, kw in policies.items():
            stats = numeric.compare(draft.tp_forward(*args, **kw), control)
            results[name] = dict(ids=stats["ids"], different_ids=7-stats["matching_positions"],
                                 changed={k: n for k, n in stats["changed"].items() if n})
        rows.append(dict(seed=2000+i, context=length, independent=control[0], paths=results))
    totals = {}
    for name in policies:
        results = [r["paths"][name] for r in rows]
        totals[name] = dict(different_ids=sum(r["different_ids"] for r in results),
                            different_traces=sum(bool(r["changed"]) for r in results))
    return rows, totals


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    args = cli.parse_args()
    if args.report.exists():
        cli.error("Use a new report path")
    torch.set_num_threads(1)
    with torch.inference_mode():
        probes = [probe(k) for k in (6144, 18432)]
        rows, totals = sweep()
    print(probes, totals)
    save(args.report, dict(torch=torch.__version__, cpu=torch.backends.cpu.get_cpu_capability(),
                           threads=torch.get_num_threads(), probes=probes, totals=totals, cases=rows))
    if any(totals["aligned"].values()) or any(p["changed"]["carry"] for p in probes):
        raise SystemExit("Different CPU reduction or trace. Inspect the report.")
