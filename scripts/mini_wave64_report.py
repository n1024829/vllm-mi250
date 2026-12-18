"""Summarise one three-way GPU comparison without disclosing request contents."""
import argparse
import math
from pathlib import Path
from statistics import median

from cdna2.io import canonical, read, sha
from cdna2.mini_kv_dspark import TABLE
from scripts import mini_load as load, mini_load_report
from scripts.dspark_pair import require
from scripts.mini_wave64_device import load_micro
from scripts.mini_wave64_sites import ARMS, marks

METRICS = ("aggregate_tps", "refill_tps", "decode_tps", "ttft_s", "elapsed_s", "server_prefill_s")


def compare(launches):
    require(set(launches) == set(ARMS), "Need the control and both candidates")
    base = launches["bf16"][0]
    order = base["order"]
    rows = {}
    for arm, (summary, groups) in launches.items():
        require(summary["arm"] == arm and summary["order"] == order and summary["manifest"] == base["manifest"]
                and summary["micro"] == base["micro"] and summary["marks"] == marks(arm)
                and summary["sampled"] is False and summary["grouped"] is False,
                "Unmatched launch or router")
        rows[arm] = {}
        for spec, row, group in zip(load.matrix("bf16", order), summary["measurements"], groups, strict=True):
            require(row["spec"] == spec and group, "Mismatched load")
            metrics = row["metrics"]
            key = spec["kind"], spec["clients"], spec["seed"]
            ids = [tuple(g[k] for k in ("prompt", "output", "tokens", "finish")) for g in group]
            values = {}
            for name in METRICS:
                v = metrics[name]
                v = v["median"] if isinstance(v, dict) else v
                require(0 < v < math.inf, "Invalid timing")
                values[name] = v
            rows[arm][key] = ids, values
    results = {}
    for kind in ("fixed", "application"):
        for n in load.LOADS:
            results[f"{kind}/{n}"] = by_arm = {}
            for arm in ARMS:
                ratios, absolute = {}, {}
                for seed in load.SEEDS:
                    ids, numbers = rows[arm][kind, n, seed]
                    control, ref = rows["bf16"][kind, n, seed]
                    require(ids == control == rows["bf16"][kind, 1, seed][0], "Greedy output or prompt divergence")
                    for name, val in numbers.items():
                        ratios.setdefault(name, []).append(val/ref[name])
                        absolute.setdefault(name, []).append(val)
                by_arm[arm] = dict(medians={k: median(v) for k, v in absolute.items()},
                                   candidate_over_control={k: median(v) for k, v in ratios.items()},
                                   paired_by_seed=ratios)
    return dict(order=order, output_parity=True, results=results, seeds=list(load.SEEDS),
                peak_hbm_bytes={arm: summary["peak_hbm_bytes"] for arm, (summary, _) in launches.items()})


def report(plan, manifest, timing, paths):
    from cdna2.io import digest
    micro = load_micro(timing, manifest)
    result = dict(device=micro["device"], router={k: v["stats"] for k, v in micro["cases"].items()})
    if paths:
        launches = {}
        for arm, path in zip(ARMS, paths, strict=True):
            summary, pairs = mini_load_report.audited(path, plan, manifest)
            dispatch = read(path/"verifier-dispatch.json")
            expected = sorted(["expert/"+k for k in TABLE["expert"]] + marks(arm))
            require(dispatch == dict(table=digest(TABLE), keys=expected)
                    and summary["micro"] == sha(timing/"micro.json")
                    and read(path/"mini-dspark.json") == plan["servers"][arm],
                    "Incorrect dispatch, server or timing evidence")
            launches[arm] = summary, pairs
        result["serving"] = compare(launches)
    return result


if __name__ == "__main__":
    from scripts.mini_wave64_package import verify
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("timing", type=Path)
    parser.add_argument("paths", nargs="*", type=Path, help="bf16 argmax packed for one order")
    args = parser.parse_args()
    print(canonical(report(verify(args.manifest), args.manifest, args.timing, args.paths)))
