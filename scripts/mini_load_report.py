"""Compare matching private results. Keep text and token hashes out of the report."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
from statistics import median

from cdna2.io import read, sha
from scripts import mini_load as load
from scripts.dspark_pair import require


def audited(path, plan, manifest):
    receipt = read(path/"receipt.json")
    require(sha(path/"summary.json") == receipt["summary"] and not (path/"failure.json").exists(),
            "Unverified or failed launch")
    summary = read(path/"summary.json")
    arm = summary["arm"]
    require(summary["status"] == "complete" and summary["manifest"] == manifest
            and summary["synthetic"] is False and summary["profile"] is False
            and summary["site"] == plan["servers"][arm]["site_sha256"] and summary["peak_hbm_bytes"] > 0,
            "Ineligible measurement")
    require(sha(path/"pairs.private.json") == receipt["pairs"], "Changed private pair file")
    pairs = read(path/"pairs.private.json")
    specs = load.matrix(arm, summary["order"], sampled=summary["sampled"])
    for spec, row, group in zip(specs, summary["measurements"], pairs, strict=True):
        metrics = row["metrics"]
        expected = {"prefill": 1, "application": 12, "fixed": 16}[spec["kind"]]
        server = plan["servers"][arm]
        depth = server["depth"]
        if server.get("batch_policy"):
            depth, = [k for lo, hi, k in server["batch_policy"] if lo <= spec["clients"] <= hi]
            hist = metrics["verified_widths"]
            require(set(hist) <= {"4", "7"} and hist.get(str(depth), 0) > 0
                    and sum(hist.values()) == metrics["steps"]
                    and sum(int(w)*n for w, n in hist.items()) == metrics["verified"],
                    "Invalid batch verification counts")
        require(row["spec"] == spec and metrics["requests"] == len(group) == expected
                and len({r["prompt"] for r in group}) == expected
                and metrics["output_tokens"] == sum(r["tokens"] for r in group)
                and metrics["clients"] == spec["clients"] and metrics["decode_fraction"][-1] > 0
                and str((depth+1)*spec["clients"]) in metrics["graphs"],
                "Missing prompts, overlap or full-width replay")
    return summary, pairs


def curve(launch):
    """Compare each concurrency with its solo block at the same workload and seed."""
    summary, pairs = launch
    require(summary["arm"] in ("bf16", "wide", "direct4", "trim4", "batch") and not summary["grouped"],
            "Expected a closed-loop load sweep")
    rows = {}
    for row, group in zip(summary["measurements"], pairs, strict=True):
        s = row["spec"]
        key = s["kind"], s["seed"], s["clients"]
        require(key not in rows, "Repeated load")
        rows[key] = row["metrics"], group
    result = {}
    for kind in ("fixed", "application"):
        result[kind] = {}
        for n in load.LOADS:
            by_seed = []
            for seed in load.SEEDS:
                base, controls = rows[kind, seed, 1]
                current, users = rows[kind, seed, n]
                same = 0
                for u, v in zip(controls, users, strict=True):
                    require(u["prompt"] == v["prompt"], "Mismatched load input")
                    same += int(all(u[k] == v[k] for k in ("output", "tokens", "finish")))
                require(summary["sampled"] or same == len(users), "Greedy stream changed across loads")
                by_seed.append(dict(seed=seed, identical=same, requests=len(users), completed=current["completed"],
                                    full_decode_fraction=current["refill_decode_fraction"][-1],
                                    full_inflight_fraction=current["inflight_fraction"][-1],
                                    aggregate_tps=current["aggregate_tps"], refill_tps=current["refill_tps"],
                                    aggregate_ratio=current["aggregate_tps"]/base["aggregate_tps"],
                                    refill_ratio=current["refill_tps"]/base["refill_tps"],
                                    ttft_s=current["ttft_s"], elapsed_s=current["elapsed_s"],
                                    decode_tps=current["decode_tps"]))
            result[kind][str(n)] = by_seed
    return result


def compare(left, right):
    a, first = left
    b, second = right
    pair = (a["arm"], b["arm"])
    require((pair == ("bf16", "bf16") if a["grouped"] else
             pair in (("bf16", "wide"), ("bf16", "direct4"), ("prefill-control", "prefill"),
                      ("bf16", "batch"), ("trim4", "batch"), ("bf16", "trim4")))
            and not b["grouped"]
            and a["manifest"] == b["manifest"] and a["order"] == b["order"]
            and a["sampled"] == b["sampled"] and a["sampled"] is False, "Need matched greedy launches")
    groups = defaultdict(lambda: defaultdict(list))
    for x, y, original, changed in zip(a["measurements"], b["measurements"], first, second, strict=True):
        require(x["spec"] == y["spec"], "Changed workload")
        spec = x["spec"]
        for u, v in zip(original, changed, strict=True):
            require(all(u[k] == v[k] for k in ("prompt", "output", "tokens", "finish")), "Output divergence")
        values = groups[f'{spec["kind"]}/{spec["clients"]}/{spec["length"]}']
        for key in ("aggregate_tps", "refill_tps", "ttft_s", "elapsed_s", "decode_tps", "server_prefill_s"):
            if key == "refill_tps" and (spec["kind"] == "prefill" or a["grouped"]):
                continue
            u, v = x["metrics"][key], y["metrics"][key]
            if isinstance(u, dict):
                u, v = u["median"], v["median"]
            require(0 < u < math.inf and 0 < v < math.inf, "Invalid timing")
            values[key].append(v/u)
    return dict(control="grouped" if a["grouped"] else a["arm"], candidate=b["arm"],
                order=a["order"], output_parity=True,
                ratios={k: {metric: median(values) for metric, values in group.items()}
                        for k, group in groups.items()})


if __name__ == "__main__":
    from scripts.mini_load_package import verify
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    args = parser.parse_args()
    plan = verify(args.manifest)
    control = audited(args.control, plan, args.manifest)
    print(compare(control, audited(args.candidate, plan, args.manifest)) if args.candidate else curve(control))
