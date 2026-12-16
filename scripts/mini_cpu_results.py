"""Validate paired AVX2 evidence and summarise full forwards without publishing token IDs."""
import argparse
from collections import defaultdict
import math
from pathlib import Path
from statistics import median

from cdna2.io import read, save, sha
from scripts.dspark_pair import require


ARMS = ("control", "reuse", "selective")
WIDTHS = (1, 2, 4, 8, 16, 32, 256, 512)


def describe(values):
    require(all(0 < x < math.inf for x in values), "Bad timing")
    return dict(n=len(values), median=median(values), low=min(values), high=max(values))


def paired(times):
    result = {k:describe(v) for k,v in times.items()}
    for k in times.keys()-{"control"}:
        ratios = [x/y for x,y in zip(times["control"],times[k],strict=True)]
        result[k].update(speedup=describe(ratios), losses=sum(x < 1 for x in ratios))
    return result


def projections(study):
    result = {}
    require(study["complete"] and study["cpu_only"] and len(study["rows"]) == 52, "Incomplete study")
    for fmt in ("nv", "mx"):
        for op in ("w13_weight", "w2_weight"):
            key = fmt+"/"+op
            rows = [r for r in study["rows"] if r["key"] == key]
            require([r["multiplicity"] for r in rows if r["fold"]=="fit"] == [1,2,4,8,16]
                    and [r["tokens"] for r in rows if r["fold"]=="validation"] == list(WIDTHS), "Missing case")
            for row in rows:
                arms = ARMS if row["fold"]=="validation" else ARMS[:2]
                require(row["unequal"]==0 and row["words"]==row["tokens"]*8*2304
                        and row["pairs"]>=4 and not row["pairs"]%2
                        and set(row["milliseconds"]) == set(arms)
                        and all(len(v)==row["pairs"] for v in row["milliseconds"].values()), "Missing pairs")
                if len(arms)==3:
                    result[f"{key}/{row['tokens']}"] = paired(row["milliseconds"])
    return result


def forwards(data):
    require(data["cpu_only"] and data["complete"] and data["pairs"]>=2 and data["pairs"]%2==0
            and [r["tokens"] for r in data["comparisons"]] == list(WIDTHS), "Missing forwards")
    order = [k for j in range(data["pairs"]) for k in ARMS[::(-1 if j%2 else 1)]]
    result = {}
    pooled = defaultdict(list)
    for row in data["comparisons"]:
        require([item["mode"] for item in row["samples"]] == order and
                len(row["hidden_routes_ids"]) == 1+data["steps"], "Incomplete call split or order")
        prompts, generation = defaultdict(list), defaultdict(list)
        for item in row["samples"]:
            k = item["mode"]
            require(len(item["generation"]) == data["steps"] and data["steps"]>0, "Truncated generation")
            prompts[k].append(item["prompt"])
            generation[k].append(sum(item["generation"])/data["steps"])
            pooled[k].append(generation[k][-1])
        result[str(row["tokens"])] = dict(prompt=paired(prompts), generation=paired(generation))
    return dict(widths=result, seconds_per_generation_step=paired(pooled))


def summarise(avx, forward):
    sweep, model = read(avx), read(forward)
    require(sha(avx) == model["sweep"] and all(sweep[k]==model[k] for k in
            ("policy","routes_sha256","library","threads")), "Changed sweep or forward")
    return dict(inputs=[sha(avx),sha(forward)], components_ms=projections(sweep),
                model_seconds=forwards(model), experimental=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("avx", "forward", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    require(not args.output.exists(), "Use fresh output")
    save(args.output, summarise(args.avx, args.forward))
