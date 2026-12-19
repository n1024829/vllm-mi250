"""Offline Mini four-or-seven selection using draft confidence and paired step costs."""
import argparse
from collections import Counter
from math import fsum, isfinite, prod
from pathlib import Path

from cdna2 import dspark
from cdna2.io import read, save, sha
from cdna2.models import ROOT
from scripts.dspark_pair import require
from scripts.dspark_policy import THRESHOLDS

FIXED = ("seven", "trim", "direct")
# Score the expected extra accepted tokens beyond four under the draft's own probabilities.
GRID = (0., *THRESHOLDS[1:], 1., 1.25, 1.5, 2., 2.5, 3., 3.01)


def potential(probabilities):
    require(len(probabilities) == 7 and all(type(p) in (int, float) and isfinite(p) and 0 <= p <= 1
                                           for p in probabilities), "Invalid draft probabilities")
    return sum(prod(probabilities[:n]) for n in (5, 6, 7))


def choose(confidences, threshold):
    """One graph size for all active slots. No target data or remaining response length."""
    require(len(confidences) in (1, 2) and type(threshold) in (int, float)
            and isfinite(threshold) and 0 <= threshold <= 3.01, "Invalid active slots or threshold")
    return "seven" if max(map(potential, confidences)) >= threshold else "trim"


def validate(points):
    require(points, "Empty trajectory")
    for i, point in enumerate(points):
        potential(point["confidence"])
        for key, width in (("seven", 7), ("direct", 4)):
            n = point[key]
            require(type(n) is int and 0 <= n <= min(len(points)-i, width), "Invalid match length")
        require(type(point["different"]) is bool and (point["different"] or
                point["direct"] == min(4, point["seven"])), "Inconsistent chains")


def simulate(group, policy):
    """Synchronise live slots, remove finished ones and charge each physical round once."""
    require(len(group) in (1, 2) and all(group), "Invalid group")
    offsets = [0]*len(group)
    counts = Counter()
    while True:
        active = [(i, points[offsets[i]]) for i,points in enumerate(group) if offsets[i] < len(points)]
        if not active:
            break
        mode = policy if policy in FIXED else choose([p["confidence"] for _,p in active], policy)
        counts[f"{mode}{len(active)}"] += 1
        counts["rounds"] += 1
        width = 7 if mode == "seven" else 4
        counts["target_rows"] += (width+1)*len(active)
        counts["draft_rows"] += (5 if mode == "direct" else 8)*len(active)
        for slot, point in active:
            accepted = min(width, point["direct" if mode == "direct" else "seven"])
            advance = min(accepted+1, len(group[slot])-offsets[slot])
            counts["accepted"] += accepted
            counts["emitted"] += advance
            offsets[slot] += advance
    require(offsets == list(map(len, group)), "Changed output lengths")
    return counts


def check_costs(costs):
    for n in (1, 2):
        for k in (*FIXED, "overhead"):
            v = costs.get(k+str(n))
            require(type(v) in (int,float) and isfinite(v) and (v >= 0 if k == "overhead" else v > 0),
                    "Invalid or missing step cost")
    return costs


def cost(row, costs, adaptive):
    return fsum(row[mode+str(n)]*(costs[mode+str(n)] + (costs["overhead"+str(n)] if adaptive else 0))
                for n in (1, 2) for mode in FIXED)


def evaluate(table, costs):
    """Fit without the evaluated prompt or pair. Include an always-seven control with no policy overhead."""
    check_costs(costs)
    require(len(table) > 1, "Need disjoint development folds")
    options = ("seven", "trim", *GRID)
    def select(names):
        return min(options, key=lambda opt: fsum(cost(table[k][opt], costs, opt not in FIXED) for k in names))
    chosen, total = {}, Counter()
    adaptive_cost = 0.
    for name, runs in table.items():
        winner = select([k for k in table if k != name])
        chosen[name] = winner
        total.update(runs[winner])
        adaptive_cost += cost(runs[winner], costs, winner not in FIXED)
    baseline = {m:fsum(cost(runs[m], costs, False) for runs in table.values()) for m in FIXED}
    return dict(fixed=baseline, adaptive=adaptive_cost, relative_to_seven=adaptive_cost/baseline["seven"],
                relative_to_best_fixed=adaptive_cost/min(baseline.values()), folds=chosen,
                refit_for_future_data=select(list(table)), counts=dict(total))


def development_cases(width, target):
    require(width["complete"] is True and width["cpu_only"] is True and width["schema_version"] == 1
            and width["draft"] == dspark.draft_lock("original")
            and width["target_sha256"] == sha(target) and width["site"], "Wrong or incomplete replay")
    archived = read(target)
    locked = sorted(read(ROOT / "configs/dspark-workloads.json"), key=lambda r:r["name"])
    names = [r["name"] for r in locked if not r.get("held_out")]
    require(set(width["cases"]) == set(archived["cases"]) == set(names)
            and width["inputs_sha256"] == archived["config"]["inputs_sha256"], "Wrong development split")
    cases = {}
    for name in names:
        item = width["cases"][name]
        points = item["points"]
        require(item["target"] == archived["cases"][name] and len(points) == item["target"]["tokens"]-1,
                "Changed trajectory")
        validate(points)
        for key in ("4", "7"):
            checks = item["checks"][key]
            require([c["offset"] for c in checks] == [0,len(points)//2,len(points)-1]
                    and all(c["single"] is True and c["reference"] is True and c["matches"] is True
                            for c in checks), "Failed CPU cross-check")
        cases[name] = points
    return locked, cases


def report(width, target, scenarios):
    locked, cases = development_cases(width, target)
    names = list(cases)
    pairs = [tuple(r["name"] for r in locked[i:i+2]) for i in range(0,len(locked),2)]
    groups = {"one":[(name,) for name in names], "two":[p for p in pairs if set(p) <= set(cases)]}
    points = [p for seq in cases.values() for p in seq]
    result = dict(cpu_only=True, simulated=True, hardware_measurement=False, offsets=len(points),
                  changed_chains=sum(p["different"] for p in points),
                  changed_matches=sum(p["direct"] != min(4,p["seven"]) for p in points),
                  clients={})
    for cohort, batches in groups.items():
        table = {"+".join(g):{opt:simulate([cases[name] for name in g], opt) for opt in (*FIXED,*GRID)}
                 for g in batches}
        fixed = {opt:dict(sum((runs[opt] for runs in table.values()), Counter())) for opt in FIXED}
        result["clients"][cohort] = dict(fixed=fixed, rounds={k:{m:v[m]["rounds"] for m in FIXED}
                                           for k,v in table.items()},
            scenarios={label:dict(costs=c, **evaluate(table,c)) for label,c in scenarios.items()})
    return result


def sensitivity():
    # Hypothetical sensitivity only. No claim about GPU costs or the cost of two clients.
    return {str(ratio):{mode+str(n):base*factor for n,base in ((1,1.), (2,1.5))
                        for mode,factor in (("seven",1.), ("trim",ratio), ("direct",ratio), ("overhead",0.))}
            for ratio in (1., .95, .9, .85, .8)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("width", "target", "output"):
        parser.add_argument("--"+arg, type=Path, required=True)
    parser.add_argument("--costs", type=Path, help="Named sets of round costs in one common unit")
    args = parser.parse_args()
    require(not args.output.exists(), "Choose a fresh result")
    scenarios = read(args.costs) if args.costs else sensitivity()
    require(isinstance(scenarios, dict) and scenarios, "Need named cost scenarios")
    result = report(read(args.width), args.target / "trajectories.json", scenarios)
    save(args.output, dict(result, width_sha256=sha(args.width),
                           costs_sha256=sha(args.costs) if args.costs else None))
    print(result["clients"]["one"]["fixed"])
