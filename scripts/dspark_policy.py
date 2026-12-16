"""Offline, target-preserving DSpark policy comparisons on matched trajectories."""
import argparse
from collections import Counter, defaultdict
from math import isfinite, prod
from pathlib import Path

from cdna2 import dspark
from cdna2.io import read, save, sha
from cdna2.models import ROOT
from scripts.dspark_pair import require
from scripts.mi210.native import inputs

THRESHOLDS = (0, .01, .025, .05, .075, .1, .15, .2, .25, .3, .4, .5, .6, .7, .8, .9)
SPLITS = ((6, 1), (5, 2), (4, 3), (7, 1), (7, 7))


def schedule(point, policy):
    """Only quantities known to the draft model may affect the submitted tree."""
    scheme, value = policy
    if scheme == "fixed":
        return value, 0
    if scheme == "fork":
        return value
    if scheme == "conditional":
        return (5, 2) if point["second_probability"] >= value else (7, 0)
    if scheme == "replace_last":
        # Expected matched tokens from the extra root versus the seventh primary node.
        return (6, 1) if point["second_probability"] > prod(point["confidence"]) else (7, 0)
    if scheme in ("adaptive", "four_or_seven"):
        survive = 1.0
        for j, p in enumerate(point["confidence"]):
            survive *= p
            if survive < value:
                if scheme == "adaptive":
                    return max(j, 1), 0
                return (4, 0) if j < 5 else (7, 0)
        return 7, 0
    raise ValueError("Unknown policy")


def replay(points, policy):
    """Verify one path and advance by its matched prefix and at most one more target token."""
    pos = 0
    counts = Counter(steps=0, proposals=0, accepted=0, emitted=0, alternate_steps=0,
                     alternate_matches=0, first_rejects=0, forks=0, bonus_or_correction=0)
    widths = Counter()
    positions = []
    while pos < len(points):
        item = points[pos]
        a, b = schedule(item, policy)
        require(1 <= a <= 7 and 0 <= b <= 7, "Invalid widths")
        primary = min(a, item["main"])
        secondary = min(b, item["alternate"])
        accepted = max(primary, secondary)
        remaining = len(points)-pos
        require(not (primary and secondary) and 0 <= accepted <= remaining, "Impossible branch")
        emitted = min(remaining, accepted+1)
        counts.update(steps=1, proposals=a+b, accepted=accepted, emitted=emitted,
                      alternate_steps=int(secondary > 0), alternate_matches=secondary,
                      first_rejects=int(accepted == 0), forks=int(b > 0),
                      bonus_or_correction=emitted-accepted)
        widths[f"{a}+{b}"] += 1
        positions.append(pos)
        pos += emitted
    require(counts["emitted"] == len(points) and counts["accepted"]+counts["bonus_or_correction"] == len(points),
            "Output length changed")
    counts["rows"] = counts["steps"]+counts["proposals"]
    return counts, widths, positions


def aggregate(rows):
    total, widths = Counter(), Counter()
    for counts, hist, _ in rows:
        total.update(counts)
        widths.update(hist)
    return dict(**total, widths=dict(widths), acceptance=total["accepted"]/total["proposals"],
                first_rejection=total["first_rejects"]/total["steps"],
                emitted_per_step=total["emitted"]/total["steps"],
                rows_per_token=total["rows"]/total["emitted"])


def cost(row, fraction):
    # One width-eight step costs one unit. The fraction dependent on row count is hypothetical.
    return row["steps"]*(1-fraction) + fraction*row["rows"]/8


def compare(row, baseline):
    saved = baseline["rows"] - row["rows"]
    delta = row["steps"] - baseline["steps"]
    threshold = delta / (delta+saved/8) if delta >= 0 and saved > 0 else None
    return dict(row, step_change=delta, row_change=-saved,
                extra_step_cost_budget=baseline["steps"]/row["steps"]-1,
                break_even_row_fraction=threshold)


def cross_validate(table, options, fraction):
    """Choose a setting on nine other prompts. Each trial is replayed from its own start."""
    chosen, rows = {}, []
    for name in sorted(table):
        def loss(opt):
            return sum(cost(results[opt][0], fraction) for n, results in table.items() if n != name)
        winner = min(options, key=loss)
        chosen[name] = winner[1]
        rows.append(table[name][winner])
    return dict(aggregate(rows), chosen=chosen)


def stats(points):
    n = len(points)
    complete = [p for p, remaining in points if remaining >= 7]
    top = sum(p["first_rank"] == 1 for p, _ in points)
    second = sum(p["first_rank"] == 2 for p, _ in points)
    correct = [p["confidence"][0] for p, _ in points if p["first_rank"] == 1]
    errors = [p["confidence"][0] for p, _ in points if p["first_rank"] != 1]
    # Tie-aware AUC. No independence assumption or inference from overlapping windows.
    auc = (sum((x > y) + 0.5*(x == y) for x in correct for y in errors)/(len(correct)*len(errors))
           if errors and correct else None)
    return dict(prefixes=n, top1=top, runner_up=second, top2=top+second, top1_rate=top/n,
                first_confidence_auc=auc,
                top2_rate=(top+second)/n, full_windows=len(complete),
                seven_token_matches=sum(p["main"] for p in complete),
                seven_token_rate=sum(p["main"] for p in complete)/(7*len(complete)) if complete else None,
                mean_confidence=sum(p["confidence"][0] for p, _ in points)/n)


def diagnostic(cases, baseline):
    buckets = defaultdict(list)
    depth = [Counter() for _ in range(7)]
    for name, case in cases.items():
        points = case["points"]
        early = case["target"]["saved_prefix_tokens"]-1
        reached = set(baseline[name][2])
        for idx, point in enumerate(points):
            remaining = len(points)-idx
            confidence = point["confidence"][0]
            keys = ["all", "phase/"+point["phase"], "early" if idx < early else "later",
                    "confidence/"+str(min(4, int(confidence*5)))]
            if idx in reached:
                keys.append("baseline")
                keys.append("baseline_phase/"+point["phase"])
            for key in keys:
                buckets[key].append((point, remaining))
            if idx < early:
                buckets["within_early_window"].append((point, min(early-idx, remaining)))
            for j in range(min(remaining, 7)):
                depth[j].update(known=1, kept=int(point["main"] > j),
                                reached=int(point["main"] >= j))
    return dict(groups={k:stats(v) for k,v in buckets.items()},
                by_position=[dict(d, conditional=d["kept"]/d["reached"] if d["reached"] else None)
                             for d in depth])


def analyse(cases):
    base = ("fixed", 7)
    fixed = [("fixed", n) for n in range(7, 0, -1)]
    forks = [("fork", split) for split in SPLITS]
    methods = ("adaptive", "four_or_seven", "conditional")
    grids = {key: [(key, t) for t in THRESHOLDS] for key in methods}
    replace = ("replace_last", None)
    options = fixed + forks + [replace] + [item for grid in grids.values() for item in grid]
    table = {name:{p:replay(case["points"], p) for p in options} for name,case in cases.items()}
    baseline = {name:row[base] for name,row in table.items()}
    control = aggregate(baseline.values())

    def evaluate(option):
        return compare(aggregate(row[option] for row in table.values()), control)

    cv = {}
    for fraction in (0, .1, .25, .5):
        values = {"fixed":fixed, "adaptive":grids["adaptive"], "four_or_seven":grids["four_or_seven"]}
        if fraction == 0:
            values["conditional"] = grids["conditional"]
        entries = {}
        for key, grid in values.items():
            val = cross_validate(table, grid, fraction)
            entries[key] = dict(compare(val, control), relative_cost=cost(val, fraction)/cost(control, fraction))
        cv[str(fraction)] = entries
    prompts = {}
    for name, trials in table.items():
        row = cases[name]
        decision = cv["0.25"]["adaptive"]["chosen"][name]
        prompts[name] = dict(tokens=row["target"]["tokens"], finish=row["target"]["finish"],
                             reasoning_tokens=row["frame"]["reasoning"], calls=row["frame"]["calls"],
                             baseline=aggregate([trials[base]]),
                             replace_last=aggregate([trials[replace]]),
                             fork_steps={f"{a}+{b}": trials["fork", (a,b)][0]["steps"] for a,b in SPLITS},
                             adaptive=aggregate([trials["adaptive", decision]]))
    return dict(baseline=control, diagnostic=diagnostic(cases, baseline), prompts=prompts,
                replace_last=evaluate(replace),
                fixed={str(w):evaluate(("fixed", w)) for _, w in fixed},
                forks={f"{a}+{b}":evaluate(("fork", (a,b))) for a,b in SPLITS},
                sweeps={key:{str(t):evaluate((key, t)) for _, t in grids[key]} for key in methods},
                leave_one_prompt_out=cv)


def validate(points):
    vocab = dspark.profile()["vocab_size"]
    for i, point in enumerate(points):
        rank, a, b = (point[k] for k in ("first_rank", "main", "alternate"))
        probs = point["confidence"]
        require(all(type(v) is int for v in (rank, a, b)) and 1 <= rank <= vocab
                and 0 <= a <= min(len(points)-i, 7) and 0 <= b <= min(len(points)-i, 7)
                and (a > 0) == (rank == 1) and (b > 0) == (rank == 2), "Invalid fork evidence")
        require(len(probs) == 7 and all(isfinite(v) and 0 <= v <= 1 for v in probs)
                and 0 <= point["second_probability"] <= probs[0]
                and point["phase"] in ("reasoning", "answer", "tool", "control"), "Invalid confidence")


def report(native, target, scored):
    cases = inputs(native, ROOT / "configs/dspark-workloads.json")
    names = {k for k,v in cases.items() if not v["held_out"]}
    manifest = read(target/"trajectories.json")
    require(set(manifest["cases"]) == names and manifest["config"]["inputs_sha256"] == sha(native),
            "Incomplete trajectories")
    output = dict(cpu_only=True, simulated_policies=True, workloads=len(names),
                  output_tokens=sum(t["tokens"] for t in manifest["cases"].values()),
                  target_sha256=sha(target/"trajectories.json"), variants={})
    previous = None
    for variant in ("original", "intuit"):
        path = scored/(variant+".json")
        data = read(path)
        require(data["lock"] == dspark.draft_lock(variant) and data["variant"] == variant
                and set(data["cases"]) == names and data["config"]["target"] == manifest["config"]
                and data["config"]["inputs_sha256"] == sha(native), "Unexpected draft or trajectory set")
        for name, row in data["cases"].items():
            t = row["target"]
            require(t == manifest["cases"][name] and t["features_sha256"] == sha(target/(name+".safetensors"))
                    and len(row["points"]) == t["tokens"]-1 and 1 < t["tokens"] <= cases[name]["max_tokens"]
                    and len(row["checks"]) == 3 and all(c["same_first"] and c["same_matches"] for c in row["checks"]),
                    "Different target or batched scoring discrepancy")
            validate(row["points"])
            if previous is not None:
                other = previous["cases"][name]
                require(previous["config"] == data["config"] and row["frame"] == other["frame"]
                        and all(p["phase"] == q["phase"] for p,q in zip(row["points"], other["points"], strict=True)),
                        "Unpaired drafts")
        output["variants"][variant] = dict(sha256=sha(path), lock=data["lock"], **analyse(data["cases"]))
        previous = data
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("native", "target", "scored", "output"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args()
    summary = report(args.native, args.target, args.scored)
    save(args.output, summary)
    for key, val in summary["variants"].items():
        print(key, val["baseline"])
