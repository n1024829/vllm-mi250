"""Summarise historical distributions and construct deterministic, anonymous fixtures."""
import argparse
from pathlib import Path

from cdna2.io import read, save, sha
from cdna2.linear_timing import launches, shapes
from cdna2.verifier import PATTERNS, SEED, histogram, routes
from scripts.mini_fixtures import COUNT, FIXTURES, fixtures, representative
from scripts.dspark_pair import require
from scripts.verifier_select import MIN_GAIN, MIN_WINS, linear, name, stats, table_key, validate


def sensitivity(rows):
    """Summarise independently of selector inputs. Never emit a dispatch table."""
    from cdna2.verifier import expert_arms
    result = {}
    expected = {pattern: ids for w in (8,16) for fmt in ("nvfp4","mxfp8")
                for pattern, ids in representative(w, fmt)}
    for row in rows:
        pattern = row["pattern"]
        require(pattern in expected, "Unknown or duplicate fixture")
        ids = expected.pop(pattern)
        group = pattern.rsplit("/", 1)[0]
        require(group.endswith("/"+row["format"]) and
                all(row[k] == v for k,v in histogram(ids).items()), "Changed fixture")
        result.setdefault(group, []).append(stats(row, "ms", expert_arms(row["format"]=="nvfp4"), "control"))
    require(not expected, "Incomplete sensitivity set")
    return {key: {arm:sum(v[arm]["time"] for v in values)/COUNT
                  for arm in sorted(set.intersection(*(set(v) for v in values)))}
            for key, values in result.items()}


def projection_review(pairs, width, budget):
    """Recompute win counts for verified raw receipts. No promotion from summary medians."""
    from cdna2.linear_rotation import compare
    for row in pairs:
        require(compare(row["reuse"], row["rotated"], budget) == row["comparison"],
                "Changed rotation evidence")
    reports = [linear([row[k] for row in pairs], width)[1] for k in ("reuse", "rotated")]
    prior = read(FIXTURES)["shortlist"]["linear"]
    result = {}
    for row, key in zip(pairs, reports[0], strict=True):
        best = row["comparison"]["rotation_best"]
        evidence = [r[key]["timings_us"][best] for r in reports]
        wins = [e["wins"] for e in evidence]
        stable = (key in prior and name(prior[key]) == best and not row["comparison"]["changed"]
                  and all(r[key]["choice"] == best for r in reports) and min(wins) >= MIN_WINS)
        result[key] = dict(wins=wins, best=best, eligible=stable)
    return result


def metrics(counts, visits, width):
    require(sum(i*c for i, c in enumerate(counts, 1)) == visits*width*8, "Lost assignments")
    return dict(active=sum(counts)/visits, sparse=(counts[0]+2*counts[1])/(visits*width*8),
                per_visit=[c/visits for c in counts])


def reconstruct(summary):
    original = {}
    report = {}
    for client, widths in ((1, (8,)), (2, (8, 16))):
        capture = summary["routes"][f"mini-routes-c{client}"]
        for width in widths:
            ref = {p: histogram(routes(width, p))["experts_by_rows"] for p in PATTERNS}
            for fmt, layers in (("nvfp4", 44), ("mxfp8", 4)):
                key = f"{client}/{width}/{fmt}"
                group = capture["route_groups"][f"{width}/{fmt}"]
                visits = capture["route_calls"][str(width)] * layers
                mix = group["closest"]
                require(set(mix) == set(PATTERNS) and sum(mix.values()) == visits, "Bad visit counts")
                before = [sum(mix[p]*ref[p][i] for p in PATTERNS) for i in range(16)]
                observed = group["experts_by_rows"]
                original[key] = dict(counts=observed, visits=visits)
                generated = [histogram(x)["experts_by_rows"] for x in fixtures(width, observed, visits)]
                after = list(map(sum, zip(*generated, strict=True)))
                row = report[key] = dict(visits=visits, observed=metrics(observed, visits, width))
                for label, hist, n in (("before", before, visits), ("after", after, COUNT)):
                    m = row[label] = metrics(hist, n, width)
                    m["histogram_l1"] = sum(abs(a-b) for a, b in zip(
                        m["per_visit"], row["observed"]["per_visit"], strict=True))
    return original, report


def shortlist(summary):
    result = {}
    for width in (8, 16):
        rows = summary[f"rotate-{width}"]["measurements"]
        for row, (s, n, k, _) in zip(rows, shapes(), strict=True):
            require((row["streams"], row["n"], row["k"]) == (s, n, k)
                    and row["changed"] is (row["rotation_best"] != row["reuse_best"]), "Bad shape or winner")
            if (n, k) == (4608, 64) or row["changed"]:
                continue
            if all(0 < row[f] <= 1-MIN_GAIN for f in ("rotated_ratio", "rotated_choice_reuse_ratio")):
                options = {name(v): list(v) for v in launches(s, n)}
                result[table_key(width, s, n, k)] = options[row["rotation_best"]]
    return validate(dict(linear=result, expert={}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    src = args.history/"summary.json"
    proj = args.history/"b0/projection-summary.json"
    data = read(src)
    require(not args.output.exists() and read(proj) == data["projection_summary"], "Stale summary or output")
    groups, stats = reconstruct(data)
    table = shortlist(read(proj))
    require(read(FIXTURES) == dict(inputs=[sha(src), sha(proj)], observed=groups, shortlist=table),
            "Fixture input hashes or results changed")
    save(args.output, dict(inputs=[sha(src), sha(proj)], seed=SEED, count=COUNT, observed=groups,
                           metrics=stats, shortlist=table, execution_authorized=False))
    for k, row in stats.items():
        print(k, *[tuple(round(x[f], 4) for f in ("active", "sparse", "histogram_l1") if f in x)
                   for x in (row["observed"], row["before"], row["after"])])
    print(len(table["linear"]), "historical candidates")


if __name__ == "__main__":
    main()
