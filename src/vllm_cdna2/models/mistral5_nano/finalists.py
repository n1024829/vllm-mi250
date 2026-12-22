"""Frozen M2.20 trial design and paired statistics. No runtime imports."""

from math import ceil, isfinite
from pathlib import Path
from statistics import median

from vllm_cdna2.io import digest, sha
from vllm_cdna2.models.mistral5_nano.nano_full import require

# Canonical digest of the verified 24-plan report from e267bb1, including the
# compiler, pass/rejection table, original control and both independent rankings.
SCREEN = "294ecd351f4067440d66961d4582cb6aca0f1a0ed5aee30630058acd5394acd2"
OPS = ("gdp", "score", "mix", "w1", "w2")
CASES = {f"c{n}-{w}": (n, w) for n in (1, 4) for w in (512, 2048)}
ORDERS = {"AB": ("control", "candidate"), "BA": ("candidate", "control")}
TRIALS = 21
WARMUPS = 3


def schedule(report):
    require(digest(report) == SCREEN, "Expected the verified M2.20 report for 24 finalists")
    root = Path(__file__).resolve().parents[2]
    for source, expected in report["sources"].items():
        # Search tooling lives on the independent M2.20 branch.
        if Path(source).stem not in {"kernel_search", "search_compile", "search_oracle"}:
            require(sha(root / source) == expected, f"Screened source changed: {source}")
    return design(report)


def design(report):
    def settings(keys):
        return {op: report["parameters"][key] for op, key in zip(OPS, keys, strict=True)}

    plans, order = {}, {}
    for tag in ("c1", "c4"):
        entries = report["rankings"][tag]["finalists"]
        ids = []
        for entry in entries:
            keys = entry["plan"]
            name = "/".join(keys)
            item = dict(settings=settings(keys), nominated_by=entry["nominated_by"], ranks={})
            record = plans.setdefault(name, item)
            require(record["nominated_by"] == entry["nominated_by"], "Conflicting nominations")
            record["ranks"][tag] = entry["rank"]
            ids.append(name)
        require(len(ids) == len(set(ids)) == len(plans) == 24, "Incomplete finalist set")
        order[tag] = ids
    return dict(control=settings(report["control"]), plans=plans, order=order)


def stats(values):
    require(
        len(values) == TRIALS and all(type(x) in (float, int) and isfinite(x) and x > 0 for x in values),
        "Incomplete or invalid samples",
    )
    mid = median(values)
    return dict(
        median=mid,
        mad=median(abs(x - mid) for x in values),
        minimum=min(values),
        maximum=max(values),
        p95=sorted(values)[ceil(0.95 * len(values)) - 1],
    )


def paired(samples, rows):
    """Keep paired speedups and the latency distribution for each arm."""
    require(set(samples) == {"control", "candidate"}, "Missing arm")
    result = {}
    for arm, values in samples.items():
        result[arm] = dict(
            batch_ms=stats(values),
            component_rows_per_second=stats([1000 * rows / t for t in values]),
            raw_ms=values,
        )
    ratios = [a / b for a, b in zip(samples["control"], samples["candidate"], strict=True)]
    gain = stats(ratios)
    a, b = (result[k]["batch_ms"] for k in ("control", "candidate"))
    result.update(
        paired_speedup=gain,
        clears_noise_and_tail=gain["median"] - 1 > gain["mad"] and b["p95"] <= a["p95"],
    )
    return result


def comparison(control, candidate, rows):
    arms = {"control": control, "candidate": candidate}
    samples = {order: {key: [] for key in arms} for order in ORDERS}
    for _ in range(WARMUPS):
        for arm in arms.values():
            arm.warm()
    # Interleave the two orders so one order cannot own the cold half of a job.
    for _ in range(TRIALS):
        for order, sequence in ORDERS.items():
            for key in sequence:
                elapsed = arms[key].measure_ms()
                require(isfinite(elapsed) and elapsed > 0, "Invalid timing")
                samples[order][key].append(elapsed)
    for arm in arms.values():
        arm.check()
    return {order: paired(values, rows) for order, values in samples.items()}


def qualify(plan, fixtures, record):
    """Gate the entire matrix before the first timed launch."""
    require(set(fixtures) == CASES.keys(), "Incomplete fixture matrix")
    bound = {}
    for case, fixture in fixtures.items():
        rows, width = CASES[case]
        require((fixture.rows, fixture.width) == (rows, width), "Wrong baseline case")

        def checked(name, settings):
            try:
                arm = fixture.bind(settings)
                arm.check()
            except Exception as error:
                record(dict(phase="parity_failed", case=case, plan=name, error=str(error)))
                raise
            record(dict(phase="parity", case=case, plan=name))
            return arm

        control = checked("control", plan["control"])
        candidates = {}
        for name in plan["order"][f"c{rows}"]:
            candidates[name] = checked(name, plan["plans"][name]["settings"])
        bound[case] = control, candidates

    results = {}
    for case, (control, candidates) in bound.items():
        results[case] = {}
        for name, arm in candidates.items():
            try:
                orders = comparison(control, arm, CASES[case][0])
            except Exception as error:
                record(dict(phase="timing_failed", case=case, plan=name, error=str(error)))
                raise
            results[case][name] = orders
            record(dict(phase="timing", case=case, plan=name, orders=orders))
    return dict(cases=results, rankings=summarise(results))


def summarise(results):
    rankings = {}
    for rows in (1, 4):
        tag = f"c{rows}"
        cases = [case for case, (n, _) in CASES.items() if n == rows]
        summary = []
        for name in results[cases[0]]:
            runs = [results[case][name][order] for case in cases for order in ORDERS]
            summary.append(
                dict(
                    plan=name,
                    worst_median_speedup=min(run["paired_speedup"]["median"] for run in runs),
                    advance=all(run["clears_noise_and_tail"] for run in runs),
                )
            )
        rankings[tag] = sorted(summary, key=lambda x: (not x["advance"], -x["worst_median_speedup"]))
    return rankings
