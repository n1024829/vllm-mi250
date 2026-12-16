"""Select opt-in TP1 target launches from complete component and routing receipts."""
import math
from pathlib import Path
from statistics import median

from cdna2.io import digest, read, rows, sha
from cdna2.linear_timing import launches, shapes
from cdna2.models import MINI, models
from cdna2.runtime import runtime
from cdna2.verifier import PATTERNS, SEED, expert_arms, histogram, routes
from scripts.dspark_pair import require

# Component screening only. The application experiment decides whether to retain a change.
MIN_GAIN = 0.03
MIN_WINS = 10
MAX_REGRESSION = 0.03


def table_key(tokens, streams, n, k):
    return f"{tokens}/{streams}/{n}/{k}"


def name(params):
    return "-".join(map(str, params))


def validate(table):
    require(set(table) == {"linear", "expert"}, "Unexpected dispatch table")
    allowed = {table_key(t, s, n, k): list(launches(s, n))[1:]
               for t in (8, 16) for s, n, k, _ in shapes()}
    for key, value in table["linear"].items():
        require(key in allowed and type(value) is list and len(value) == 3
                and [type(x) for x in value] == [int, int, bool] and tuple(value) in allowed[key],
                "Unsupported BF16 dispatch")
    expert = {f"{t}/{fmt}": expert_arms(fmt == "nvfp4")[1:]
              for fmt in ("nvfp4", "mxfp8") for t in (8, 16)}
    for key, arm in table["expert"].items():
        require(key in expert and arm in expert[key], "Unsupported expert dispatch")
    return table


def stats(row, unit, expected, control):
    samples, medians = row["samples_" + unit], row["median_" + unit]
    rejected = row.get("rejected", {})
    require(control in samples and not samples.keys() & rejected.keys()
            and all(type(n) is int and n > 0 for n in rejected.values())
            and samples.keys() | rejected.keys() == set(expected) and samples.keys() == medians.keys(),
            "Missing or unexpected launches")
    result = {}
    for key, data in samples.items():
        require(len(data) == 15 and all(type(v) in (int, float) and math.isfinite(v) and v > 0 for v in data)
                and median(data) == medians[key], "Invalid or incomplete timing samples")
        result[key] = dict(time=medians[key], wins=sum(a < b for a, b in zip(data, samples[control], strict=True)))
    return result


def linear(rows_in, tokens):
    table, report = {}, {}
    for row, (s, n, k, fp32) in zip(rows_in, shapes(), strict=True):
        key = table_key(tokens, s, n, k)
        options = {name(p): list(p) for p in launches(s, n)}
        base = next(iter(options))
        require((row["tokens"], row["streams"], row["n"], row["k"]) == (tokens, s, n, k)
                and row["dtype"] == ("torch.float32" if fp32 else "torch.bfloat16")
                and row["control"] == base, "Wrong linear geometry or control")
        timings = stats(row, "us", options, base)
        eligible = [p for p, d in timings.items() if d["wins"] >= MIN_WINS
                    and d["time"] <= (1 - MIN_GAIN) * timings[base]["time"]]
        best = min(eligible, key=lambda p: timings[p]["time"], default=base)
        report[key] = dict(control=base, choice=best, rejected=row["rejected"], timings_us=timings)
        if best != base:
            table[key] = options[best]
    return table, report


def experts(data, route_reports):
    table, report, groups = {}, {}, {}
    for row in data:
        tokens, fmt, pattern = row["tokens"], row["format"], row["pattern"]
        key = f"{tokens}/{fmt}"
        group = groups.setdefault(key, {})
        require(fmt in ("nvfp4", "mxfp8") and pattern not in group
                and all(row[k] == v for k, v in histogram(routes(tokens, pattern)).items()),
                "Unexpected or duplicate expert sample")
        group[pattern] = stats(row, "ms", expert_arms(fmt == "nvfp4"), "control")
    require(set(groups) == {f"{w}/{f}" for w in (8, 16) for f in ("nvfp4", "mxfp8")},
            "Missing expert dimensions")
    for key, group in groups.items():
        require(set(group) == set(PATTERNS), "Missing route distribution")
        weights = {p: sum(r["grouped"].get(key, {}).get("closest", {}).get(p, 0)
                          for r in route_reports) for p in PATTERNS}
        require(all(type(w) is int and w >= 0 for w in weights.values()) and sum(weights.values()) > 0,
                "Missing live routing distribution")
        arms = {}
        common = set.intersection(*(set(options) for options in group.values()))
        for arm in sorted(common):
            time = sum(group[p][arm]["time"] * w for p, w in weights.items()) / sum(weights.values())
            wins = sum(group[p][arm]["wins"] * w for p, w in weights.items()) / sum(weights.values())
            worst = max(g[arm]["time"] / g["control"]["time"] for g in group.values())
            arms[arm] = dict(weighted_ms=time, wins=wins, worst_ratio=worst)
        eligible = [a for a, d in arms.items() if d["wins"] >= MIN_WINS
                    and d["worst_ratio"] <= 1 + MAX_REGRESSION
                    and d["weighted_ms"] <= (1 - MIN_GAIN) * arms["control"]["weighted_ms"]]
        choice = min(eligible, key=lambda a: arms[a]["weighted_ms"], default="control")
        report[key] = dict(choice=choice, arms=arms, proxy_counts=weights,
                           rejected=sorted(set(expert_arms(key.endswith("/nvfp4"))) - common))
        if choice != "control":
            table[key] = choice
    return table, report


def select(root, build, captures, *, synthetic=False):
    require(synthetic == (build == "synthetic") and len(captures) == 2, "Unbound selection")
    plan = dict(expert={}, linear={})
    report = dict(source="synthetic" if synthetic else "device", build=build, inputs={},
                  thresholds=dict(min_gain=MIN_GAIN, min_wins=MIN_WINS, max_expert_regression=MAX_REGRESSION),
                  captures=digest(captures), linear={})
    for clients, capture in enumerate(captures, 1):
        require(capture["source"] == report["source"] and capture["build"] == build
                and capture["clients"] == clients and capture["routes"]["calls"].get(str(8 * clients), 0) > 0,
                "Mismatched routing run")
    hardware = None
    for tokens in (0, 8, 16):
        key = f"linear-{tokens}" if tokens else "expert"
        folder = root / key
        config, complete = read(folder / "config.json"), read(folder / "complete.json")
        values = rows(folder / "components.jsonl")
        require(config["build_sha256"] == build and complete["cases"] == len(values)
                and complete["config"] == sha(folder / "config.json")
                and complete["data"] == sha(folder / "components.jsonl")
                and config["vllm"].split("+")[0] == runtime()["vllm"]
                and config["seed"] == (20261212 if tokens else SEED), "Invalid or stale component results")
        device, = config["devices"]
        require("MI210" in device["name"] and device["arch"] == "gfx90a" and device["supported"] is True
                and ("synthetic" in device["name"]) is synthetic, "Wrong benchmark device")
        identity = (device, config["vllm"])
        require(hardware is None or hardware == identity, "Device changed")
        hardware = identity
        report["inputs"][key] = digest(complete)
        if tokens:
            require(config["tokens"] == tokens, "Wrong target width")
            choices, evidence = linear(values, tokens)
            plan["linear"].update(choices)
            report["linear"].update(evidence)
        else:
            require(complete["checkpoint_verified"] is True and config["revision"] == models()[MINI]["revision"]
                    and config["source"] == sha(folder / "verifier_projections.py"), "Wrong expert inputs")
            if not synthetic:
                from cdna2 import verifier
                require(config["planner"] == sha(Path(verifier.__file__).with_name("verifier_ops.py")),
                        "Planner differs from measured source")
            plan["expert"], report["expert"] = experts(values, [c["routes"] for c in captures])
    return dict(report, table=validate(plan))
