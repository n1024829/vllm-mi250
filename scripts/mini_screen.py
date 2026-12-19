"""Screen Mini verification widths with the bundled draft. Retest the winner from scratch.

The screening result never enters the fixed proof or the finalist statistics.
Both the guest controller and the device reconstruct decisions from evidence.
"""
import argparse
import math
import os
import random
from pathlib import Path
from statistics import median
from uuid import uuid4

from cdna2 import bench, dspark
from cdna2.io import append, digest, read, rows, save, sha
from cdna2.mini_width import width
from cdna2.models import ROOT, checkpoint_check
from cdna2.runtime import check_version, runtime
from scripts import dspark_device as device, dspark_pair as pair, mini_width_study, verifier_study
from scripts.dspark_pair import require

# A dependency-closed subset of proof-v2. Keep the actual argv and checks intact.
EARLY = ("runtime_cpu", "register", "reasoning", "witness", "gpu", "architecture",
         "trace-graph", "trace-graph-check", "model-decode-graph")
SCREEN = "mini-screen"
FINALS = {f"mini-final-r{r}-c{c}": (r, c) for r in (3, 5) for c in (1, 2)}
JOBS = {SCREEN: (3, 1), **FINALS}
ROUTES = {"mini-routes-c1": 1, "mini-routes-c2": 2}
CANDIDATES = ("trim4", "direct4")
ARMS = ("original", *CANDIDATES)
SCREEN_ORDER = (("none", 0), ("original", 0), ("trim4", 0),
                ("direct4", 0), ("original", 1))


def order(name, winner):
    if name == SCREEN:
        require(winner is None, "A screen cannot preselect the winner")
        return SCREEN_ORDER
    require(name in FINALS and winner in ARMS, "Unknown finalist")
    if winner == "original":
        return (("none", 0), ("original", 0), ("original", 1), ("none", 1))
    return (("none", 0), ("original", 0), (winner, 0), (winner, 1), ("original", 1))


def spec(name, winner):
    repeats, clients = JOBS[name]
    return dict(job=name, repeats=repeats, concurrency=clients, mode="decode-graph",
                graph_only=True, winner=winner, order=list(map(list, order(name, winner))))


def leg(plan, arm):
    require(arm == "none" or arm in ARMS, "Unexpected width")
    return ("dspark", plan) if arm == "original" else mini_width_study.leg(plan, arm)


def locks():
    return {"original": dspark.draft_lock()}


def gates(base, name, site, original):
    state = read(base / "status.json")
    require(site != "synthetic" and original == dspark.draft_lock("original"), "Invalid screen control")
    for key in EARLY:
        record = state.get(key, {})
        require(record.get("state") == "pass" and type(record.get("code")) is int and record["code"] == 0,
                "Blocked by " + key)
    early = digest({k: state[k] for k in EARLY})
    if name == SCREEN:
        # There is deliberately no graph/eager/smoke receipt in this diagnostic.
        return None, dict(early=early, reasoning=device.verify_reasoning(base, state["reasoning"]["detail"]))
    full = device.admission(base, site, original, require_v2=True)
    first = previous(base, SCREEN, state)
    require(first["build"] == site and first["controls"]["early"] == early, "Different screening gates")
    return first["selected"], dict(full, screen=state[SCREEN]["detail"]["report_sha256"])


def previous(base, name, state):
    row = state[name]
    root = base / name / "comparison"
    path = root / "result.json"
    require(row["state"] == "pass" and row["code"] == 0
            and sha(path) == row["detail"]["report_sha256"], "Earlier screen result changed")
    result = read(path)
    require(result["source"] == "device" and result["job"] == name
            and result["evidence"] == digest(pair.inventory(root))
            and result["starts"] == row["detail"]["starts"]
            and result["answers_sha256"] == row["detail"]["answers_sha256"]
            and digest(public(result)) == row["detail"]["summary_sha256"], "Earlier summary changed")
    return result


def device_plan(base, name, site, cases, version):
    require(version.split("+")[0] == runtime()["vllm"] and digest(cases) == pair.CASES_SHA, "Wrong inputs or version")
    winner, controls = gates(base, name, site, dspark.draft_lock("original"))
    shared = dict(source="device", cases=cases, cases_sha256=pair.CASES_SHA, inputs_sha256=pair.INPUT_SHA,
                  checkpoint="/model", mtp="/mtp", build=site, vllm=version, locks=locks(), controls=controls)
    if name in ROUTES:
        n = ROUTES[name]
        before = previous(base, f"mini-final-r3-c{n}", read(base / "status.json"))
        require(before["selected"] == winner and before["build"] == site and before["controls"] == controls,
                "Unmatched routing baseline")
        job = dict(variant="control", index=0, capture=True, fusion=False, table=None)
        return dict(shared, job=job, graph_only=True, mode="decode-graph", repeats=3, concurrency=n,
                    reference_sha256=before["reference_sha256"])
    return dict(shared, **spec(name, winner))


def route_summary(report, clients, reference):
    """Keep only aggregate counts. Traced engines never contribute timings."""
    routes = report["routes"]
    requested = str(8*clients)
    require(report["reference"] == reference and report["clients"] == clients and report["repeats"] == 3
            and report["proof"]["version"] == 3 and report["proof"]["requests"] == 47
            and routes["calls"].get(requested, 0) > 0 and "batches" not in report,
            "Unmatched or missing live routing evidence")
    widths = sorted(routes["calls"])
    require(all(w in ("8", "16") and int(w) <= int(requested) for w in widths)
            and set(routes["by_visit"]) == {f"{w}/{v}" for w in widths for v in range(48)},
            "Incomplete route coverage")
    return dict(starts=[digest(report["start"])], route_calls=routes["calls"],
                excluded=routes["excluded"], route_groups=routes["grouped"],
                visits_per_call=48, reference_sha256=reference)


def simulate(root, cases, name=SCREEN, winner=None, driver=None):
    from scripts import dspark_fake
    plan = dspark_fake.plan(root, "decode-graph", cases, *reversed(JOBS[name]))
    plan.update(spec(name, winner), cases_sha256=digest(cases), controls={}, locks=locks())
    return measure(root, plan, driver or dspark_fake.Fake())


def arms_summary(legs, arm):
    batches = [b for leg in legs if leg["arm"] == arm for b in leg["batches"]]
    summary = {k: median(b[k] for b in batches) for k in mini_width_study.METRICS}
    summary["peak_hbm_bytes"] = max(b["peak_hbm_bytes"] for b in batches)
    if arm != "none":
        steps = sum(b["steps"] for b in batches)
        accepted = list(map(sum, zip(*(b["positions"] for b in batches), strict=True)))
        emitted = sum(sum(b["lengths"])-len(b["lengths"]) for b in batches)
        size = width(None if arm == "original" else arm)
        summary.update(steps=steps, draft_rows=size.draft+1, target_rows=size.verify+1,
                       accepted_by_position=accepted, emitted_per_step=emitted/steps,
                       acceptance=sum(accepted)/(steps*len(accepted)))
    return summary


def choose(legs, development):
    """Select the largest median latency gain that beats both bracketing controls."""
    refs = [leg["batches"] for leg in legs if leg["arm"] == "original"]
    require(len(refs) == 2 and development, "Need two controls and development prompts")
    gain = {}
    for arm in CANDIDATES:
        trial, = [leg["batches"] for leg in legs if leg["arm"] == arm]
        gain[arm] = [median(x["total_s"]/y["total_s"] for x, y in zip(ref, trial, strict=True)
                            if y["workload"] in development) for ref in refs]
    best = max(gain, key=lambda arm: min(gain[arm]))
    return (best if min(gain[best]) > 1 else "original"), gain


def paired(legs, winner):
    control = "none" if winner == "original" else "original"
    baseline = [item for leg in legs if leg["arm"] == control for item in leg["batches"]]
    target = [item for leg in legs if leg["arm"] == winner for item in leg["batches"]]
    pairs = list(zip(baseline, target, strict=True))
    gains = [a["total_s"]/b["total_s"] for a, b in pairs]
    grouped = {}
    for (a, _), gain in zip(pairs, gains, strict=True):
        grouped.setdefault(a["workload"], []).append(gain)
    rng = random.Random(97)
    groups = list(grouped.values())
    boot = sorted(median(v for group in rng.choices(groups, k=len(groups)) for v in group)
                  for _ in range(2000))
    split = len(pairs)//2
    by_stop = {}
    for kind in ("natural", "contains_cap"):
        values = [gain for gain, (_, row) in zip(gains, pairs, strict=True)
                  if ("length" in row["stops"]) == (kind == "contains_cap")]
        by_stop[kind] = dict(batches=len(values), speedup=median(values) if values else None)
    return dict(control=control, paired_batches=len(pairs), paired_requests=sum(len(b["lengths"]) for b in target),
                paired_total_speedup=median(gains), by_order=[median(gains[:split]), median(gains[split:])],
                by_stop=by_stop, cohort_speedups=[median(group) for group in groups],
                cohort_ci95=[boot[49], boot[1949]], capped=sum(b["stops"].count("length") for b in target),
                ratios={k: median(b[k]/a[k] for a, b in pairs) for k in ("decode_tps", "throughput_tps", "ttft_s")})


def summary(name, winner, legs, development):
    result = dict(diagnostic=True, qualified=False, job=name,
                  metrics={arm: arms_summary(legs, arm) for arm in dict.fromkeys(l["arm"] for l in legs)})
    if name == SCREEN:
        selected, gains = choose(legs, development)
        return dict(result, selected=selected, development_speedups=gains)
    return dict(result, selected=winner, **paired(legs, winner))


def public(report):
    """Rebuild an allowlisted summary. Never forward task text, IDs or arbitrary dictionary keys."""
    name = report["job"]
    winner = None if name == SCREEN else report["selected"]
    expected = order(name, winner)
    repeats, n = JOBS[name]
    cases = {c["name"]: c for c in read(ROOT / "configs/dspark-workloads.json")}
    names = sorted(cases)
    groups = [names[i:i+n] for i in range(0, len(names), n)] * repeats
    legs = report["legs"]
    require(report["source"] in ("device", "synthetic") and report["qualified"] is False
            and [(leg["arm"], leg["index"]) for leg in legs] == list(expected), "Invalid screening order")
    reference = []
    for leg in legs:
        arm = leg["arm"]
        size = width(arm if arm in ("direct4", "trim4") else None)
        answers = []
        for group, row in zip(groups, leg["batches"], strict=True):
            require(row["workload"] == "+".join(group) and len(row["lengths"]) == len(row["stops"]) == n
                    and all(type(v) is int and 1 < v <= 256 for v in row["lengths"])
                    and set(row["stops"]) <= {"length", "stop"} and all(
                        type(row[k]) in (int, float) and 0 < row[k] < math.inf for k in mini_width_study.METRICS),
                    "Invalid screening measurement")
            if arm != "none":
                pos = row["positions"]
                require(type(row["steps"]) is int and row["steps"] > 0 and len(pos) == size.verify
                        and all(type(v) is int and 0 <= v <= row["steps"] for v in pos)
                        and pos == sorted(pos, reverse=True), "Invalid screening counters")
            answers.append((row["lengths"], row["stops"]))
        require(not reference or answers == reference, "Screening frames differ")
        reference = answers
    allowed = summary(name, winner, legs, {k for k, c in cases.items() if not c.get("held_out")})
    require(report["selected"] == allowed["selected"] and report["summary"] == allowed, "Wrong selection")
    return dict(allowed, source=report["source"])


def combine(reports, state, validate_best, *, source="device"):
    """Check coverage and independence without pooling different client counts."""
    names = list(JOBS) if validate_best else [SCREEN]
    require(set(reports) == set(names) and source in ("device", "synthetic"), "Incomplete screening matrix")
    winner = reports[SCREEN]["selected"]
    starts, answers = set(), set()
    for name in names:
        row = state[name]
        detail = row["detail"]
        data = reports[name]
        count = len(order(name, None if name == SCREEN else winner))
        require(data["job"] == name and data["source"] == source and data["qualified"] is False
                and data["diagnostic"] is True and data["selected"] == winner
                and row["state"] == "pass" and row["code"] == 0 and digest(data) == detail["summary_sha256"]
                and len(detail["starts"]) == len(set(detail["starts"])) == count
                and starts.isdisjoint(detail["starts"]), "Mixed screen results")
        starts.update(detail["starts"])
        answers.add(detail["answers_sha256"])
        if name in FINALS:
            repeats, clients = FINALS[name]
            require(data["control"] == ("none" if winner == "original" else "original")
                    and data["paired_batches"] == 24*repeats//clients
                    and data["paired_requests"] == 24*repeats, "Incomplete paired measurements")
    require(len(answers) == 1, "Different answers across jobs")
    return dict(source=source, diagnostic=True, qualified=False, selected=winner, starts=len(starts),
                validation_complete=validate_best, reports=reports)


def measure(root, plan, driver=None):
    """Run or replay every raw engine, including warmups and recovery, before ranking."""
    name, winner = plan["job"], plan["winner"]
    require(plan["source"] in ("synthetic", "device")
            and all(plan[k] == v for k, v in spec(name, winner).items())
            and plan["locks"] == locks() and plan["cases_sha256"] == digest(plan["cases"])
            and not ({"dspark_variant", "width_arm", "paths", "probe"} & plan.keys()), "Changed screen plan")
    if plan["source"] == "device":
        required = {"early", "reasoning"} if name == SCREEN else {"status", "reasoning", "smoke", "eager", "graph", "screen"}
        require(plan["checkpoint"] == "/model" and plan["mtp"] == "/mtp"
                and plan["build"] != "synthetic" and set(plan["controls"]) == required
                and plan["vllm"].split("+")[0] == runtime()["vllm"], "Missing device controls")
    if driver:
        require(driver.source == plan["source"], "Wrong driver")
        root.mkdir(parents=True)
        save(root / "plan.json", plan)
    require(read(root / "plan.json") == plan, "Screen plan changed")
    groups = pair.cohorts(plan)
    legs, starts = [], []
    reference = None
    for arm, index in order(name, winner):
        method, cfg = leg(plan, arm)
        out = root / arm / f"{method}-{index}"
        if driver:
            out.mkdir(parents=True)
            expected = uuid4().hex
            pair.run_engine(out, cfg, driver, groups, method, index, expected)
            require(read(out / "dispatch.json")["start_id"] == expected, "Wrong engine start")
            append(root / "order.jsonl", [arm, index, expected])
        start = read(out / "dispatch.json")["start_id"]
        require(isinstance(start, str) and start and start not in starts, "Reused screen engine")
        starts.append(start)
        require(not (out / "draft-checkpoint.json").exists(), "Unexpected draft override")
        observed, data, proof = pair.inspect_engine(root / arm, cfg, method, index, start, groups,
                                                    record_graph=bool(driver))
        require(reference is None or observed == reference, "Recovery, greedy IDs or stops changed")
        reference = observed
        if method == "dspark":
            require(proof["version"] == 3 and proof["requests"] == 11+sum(map(len, groups[3:])),
                    "Incomplete native evidence")
            size = width(cfg.get("width_arm"))
            calls = [c for c in rows(out / "draft-calls.jsonl")
                     if c["phase"].startswith("measured-") and not c["has_prefill"] and c["draft_tokens"]]
            require(calls and all(c["width"] == (size.verify+1)*c["num_reqs"]
                    and c["draft_tokens"] == size.verify*c["num_reqs"]
                    and c["query_width"] == size.draft+1 for c in calls), "Wrong measured target geometry")
        batches = []
        for group, lengths, frames, metrics, counters in data:
            entry = dict(metrics, workload="+".join(group), lengths=lengths, stops=[v["finish"] for v in frames])
            if method == "dspark":
                entry.update(steps=counters["steps"], positions=[counters[f"pos{i}"] for i in range(size.verify)])
            batches.append(entry)
        legs.append(dict(arm=arm, index=index, batches=batches, proof=proof))
    require(rows(root / "order.jsonl") == [x+[s] for x, s in zip(plan["order"], starts, strict=True)],
            "Changed start order")
    answers = {k: v for group, batch in zip(groups, reference[1], strict=True)
               for k, v in zip(group, batch, strict=True)}
    dev = {k for k, c in plan["cases"].items() if not c["held_out"]}
    result = summary(name, winner, legs, dev)
    report = dict(job=name, source=plan["source"], build=plan["build"], qualified=False,
                  selected=result["selected"], summary=result, legs=legs, controls=plan["controls"],
                  reference_sha256=digest(reference),
                  starts=list(map(digest, starts)), answers_sha256=digest(answers), evidence=digest(pair.inventory(root)))
    if driver:
        save(root / "result.json", report)
    require(report == read(root / "result.json"), "Screen evidence changed")
    return report


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--job", choices=(*JOBS, *ROUTES), required=True)
    cli.add_argument("--execute", action="store_true")
    args = cli.parse_args()
    if not args.execute:
        print(dict(execute=False, job=args.job, settings=JOBS.get(args.job, (3, ROUTES.get(args.job)))))
        return
    inputs = Path("/native-inputs.json")
    require(sha(inputs) == pair.INPUT_SHA and not checkpoint_check(Path("/model"), hash_weights=True)
            and not any(k in os.environ for k in ("CDNA2_DSPARK_FUSION", "CDNA2_MINI_RESPONSE_POLICY",
                                                    "CDNA2_DSPARK_VARIANT", "CDNA2_MINI_WIDTH",
                                                    "INKLING2_INTUIT_CHECKPOINT")),
            "Screen requires locked inputs and an unmodified launch")
    require(dspark.verify_draft(Path("/mtp")) == dspark.draft_lock(), "Wrong draft")
    plan = device_plan(Path("/results"), args.job, bench.build_identity()["build_sha256"], read(inputs),
                       check_version())
    root = Path("/native/comparison")
    if args.job in ROUTES:
        verifier_study.execute(root, plan, device.Device())
        route_summary(verifier_study.verify(root), ROUTES[args.job], plan["reference_sha256"])
    else:
        measure(root, plan, device.Device())


if __name__ == "__main__":
    main()
