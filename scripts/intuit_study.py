"""Compare two pinned Mini drafters against the same ordinary greedy answers."""

import argparse
import json
import math
import os
import random
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from statistics import median
from uuid import uuid4

from cdna2 import bench, dspark
from cdna2.io import append, digest, read, rows, save, sha
from cdna2.models import ROOT, checkpoint_check
from cdna2.runtime import check_version, runtime
from scripts import dspark_device as device, dspark_fake as fake, dspark_pair as pair
from scripts.dspark_pair import require

ORDER = (("none", 0), ("original", 0), ("intuit", 0), ("intuit", 1), ("original", 1))
PATHS = {"original": "/mtp", "intuit": "/intuit"}
METRICS = ("ttft_s", "total_s", "decode_tps", "throughput_tps", "peak_hbm_bytes")
JOBS = {f"intuit-r{r}-c{n}": (r, n) for r in (3, 5) for n in (1, 2)}


def locks():
    return {name: dspark.draft_lock(name) for name in PATHS}


def leg(plan, name):
    if name == "none":
        return "none", plan
    return "dspark", dict(plan, mtp=plan["paths"][name], dspark_variant=name)


def verify_plan(plan):
    source = plan["source"]
    require(source in ("device", "synthetic") and plan["mode"] == "decode-graph"
            and plan["graph_only"] is True and plan["locks"] == locks()
            and plan["cases_sha256"] == digest(plan["cases"]), "Changed DSpark comparison")
    require(plan["concurrency"] in (1, 2) and len(set(plan["paths"].values())) == 2,
            "Invalid concurrency or reused checkpoint path")
    if source == "device":
        require(plan["checkpoint"] == "/model" and plan["paths"] == PATHS
                and plan["vllm"].split("+")[0] == runtime()["vllm"] and plan["build"] != "synthetic"
                and plan["controls"]["graph"], "Missing device controls")
    return pair.cohorts(plan)


def score(batches):
    """One vote per paired cohort for latency, pooled raw counts for acceptance."""
    require(batches, "Empty comparison")
    result = dict(batches=len(batches), requests=sum(len(b["lengths"]) for b in batches),
                  capped=sum(b["finishes"].count("length") for b in batches))
    result["stopped"] = result["requests"] - result["capped"]
    emitted = sum(sum(b["lengths"]) - len(b["lengths"]) for b in batches)
    for name in PATHS:
        counts = [b[name]["counters"] for b in batches]
        total = {k: sum(c[k] for c in counts) for k in ("steps", "accepted", "proposed", "verified")}
        positions = [sum(c[f"pos{i}"] for c in counts) for i in range(7)]
        steps = total["steps"]
        require(steps > 0 and total["verified"] == total["proposed"] == steps * 7
                and total["accepted"] == sum(positions) and steps >= max(positions)
                and min(positions) >= 0 and positions == sorted(positions, reverse=True),
                "Invalid seven-proposal counters")
        metrics = {k: median(b[name][k] for b in batches) for k in METRICS}
        metrics["peak_hbm_bytes"] = max(b[name]["peak_hbm_bytes"] for b in batches)
        result[name] = dict(**metrics, **total, accepted_by_position=positions,
                            acceptance_by_position=[p/steps for p in positions],
                            acceptance=total["accepted"]/total["proposed"],
                            accepted_per_step=total["accepted"]/steps,
                            first_rejected=steps-positions[0], first_rejection_rate=(steps-positions[0])/steps,
                            emitted_per_step=emitted/steps)
    result["paired_total_speedup"] = median(b["original"]["total_s"]/b["intuit"]["total_s"] for b in batches)
    for key in ("decode_tps", "throughput_tps", "ttft_s"):
        result[f"paired_{key}_ratio"] = median(b["intuit"][key]/b["original"][key] for b in batches)
    return result


def public(name, report):
    """Rebuild a bounded summary, excluding private IDs, paths and scheduler traces."""
    repeats, clients = JOBS[name]
    cases = sorted(v["name"] for v in read(ROOT / "configs/dspark-workloads.json"))
    groups = ["+".join(cases[i:i+clients]) for i in range(0, len(cases), clients)]
    expected = [(i, group) for i in range(2) for group in groups * repeats]
    require(report["source"] in ("device", "synthetic") and report["diagnostic"] is True
            and report["clients"] == clients and report["repeats"] == repeats
            and report["checkpoints"] == {k: v["sha256"] for k, v in locks().items()}
            and [(p["index"], p["workload"]) for p in report["pairs"]] == expected,
            "Invalid comparison inventory")
    pairs = []
    for row in report["pairs"]:
        require(len(row["lengths"]) == len(row["finishes"]) == clients
                and all(type(n) is int and 1 < n <= 256 for n in row["lengths"])
                and set(row["finishes"]) <= {"stop", "length"}, "Invalid output statistics")
        item = {k: row[k] for k in ("workload", "index", "lengths", "finishes")}
        for arm in PATHS:
            metrics = {k: row[arm][k] for k in METRICS}
            counters = {k: row[arm]["counters"][k] for k in
                        ("steps", "proposed", "accepted", "verified", *(f"pos{i}" for i in range(7)))}
            require(all(type(v) in (int, float) and 0 < v < math.inf for v in metrics.values())
                    and all(type(v) is int and v >= 0 for v in counters.values()), "Invalid comparison metric")
            item[arm] = dict(metrics, counters=counters)
        pairs.append(item)
    summary = summarize(pairs)
    require(summary == report["summary"], "Inconsistent summary")
    return dict(source=report["source"], diagnostic=True, clients=clients, repeats=repeats,
                checkpoints=report["checkpoints"], summary=summary, pairs=pairs)


def summarize(batches):
    summary = score(batches)
    complete = [b for b in batches if "length" not in b["finishes"]]
    summary["fully_completed_batches"] = score(complete) if complete else None
    summary["by_workload"] = {key: score([b for b in batches if b["workload"] == key])
                              for key in sorted({b["workload"] for b in batches})}
    return summary


def combined(reports, *, source="device"):
    """Pool both repeat counts, preserving prompts or prompt pairs as bootstrap units."""
    require(set(reports) == set(JOBS) and source in ("device", "synthetic"), "Incomplete comparison")
    result = {}
    for clients in (1, 2):
        batches = []
        for name, (_, n) in JOBS.items():
            if n == clients:
                report = reports[name]
                require(report["source"] == source and public(name, report) == report, "Wrong comparison source")
                batches.extend(report["pairs"])
        summary = summarize(batches)
        clusters = defaultdict(list)
        for b in batches:
            clusters[b["workload"]].append(b["original"]["total_s"]/b["intuit"]["total_s"])
        rng = random.Random(97)
        groups = list(clusters.values())
        boot = sorted(median(v for group in rng.choices(groups, k=len(groups)) for v in group)
                      for _ in range(2000))
        summary["paired_total_speedup_ci95"] = [boot[49], boot[1949]]
        summary["bootstrap_cohorts"] = len(groups)
        result[str(clients)] = summary
    return dict(source=source, diagnostic=True, by_clients=result)


def reconstruct(root, plan, *, record=False):
    groups = verify_plan(plan)
    order = rows(root / "order.jsonl")
    require([(s["name"], s["index"]) for s in order] == list(ORDER)
            and len({s["start"] for s in order if s["start"]}) == len(ORDER), "Wrong order or reused engine")
    reference, values, proofs = None, {}, []
    for row in order:
        name, index = row["name"], row["index"]
        arm, config = leg(plan, name)
        folder = root / name
        out = folder / f"{arm}-{index}"
        receipt = out / "draft-checkpoint.json"
        if name != "none":
            require(read(receipt) == plan["locks"][name], "Wrong worker checkpoint")
        else:
            require(not receipt.exists(), "Unexpected ordinary draft receipt")
        answers, measured, proof = pair.inspect_engine(folder, config, arm, index, row["start"], groups,
                                                        record_graph=record)
        if name == "none":
            reference = answers
            continue
        require(answers == reference, f"Greedy IDs, stops or recovery differ at {name}-{index}")
        require(proof["version"] == 3 and proof["requests"] == 11 + sum(map(len, groups[3:])),
                "Wrong native proof or request count")
        proofs.append(proof)
        values[name, index] = measured
    batches = []
    for i in range(2):
        for x, y in zip(values["original", i], values["intuit", i], strict=True):
            require(x[:3] == y[:3], "Unpaired cases or frame mismatch")
            batch = dict(workload="+".join(x[0]), index=i, lengths=x[1], finishes=[v["finish"] for v in x[2]])
            for name, entry in zip(PATHS, (x, y), strict=True):
                require(all(math.isfinite(entry[3][k]) and entry[3][k] > 0 for k in METRICS), "Invalid timing")
                batch[name] = dict(entry[3], counters=entry[4])
            batches.append(batch)
    # Canonicalise across client counts and repeat counts. Keep raw IDs private.
    outputs = {name: value for group, batch in zip(groups, reference[1], strict=True)
               for name, value in zip(group, batch, strict=True)}
    return dict(source=plan["source"], diagnostic=True, clients=plan["concurrency"], repeats=plan["repeats"],
                answers_sha256=digest(outputs), checkpoints={k: v["sha256"] for k, v in plan["locks"].items()},
                starts=[digest(t["start"]) for t in order], summary=summarize(batches), pairs=batches,
                draft_proofs=proofs, evidence=pair.inventory(root))


def verify(root):
    report = reconstruct(root, read(root / "plan.json"))
    require(report == read(root / "result.json"), "Changed Intuit comparison evidence")
    return report


def run(root, plan, driver):
    require(driver.source == plan["source"], "Wrong driver")
    groups = verify_plan(plan)
    root.mkdir(parents=True)
    save(root / "plan.json", plan)
    for name, index in ORDER:
        arm, config = leg(plan, name)
        start = uuid4().hex
        append(root / "order.jsonl", dict(name=name, index=index, start=start))
        (root / name).mkdir(exist_ok=True)
        pair.measure_start(root / name, config, driver, groups, arm, index, start)
    save(root / "result.json", reconstruct(root, plan, record=True))
    return verify(root)


class Simulation(fake.Fake):
    @contextmanager
    def engine(self, cfg, out, index):
        if "dspark_variant" in cfg:
            save(out / "draft-checkpoint.json", dspark.draft_lock(cfg["dspark_variant"]))
        with super().engine(cfg, out, index) as dispatch:
            yield dispatch


def rehearse(root, cases, clients, repeats, driver=None):
    plan = fake.plan(root, "decode-graph", cases, clients, repeats)
    plan.update(graph_only=True, cases_sha256=digest(cases), locks=locks(),
                paths={name: str((root / name / "mtp").resolve()) for name in PATHS})
    return run(root, plan, driver or Simulation())


def main():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--job", choices=JOBS, required=True)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args()
    repeats, clients = JOBS[args.job]
    if not args.execute:
        print(json.dumps(dict(execute=False, clients=clients, repeats=repeats, locks=locks(), starts=ORDER,
                              paired_batches=24*repeats//clients, prerequisites=device.PREREQUISITES)))
        return
    native = Path("/native-inputs.json")
    require(sha(native) == pair.INPUT_SHA and not checkpoint_check(Path("/model"), hash_weights=True),
            "Unverified inputs or Mini checkpoint")
    require(not any(k in os.environ for k in ("CDNA2_DSPARK_FUSION", "CDNA2_MINI_RESPONSE_POLICY",
                                              "CDNA2_DSPARK_VARIANT")), "Unexpected server override")
    build = bench.build_identity()["build_sha256"]
    verified = {name: dspark.verify_draft(path, name) for name, path in PATHS.items()}
    controls = device.admission(Path("/results"), build, verified["original"], require_v2=True)
    cases = read(native)
    plan = dict(source="device", mode="decode-graph", graph_only=True, cases=cases, cases_sha256=digest(cases),
                concurrency=clients, repeats=repeats, checkpoint="/model", inputs_sha256=pair.INPUT_SHA,
                build=build, vllm=check_version(), controls=controls, paths=PATHS, locks=verified)
    run(Path("/native/comparison"), plan, device.Device())


if __name__ == "__main__":
    main()
