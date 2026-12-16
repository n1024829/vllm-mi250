"""Isolated Mini width trials with full recovery and per-request verification."""
import argparse
from collections import Counter
from pathlib import Path
from statistics import median
from uuid import uuid4

from cdna2 import bench, dspark
from cdna2.io import digest, read, rows, save, sha
from cdna2.mini_width import ARMS
from cdna2.models import checkpoint_check
from cdna2.runtime import check_version
from scripts import dspark_device, dspark_fake, dspark_pair as pair
from scripts.dspark_pair import require

ORDER = (("none", 0), ("seven", 0), ("trim4", 0), ("direct4", 0),
         ("direct4", 1), ("trim4", 1), ("seven", 1))
METRICS = ("ttft_s", "total_s", "decode_tps", "throughput_tps", "peak_hbm_bytes")


def leg(plan, name):
    if name == "none":
        return name, plan
    require(name in ARMS, "Unknown width")
    return "dspark", dict(plan, width_arm=name)


def inspect(root, plan, name, index, start, record=False):
    method, cfg = leg(plan, name)
    folder = root / name
    observed, batches, proof = pair.inspect_engine(folder, cfg, method, index, start,
                                                   pair.cohorts(cfg), record_graph=record)
    path = folder / f"{method}-{index}"
    if plan["source"] == "device":
        require(read(path / "worker-0.json").get("mini_fusion") is None, "Unexpected expert fusion")
    result = dict(name=name, index=index, start=start, reference=digest(observed), proof=proof)
    if method == "dspark":
        calls = [c for c in rows(path / "draft-calls.jsonl")
                 if c["phase"].startswith("measured-") and not c["has_prefill"] and c["draft_tokens"]]
        size = ARMS[name]
        require(calls and all(c["width"] == (size.verify+1)*c["num_reqs"]
                and c["draft_tokens"] == size.verify*c["num_reqs"]
                and c["query_width"] == size.draft+1 for c in calls), "Wrong measured target geometry")
        result["target_rows_live_padded"] = dict(Counter(f'{c["width"]}/{c["padded"]}' for c in calls))
    result["batches"] = [dict(group=group, lengths=lengths, finishes=[f["finish"] for f in frames],
                         metrics=metrics, counters=counters) for group, lengths, frames, metrics, counters in batches]
    if cfg["mode"] == "decode-graph":
        result["full_graphs"] = read(path / "dispatch.json")["full_graph_counts"]
    return result


def compare(legs, cases):
    require([(r["name"], r["index"]) for r in legs] == list(ORDER)
            and len({r["start"] for r in legs if r["start"]}) == len(ORDER)
            and len({r["reference"] for r in legs}) == 1, "Mismatched order, starts, recovery, IDs or stops")
    reference = legs[0]["batches"]
    result = {}
    for name, size in ARMS.items():
        batches = [b for r in legs if r["name"] == name for b in r["batches"]]
        require(len(batches) == 2*len(reference) and all(
            all(b[k] == ref[k] for k in ("group", "lengths", "finishes"))
            for b, ref in zip(batches, reference*2, strict=True)), "Changed cohorts")
        control = [b for r in legs if r["name"] == "seven" for b in r["batches"]]
        steps = sum(b["counters"]["steps"] for b in batches)
        emitted = sum(sum(b["lengths"]) - len(b["lengths"]) for b in batches)
        positions = [sum(b["counters"][f"pos{i}"] for b in batches) for i in range(size.verify)]
        require(steps > 0 and sum(positions) > 0, "No live acceptance")
        def ratios(indices):
            return {k: median(batches[i]["metrics"][k] / control[i]["metrics"][k]
                              for i in indices) for k in METRICS}
        geometry = Counter()
        for r in legs:
            if r["name"] == name:
                geometry.update(r["target_rows_live_padded"])
        result[name] = dict(draft=size.draft, verified=size.verify, batches=len(batches),
            target_rows_live_padded=dict(geometry),
            requests=sum(len(b["group"]) for b in batches), capped=sum(b["finishes"].count("length") for b in batches),
            steps=steps, accepted_by_position=positions, emitted_per_step=emitted/steps,
            peak_hbm_bytes=max(b["metrics"]["peak_hbm_bytes"] for b in batches),
            medians={k: median(b["metrics"][k] for b in batches) for k in METRICS},
            ratio_to_seven=ratios(range(len(batches))))
        # Concurrent batches may mix categories and share a single clock.
        if all(len(b["group"]) == 1 for b in batches):
            tasks = [cases[b["group"][0]].get("category", "synthetic") for b in batches]
            result[name]["by_category"] = {}
            for task in sorted(set(tasks)):
                indices = [i for i, category in enumerate(tasks) if category == task]
                result[name]["by_category"][task] = dict(requests=len(indices), ratio_to_seven=ratios(indices),
                    steps=sum(batches[i]["counters"]["steps"] for i in indices),
                    accepted=sum(batches[i]["counters"]["accepted"] for i in indices))
    return result


def run(root, plan, driver=None):
    require(plan["source"] in ("device", "synthetic") and plan["cases_sha256"] == digest(plan["cases"])
            and plan["concurrency"] in (1, 2) and "width_arm" not in plan and "dspark_variant" not in plan,
            "Wrong width plan")
    if plan["source"] == "device":
        require(plan["controls"]["graph"] and plan["build"] != "synthetic", "Missing controls")
    groups = pair.cohorts(plan)
    if driver:
        require(plan["source"] == driver.source and not (root / "plan.json").exists(), "Wrong source or old plan")
        save(root / "plan.json", plan)
    require(read(root / "plan.json") == plan, "Changed plan")
    legs = []
    for name, index in ORDER:
        method, cfg = leg(plan, name)
        path = root / name / f"{method}-{index}"
        if driver:
            path.mkdir(parents=True)
            pair.run_engine(path, cfg, driver, groups, method, index, uuid4().hex)
        start = read(path / "dispatch.json")["start_id"]
        row = inspect(root, plan, name, index, start, record=bool(driver))
        require(not legs or legs[0]["reference"] == row["reference"], "Recovery, greedy IDs or stops changed")
        legs.append(row)
    report = dict(source=plan["source"], mode=plan["mode"], reference=legs[0]["reference"],
                  summary=compare(legs, plan["cases"]), legs=legs, evidence=pair.inventory(root))
    if driver:
        save(root / "result.json", report)
    require(report == read(root / "result.json"), "Changed evidence")
    return report


def settings(mode, clients, repeats):
    require(mode in pair.MODES and clients in (1, 2) and repeats in (1, 3, 5), "Bad study configuration")
    return dict(mode=mode, concurrency=clients, repeats=repeats,
                **({"graph_only": True} if mode == "decode-graph" else {}))


def rehearse(root, cases, mode, clients, repeats, fault=None):
    plan = dspark_fake.plan(root, mode, cases, clients, repeats)
    plan.update(settings(mode, clients, repeats), cases_sha256=digest(cases))
    run(root, plan, dspark_fake.Fake(fault))
    return run(root, plan)["summary"]


def device():
    root = Path("/results")
    job = read(root / "job.json")
    cfg = settings(job["mode"], job["clients"], job["repeats"])
    identity = bench.build_identity()["build_sha256"]
    inputs = Path("/native-inputs.json")
    require(job["build"] == identity and sha(inputs) == pair.INPUT_SHA
            and not checkpoint_check(Path("/model"), hash_weights=True), "Wrong site, inputs or checkpoint")
    controls = dspark_device.admission(Path("/controls"), identity, dspark.verify_draft(Path("/mtp")),
                                       require_v2=True)
    plan = dict(cfg, source="device", cases=read(inputs), cases_sha256=pair.CASES_SHA, inputs_sha256=pair.INPUT_SHA,
                vllm=check_version(), checkpoint="/model", mtp="/mtp", build=identity, controls=controls)
    run(root, plan, dspark_device.Device())
    run(root, plan)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--execute", action="store_true")
    cli.add_argument("--rehearse", type=Path)
    cli.add_argument("--inputs", type=Path)
    cli.add_argument("--repeats", type=int, choices=(1, 3, 5), default=1)
    args = cli.parse_args()
    if args.execute:
        require(not args.rehearse and not args.inputs, "Do not mix rehearsal and execution")
        device()
    elif args.rehearse:
        cases = dspark_fake.synthetic()
        if args.inputs:
            require(sha(args.inputs) == pair.INPUT_SHA, "Changed private workload inputs")
            cases = read(args.inputs)
        for mode in pair.MODES:
            for n in (1, 2):
                report = rehearse(args.rehearse / f"{mode}-{n}", cases, mode, n, args.repeats)
                print("synthetic", mode, n, report["seven"]["requests"], flush=True)
    else:
        print("One ordinary start then", ORDER[1:], "per mode and concurrency")
