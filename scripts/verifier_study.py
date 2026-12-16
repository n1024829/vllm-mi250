"""One private Mini DSpark engine per leg. Reuse the complete native application proof."""
import argparse
import math
import os
from pathlib import Path
from statistics import median
from unittest.mock import patch
from uuid import uuid4

from cdna2 import bench, dspark, verifier_routes
from cdna2.io import digest, read, save, sha
from cdna2.models import checkpoint_check
from cdna2.runtime import check_version, verified_site
from scripts import dspark_device, dspark_pair as pair
from scripts.dspark_pair import require
from scripts.verifier_select import validate

METRICS = ("ttft_s", "total_s", "decode_tps", "throughput_tps", "peak_hbm_bytes")


def expected_keys(table):
    return sorted(f"{family}/{key}" for family, entries in table.items() for key in entries)


def execute(root, plan, driver):
    require(plan["source"] == driver.source and plan["concurrency"] in (1, 2), "Wrong driver or width")
    groups = pair.cohorts(plan)
    job = plan["job"]
    require(not job["capture"] or (job["variant"] == "control" and not job["table"] and not job["fusion"]),
            "Capture requires a dedicated control")
    if job["table"]:
        validate(job["table"])
    start = uuid4().hex
    out = root / f"dspark-{job['index']}"
    out.mkdir(parents=True)
    save(root / "plan.json", plan)
    if job["capture"]:
        save(out / verifier_routes.FLAG, dict(start_sha256=digest(start)))
    if job["table"]:
        save(out / "verifier-enable.json", dict(table=digest(job["table"])))
    pair.run_engine(out, plan, driver, groups, "dspark", job["index"], start)
    result = reconstruct(root, plan, record=True)
    save(root / "result.json", result)
    return result


def reconstruct(root, plan, *, record=False):
    job = plan["job"]
    index = job["index"]
    out = root / f"dspark-{index}"
    start = read(out / "dispatch.json")["start_id"]
    require(start and read(root / "plan.json") == plan and plan["cases_sha256"] == digest(plan["cases"]),
            "Missing start or changed inputs")
    fusion = job["fusion"]
    observed, values, proof = pair.inspect_engine(root, plan, "dspark", index, start, pair.cohorts(plan),
                                                 record_graph=record, fusion_a=fusion)
    worker = read(out / "worker-0.json")
    require(worker["fusion_enabled"] is fusion and worker.get("mini_fusion") == worker.get("dspark_fusion")
            == ("A" if fusion else None), "Wrong fusion activation")
    if job["table"]:
        marker = dict(table=digest(job["table"]))
        require(read(out / "verifier-enable.json") == marker and read(out / "verifier-dispatch.json")
                == dict(**marker, keys=expected_keys(job["table"])), "Missing candidate launch at capture")
    else:
        require(not list(out.glob("verifier-*.json")), "Unexpected candidate launch")
    result = dict(source=plan["source"], build=plan["build"], clients=plan["concurrency"],
                  job=job, controls=plan["controls"], start=start, reference=digest(observed),
                  proof=proof, cases=plan["cases_sha256"], version=plan["vllm"],
                  device=worker["device_name"], repeats=plan["repeats"])
    if job["capture"]:
        result["routes"] = verifier_routes.analyse(out, start)
    else:
        require(not (out / verifier_routes.FILE).exists() and not (out / verifier_routes.FLAG).exists(),
                "Route instrumentation in timed engine")
        records = []
        for i, (group, lengths, _, metrics, counters) in enumerate(values):
            require(all(math.isfinite(metrics[m]) and metrics[m] > 0 for m in METRICS), "Invalid timing")
            finishes = [finish for _, finish in observed[1][i+3]]
            records.append(dict(group=group, lengths=lengths, finishes=finishes, metrics=metrics,
                                counters={k: counters[k] for k in ("steps", "accepted", "verified",
                                          "proposed", *(f"pos{x}" for x in range(7)))}))
        result["batches"] = records
    return dict(result, evidence=pair.inventory(root))


def verify(root):
    result = reconstruct(root, read(root / "plan.json"))
    require(result == read(root / "result.json"), "Changed application evidence")
    return result


def compare(legs):
    """Legs arrive in baseline/candidate/candidate/baseline order."""
    require(len(legs) == 4 and len({r["start"] for r in legs}) == 4, "Incomplete or repeated engine")
    a, b, b2, a2 = legs
    for before, after in ((a, a2), (b, b2)):
        require(before["job"]["index"] == 0 and after["job"] == dict(before["job"], index=1)
                and before["build"] == after["build"], "Wrong launch order or changed build")
    require(a["job"]["variant"] != b["job"]["variant"] and a["job"]["variant"] in ("A", "control")
            and (a["source"] == "synthetic" or a["build"] != b["build"]), "Identical comparison arms")
    fields = ("source", "reference", "clients", "controls", "version", "cases", "device", "repeats")
    for r in legs:
        require(not r["job"]["capture"] and all(r[f] == a[f] for f in fields),
                "Mismatched requests, outputs, recovery or environment")
    pairs = []
    for left, right in ((a, b), (a2, b2)):
        for x, y in zip(left["batches"], right["batches"], strict=True):
            require(all(x[k] == y[k] for k in ("group", "lengths", "finishes")), "Unpaired application batches")
            pairs.append(dict(group=x["group"], lengths=x["lengths"], finishes=x["finishes"],
                              index=left["job"]["index"], control=x["metrics"], candidate=y["metrics"],
                              counters=[x["counters"], y["counters"]]))
    require(pairs, "No application timings")
    return dict(source=a["source"], clients=a["clients"], baseline=a["job"]["variant"],
                candidate=b["job"]["variant"], reference=a["reference"], starts=[r["start"] for r in legs],
                builds=[a["build"], b["build"]], evidence=[digest(r) for r in legs],
                requests=sum(len(p["group"]) for p in pairs),
                caps=sum(p["finishes"].count("length") for p in pairs),
                candidate_over_control={m: median(p["candidate"][m] / p["control"][m] for p in pairs)
                                        for m in METRICS}, pairs=pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true", required=True)
    p.parse_args()
    root = Path("/results")
    job = read(root / "job.json")
    inputs = Path("/native-inputs.json")
    require(sha(inputs) == pair.INPUT_SHA and not checkpoint_check(Path("/model"), hash_weights=True),
            "Unverified target or inputs")
    identity = bench.build_identity()["build_sha256"]
    baseline = verified_site(Path("/control/site"))
    require(job["build"] == identity and job["baseline"] == baseline and
            (job["variant"] != "control" or identity == baseline), "Unbound site")
    controls = dspark_device.admission(Path("/controls"), baseline, dspark.verify_draft(Path("/mtp")),
                                       require_v2=True)
    cases = read(inputs)
    plan = dict(job=job, source="device", cases=cases, mode="decode-graph", graph_only=True,
                concurrency=job["clients"], repeats=job["repeats"], vllm=check_version(),
                checkpoint="/model", mtp="/mtp", build=identity, controls=controls,
                inputs_sha256=pair.INPUT_SHA, cases_sha256=digest(cases))
    driver = dspark_device.Device()
    driver.fusion_a = job["fusion"]
    require("CDNA2_DSPARK_FUSION" not in os.environ, "Inherited fusion override")
    with patch.dict(os.environ, {"CDNA2_DSPARK_FUSION": "A"} if driver.fusion_a else {}):
        execute(root, plan, driver)
    verify(root)


if __name__ == "__main__":
    main()
