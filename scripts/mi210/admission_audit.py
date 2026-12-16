"""Offline accounting for the 16 December Mini plans and prior MI210 exports."""
import argparse
import json
import math
from pathlib import Path
from zipfile import ZipFile

from cdna2.io import digest, read, save, sha
from cdna2.models import MINI, ROOT, models
from scripts.dspark_pair import require


RUNS = {
    "wiline-mi210-20261213T222801Z-overnight/b3": "850da0b009254e142953fd02cea821fe8a01dee7759b39ebf0877802582e65a0",
    "wiline-mi210-20261214T200755Z-native/b0": "8aad68ce0910d771d45584921ed742fe627af560a5a080a0ca20baa83c41b4d1",
    "wiline-mi210-20261215T203532Z-overnight/b0": "6857f3555b99c769224297f2a2b5999991e586214b4f4d999dfc7bcd2dc356b8",
}
FOLLOW = "53d0fc7881b13e41cbcc725006225a18f5de8741760a88586d4463e867f383c3"
SCHEDULE = "e6d0fc480a8d92b06bd56849c6bdb032df16bca978ff1be2f21304cdfc84d9f3"
FIXED = ("smoke", "eager", "graph")
ORDER = ("none-0", "dspark-0", "dspark-1", "none-1")


def streams(rows, blocks, engine):
    """Sum actual request wall time. Never treat the whole job as decode time."""
    elapsed = 0
    last = 0
    for r, block in zip(rows, blocks, strict=True):
        require(r["status"] == "pass" and r["done"] is True and r["engine"] == engine
                and r["block"] == block and r["input_tokens"] == 1024 and r["output_tokens"] == 128
                and last <= r["start"] < r["first"] <= r["end"] and math.isfinite(r["end"]),
                "Invalid or overlapping fixed stream")
        elapsed += r["end"] - r["start"]
        last = r["end"]
    return elapsed


def history(archive, names):
    state = json.loads(archive.read("status.json"))
    elapsed = {}
    for name in names:
        row = state[name]
        require(row["state"] == "pass" and row["code"] == 0 and row["end"] > row["start"], "Missing fixed pass")
        elapsed[name] = row["end"] - row["start"]

    def rows(key):
        return [json.loads(line) for line in archive.read(key + ".jsonl").splitlines()]

    fixed = {}
    for job in FIXED:
        result = json.loads(archive.read(job + "/result.json"))
        require(result["gates_passed"] is True and result["greedy_parity"] is True, "Missing fixed parity")
        smoke = job == "smoke"
        starts = ORDER[:2] if smoke else ORDER
        previous = state[job]["start"]
        engines = []
        for arm in starts:
            base = job + "/" + arm + "/"
            hbm = rows(base + "hbm")
            times = [s["time"] for s in hbm]
            require(previous <= times[0] < times[-1] <= state[job]["end"]
                    and all(0 < b-a < 3 for a, b in zip(times, times[1:])), "Bad sampler window")
            previous = times[-1]
            if not engines:
                lead = times[0] - state[job]["start"]
            # Left-endpoint estimate. This overlaps host work and is not a separate saving.
            low = sum(b-a for a, b, s in zip(times, times[1:], hbm)
                      if s["hbm_devices"][0]["used_bytes"] < 2**30)
            index = int(arm[-1])
            warm = [] if smoke else rows(base + "warmups")
            requests = rows(base + "requests")
            require(not warm or warm[-1]["end"] <= requests[0]["start"], "Overlapping warmup")
            engines.append(dict(arm=arm, below_1gib_s=low,
                                warm_s=streams(warm, range(0 if smoke else -3, 0), index),
                                requests_s=streams(requests, range(1 if smoke else 5), index)))
        totals = {k: sum(e[k] for e in engines) for k in ("warm_s", "requests_s", "below_1gib_s")}
        rest = elapsed[job] - totals["warm_s"] - totals["requests_s"]
        require(rest > 0, "Bad request accounting")
        fixed[job] = dict(**totals, job_s=elapsed[job], outside_streams_s=rest, engines=engines,
                          before_first_sampler_s=lead)
    return dict(historical_18_s=sum(elapsed.values()), elapsed_s=elapsed, fixed=fixed)


def counts(job):
    """Static call counts for a passing run with eligible expert trials in the pinned package."""
    name = job["name"]
    if name in FIXED:
        return 2 if name == "smoke" else 4, 1
    if name.startswith("model-"):
        return 2, 1
    if name in ("reasoning", "reasoning-zero"):
        return 1, 0
    if name.startswith(("expert-dspark-", "predict-dspark-")):
        order = job.get("expert_decode", job.get("prefetch"))["order"]
        return len(order), len(order)
    if name.startswith(("expert-routes-", "profile-")) or "cdna2.layer_probe" in job["argv"]:
        return 1, 1
    if name in ("expert-verifier", "decode-packed16", "decode-exact16", "expert-sensitivity"):
        return 0, 1
    return 0, 0


def sensitivity(jobs, scenario, schedule, startup=0, recheck=0):
    """Price hypothetical savings separately, leaving every timeout and gate intact."""
    measured = scenario["comparisons"]["focused"]
    now = scenario["assumptions_minutes"]["setup"] * 60
    minimum = 0
    for j in jobs:
        key = j["name"]
        row = measured["states"][key]
        require(row["state"] == "pass" and j["seconds"] == row["timeout_s"], "Unexpected focused job")
        starts, scans = counts(j)
        delta = row["estimated_s"] - starts * startup - scans * recheck
        require(0 < delta <= j["seconds"], "Invalid scenario")
        minimum = max(minimum, now + j["seconds"] + schedule["admission_margin_s"] + 1)
        now += delta
        if key == "graph":
            admission = now
    return dict(admission_s=admission, total_s=now+schedule["final_export_cleanup_s"],
                minimum_window_s=minimum+schedule["reserve_s"])


def audit(runs):
    folder = runs / "mi210-loop-1216/final"
    require(sha(folder / "schedule.json") == SCHEDULE, "Different forecast")
    schedule = read(folder / "schedule.json")
    plans = {k: read(folder / (k + ".json")) for k in ("next", "focused")}
    for key, plan in plans.items():
        require(plan["native_plan"] == schedule["plans"][key] == digest(
            {k: v for k, v in plan.items() if k != "native_plan"}), "Different plan")
    jobs = plans["focused"]["jobs"]
    require(len(jobs) == 27 and plans["next"]["jobs"][:27] == jobs, "Unexpected prefix")
    names = [job["name"] for job in jobs[:19] if job["name"] != "reasoning-zero"]
    histories = {}
    for key, expected in RUNS.items():
        path = runs / key / "exports/final.zip"
        require(sha(path) == expected, "Different historical export")
        with ZipFile(path) as archive:
            histories[key] = history(archive, names)
    trials = {}
    path = runs / "wiline-mi210-20261215T203532Z-overnight/b1/exports/final.zip"
    require(sha(path) == FOLLOW, "Different application export")
    with ZipFile(path) as archive:
        for clients in (1, 2):
            for repeats in (3, 5):
                name = f"mini-final-r{repeats}-c{clients}"
                row = json.loads(archive.read(name + "/result.json"))
                require(row["source"] == "device" and row["paired_requests"] == 24 * repeats
                        and row["selected"] == "original" and row["control"] == "none", "Wrong comparison")
                a, b = row["by_order"]
                trials[name] = dict(by_order=[a, b], ratio_spread=max(a, b)/min(a, b)-1,
                                    paired=row["paired_total_speedup"])
    work = {}
    shard, = [f for f in models()[MINI]["files"] if f["name"].startswith("model-")
              and f["name"].endswith(".safetensors")]
    for key, group in (("admission", jobs[:19]), ("focused", jobs), ("full", plans["next"]["jobs"])):
        starts, scans = map(sum, zip(*(counts(j) for j in group)))
        work[key] = dict(starts=starts, rechecks=scans, repeat_bytes=shard["size"] * scans)
    scenarios = {}
    for key, scenario in schedule["scenarios"].items():
        base = sensitivity(jobs, scenario, schedule)
        ref = scenario["comparisons"]["focused"]
        require(base == dict(admission_s=ref["admission_s"], total_s=ref["total_s"],
                             minimum_window_s=scenario["budget"]["minimum_focused_s"]), "Forecast drift")
        scenarios[key] = dict(base=base, recheck_10=sensitivity(jobs, scenario, schedule, recheck=10),
                              startup_10=sensitivity(jobs, scenario, schedule, startup=10),
                              startup_30=sensitivity(jobs, scenario, schedule, startup=30))
    return dict(execution_authorized=False, history=histories, prior_trials=trials, planned_work=work,
                hypothetical=scenarios, forecast_sha256=SCHEDULE)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--runs", type=Path, default=ROOT / "runs")
    args = cli.parse_args()
    report = audit(args.runs)
    args.output.mkdir()
    save(args.output / "summary.json", report)
