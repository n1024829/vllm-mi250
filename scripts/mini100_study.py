"""One isolated bundled Mini trial per supervised call. No provisioning or automatic launches."""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
import time

from cdna2 import dspark
from cdna2.io import canonical, digest, read, rows, save, sha
from cdna2.mini_kv_dspark import WIDTHS
from cdna2.models import ROOT, checkpoint_check
from cdna2.precision import expert_formats
from cdna2.runtime import check_version
from scripts import mini_dspark_bench as bench, mini_load as load, mini_load_sites
from scripts import mini100_sites as sites, mini_study_package as package
from scripts.dspark_pair import require
from scripts.mini_load_device import LoadDevice, deadline
from scripts.mini_load_report import audited
from scripts.mini_study import INPUTS

EXTRA = """mini100_sites.py mini100_pick.py mini100_study.py mini100_dry.py mini100_profile/cohort.py
mini_load.py mini_load_device.py mini_load_dry.py mini_load_report.py
mini_load_sites.py prefetch_variants.py""".split()
ARCHIVE = "mini100.zip"
ISOLATED = ("epilogue", "cache", "pick")


def schedule():
    """The supervisor admits each start separately, with a review between stages."""
    profiles = [dict(arm=arm, order=0, profile=True) for arm in sites.ARMS]
    timings = {arm: [dict(arm=trial, order=order, profile=False)
                     for order, trial in ((0, "bf16"), (0, arm), (1, arm), (1, "bf16"))]
               for arm in (*ISOLATED, "combined")}
    return dict(profiles=profiles, timings=timings, select="min_c1_busy_us_then_c4",
                finalists=["best_isolated", "combined"])


def marks(arm):
    return [f"activated/{n}" for n in WIDTHS] if arm in ("epilogue", "combined") else []


def plan(builds):
    identities = sites.prepare(builds)
    servers = {}
    for arm in sites.ARMS:
        cfg = mini_load_sites.settings(Path("packed"), identities, "bf16")
        cfg.update(site=f"packed/{arm}/site", site_sha256=identities[arm], trial=arm,
                   grouped=False, sampling=dict(cfg["sampling"], temperature=0.))
        servers[arm] = cfg
    return dict(servers=servers, inputs=INPUTS, draft=dspark.draft_lock(), execution_authorized=False,
                jobs=[load.matrix("bf16", i) for i in (0, 1)], schedule=schedule(), goal_tps=100)


def freeze(builds, offline, head, out):
    record = plan(builds)
    expected = {arm: cfg["site_sha256"] for arm, cfg in record["servers"].items()}
    checks = {}
    for mode in ("compile", "replay"):
        path = offline/mode/"summary.json"
        data = read(path)
        require(data["sites"] == expected and data["compiler"] == "3.9.0" and data["device_execution"] is False
                and data["source"] == sha(ROOT/"scripts/mini100_offline.py"), "Stale offline evidence")
        results = data["results"]
        if mode == "compile":
            require(set(results) == {"activated", "packed", "tile200058", "tile201024", "finish200058",
                                     "finish201024"} and all(row["wavefront_size"] == 64 and not any(
                row[k] for k in ("vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size", "scratch"))
                for row in results.values()), "Incomplete or spilled kernels")
        else:
            require(results == dict(activated_words=10240, argmax_rows=50), "Missing kernel replay")
        checks[mode] = sha(path)
    data = read(head/"summary.json")
    require(data["cpu_only"] is True and data["sites"] == expected and data["draft"] == record["draft"]["sha256"]
            and data["anchors"] == 874 and data["proposals"] == 6118 and data["fixture"] == sha(head/"scores.npz"),
            "Missing bundled head parity")
    full = read(offline/"full.json")
    require(full == dict(cpu_only=True, activated=9216, quantized=9216, real_rows=10,
                         sites=expected, fixture=data["fixture"]), "Missing full-width or vocabulary replay")
    record["offline"] = dict(checks, head=sha(head/"summary.json"), full=sha(offline/"full.json"))
    members = package.payload(builds, None, record, extra_scripts=EXTRA, extra_sites=sites.ARMS[1:])
    return package.write_archive(out, record, members, filename=ARCHIVE)


def verify(manifest):
    require(Path.cwd().resolve() == ROOT, "Use the extracted project root")
    package.verify_files(ROOT, manifest)
    record = read(ROOT/"plan.json")
    require(canonical(record) == canonical(dict(plan(ROOT/"packed"), offline=record["offline"])),
            "Stale benchmark plan")
    return record


def rehearse(release, inputs, destination, checksum):
    checkout, manifest = package.extract_archive(release, destination, checksum, filename=ARCHIVE)
    subprocess.run([sys.executable, "-B", "-m", "scripts.mini100_dry", manifest,
                    str(inputs.resolve()), str((destination/"evidence").resolve())],
                   cwd=checkout, check=True, env=dict(os.environ, PYTHONPATH=str(checkout.resolve()),
                   PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", HIP_VISIBLE_DEVICES="",
                   ROCR_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES=""))
    package.verify_files(checkout, manifest)


def round_metrics(metrics, streams):
    # Client time from first to last token. Exclude prefill and closure.
    seconds = math.fsum(s["last"]-s["first"] for s in streams)
    require(0 < seconds < math.inf and metrics["steps"] > 0 and len(streams) == metrics["requests"]
            and all(s["last"] > s["first"] for s in streams),
            "No complete serial decode")
    metrics["pooled_ms_per_step"] = 1000*seconds/metrics["steps"]
    metrics["pooled_decode_tps"] = (metrics["output_tokens"]-len(streams))/seconds


def profile_schedule(directory, phase, row):
    """Require one prefill cohort and retain each owner's verification path."""
    events = [x for x in rows(directory/"draft-schedule.jsonl") if x["phase"] == phase]
    issues = [x for x in events if not x["returned"]]
    returns = {x["seq"]: x for x in events if x["returned"]}
    prompts = [r["prompt"] for r in row["proof"]["requests"]]
    require(issues and len(issues) == len(returns) and
            [s.get("prompt_sha256") for s in issues[0]["slots"]] == prompts and
            all(s["admitted"] and s["width"] == 64 for s in issues[0]["slots"]),
            "Split or reordered profile prefill")
    owners = {s["owner_sha256"]: i for i, s in enumerate(issues[0]["slots"])}
    steps = []
    for event in issues:
        slots = []
        for s, r in zip(event["slots"], returns[event["seq"]]["slots"], strict=True):
            require(s["owner_sha256"] == r["owner_sha256"], "Changed profile owner")
            slots.append([owners[s["owner_sha256"]], s["computed"], s["width"], s["incoming"],
                          r["sampled"], r.get("verified"), r.get("proposed"), r["retired"],
                          r.get("output_tokens"), r.get("emitted_sha256")])
        steps.append([event["skip_drafts"], slots])
    return digest(steps)


def profile_work(row, schedule_hash=None):
    """Bind each trace to identical greedy work, excluding latency."""
    requests = [[r[k] for k in ("prompt", "output", "tokens", "finish")]
                for r in row["proof"]["requests"]]
    counters = [row["metrics"][k] for k in ("steps", "accepted_by_position", "output_tokens", "verified")]
    return digest([row["spec"], requests, counters, schedule_hash])


class DecodeDevice(LoadDevice):
    def server_path(self, site):
        if "--scheduler-cls" in self.settings["argv"]:
            return os.pathsep.join((str(site), str(ROOT/"scripts/mini100_profile")))
        return super().server_path(site)

    def phase(self, name):
        super().phase(name)
        if getattr(self, "cohort", None):
            save(self.directory/"profile-cohort.json",
                 dict(prompts=self.cohort, marker=read(self.directory/"draft-phase.json")))
            self.cohort = None

    def check_dispatch(self, out, cfg, *, final=False):
        bench.check(out, cfg, self.formats, prefill_keys=marks(cfg["trial"]))

    def collect(self, spec, sampled):
        if spec["kind"] == "profile" and spec["clients"] == 4:
            self.cohort = [digest(r["input_ids"]) for r in load.workloads(self.inputs, "profile", 4, length=64)]
        row = super().collect(spec, sampled)
        if spec["kind"] == "profile":
            trace = profile_schedule(self.directory, f"measured-{self.index-1}", row)
            self.profile_work[str(spec["clients"])] = profile_work(row, trace)
        if spec["clients"] == 1:
            streams = read(self.directory/f"measured-{self.index-1}.private.json")
            round_metrics(row["metrics"], streams)
        return row


def supervised(inputs, out, *, end, manifest, arm, order, profile=False):
    require(os.name == "posix" and os.environ.get("ROCR_VISIBLE_DEVICES") == "0" and not out.exists()
            and arm in sites.ARMS and order in (0, 1) and type(profile) is bool
            and (not profile or order == 0), "Invalid trial")
    cutoff = deadline(end, time.time())
    record = verify(manifest)
    check_version()
    data = read(inputs)
    require(digest(data) == INPUTS and not checkpoint_check(Path("/model"), hash_weights=True)
            and dspark.verify_draft(Path("/mtp")) == record["draft"], "Wrong target or draft")
    cfg = record["servers"][arm]
    if profile:
        cfg["argv"].extend(["--async-scheduling", "--scheduler-cls", "cohort.ProfileScheduler",
                            "--profiler-config", json.dumps(dict(
            profiler="torch", torch_profiler_dir=str((out/"traces").resolve()), ignore_frontend=True,
            torch_profiler_with_stack=False, torch_profiler_dump_cuda_time_total=False,
            torch_profiler_use_gzip=False))])
    driver = DecodeDevice(data, {})
    driver.profile_work = {}
    driver.formats = expert_formats(read(Path("/model/hf_quant_config.json")), 24)
    require(time.time() < cutoff, "Expired preflight")
    try:
        with driver.limit(cutoff):
            result = driver.launch(cfg, out, load.matrix("bf16", order, profile=profile), False, profile)
            result.update(manifest=manifest, arm=arm, order=order, synthetic=False, marks=marks(arm))
            if profile:
                result["work"] = driver.profile_work
                for n in (1, 4):
                    trace, = (out/"traces").rglob(f"*load{n}*.json")
                    events = read(trace)["traceEvents"]
                    totals = {}
                    for key in ("_activated_w13", "_pick_tile", "_pick_finish", "_packed_mm", "_markov_gate"):
                        durations = [e["dur"] for e in events if e.get("cat") == "kernel"
                                     and e.get("ph") == "X" and key in e["name"]]
                        totals[key] = dict(calls=len(durations), us=math.fsum(durations))
                    require(bool(totals["_activated_w13"]["calls"]) == bool(marks(arm))
                            and all(bool(totals[k]["calls"]) == (arm in ("pick", "combined"))
                                    for k in ("_pick_tile", "_pick_finish")), "Unexpected trial kernels")
                    result["profiles"][str(n)]["trial"] = totals
            save(out/"summary.json", result)
            save(out/"receipt.json", dict(summary=sha(out/"summary.json"),
                                         pairs=None if profile else sha(out/"pairs.private.json")))
            return result
    except BaseException as exc:
        if out.is_dir():
            save(out/"failure.json", dict(status="failed", arm=arm, error=type(exc).__name__))
        raise


def select_finalists(record, manifest, summaries):
    """Use time covered by GPU kernels as a screen only, including prompt processing."""
    scores = {}
    for job, row in zip(record["schedule"]["profiles"], summaries, strict=True):
        arm = job["arm"]
        require(all(row[k] == v for k, v in job.items()) and row["status"] == "complete"
                and row["profile"] is True and row["synthetic"] is False
                and row["sampled"] is False and row["grouped"] is False
                and row["manifest"] == manifest and row["site"] == record["servers"][arm]["site_sha256"]
                and row["marks"] == marks(arm) and 0 < row["peak_hbm_bytes"] <= 64*2**30,
                "Missing or mismatched profile")
        require(row["work"] == summaries[0]["work"] and set(row["work"]) == {"1", "4"}
                and all(row["work"].values()), "Different profile outputs or verifier work")
        scores[arm] = []
        for n in ("1", "4"):
            trace = row["profiles"][n]
            require(trace["graph_launches"] > 0 and row["target_graphs"].get(str(8*int(n)), 0) > 0
                    and 0 < trace["busy_us"] < math.inf, "Invalid graph or kernel time")
            scores[arm].append(trace["busy_us"])
    best = min(ISOLATED, key=scores.get)
    return dict(busy_us_c1_c4=scores, finalists=[best, "combined"],
                timings=[record["schedule"]["timings"][arm] for arm in (best, "combined")])


def shortlist(manifest, paths):
    """Read five receipts in profile order. This never starts a server."""
    record = verify(manifest)
    summaries = []
    for path in paths:
        receipt = read(path/"receipt.json")
        require(not (path/"failure.json").exists() and receipt["pairs"] is None
                and receipt["summary"] == sha(path/"summary.json"), "Failed or changed profile")
        summaries.append(read(path/"summary.json"))
    return select_finalists(record, manifest, summaries)


def paired(control, candidate):
    a, groups = control
    b, changed = candidate
    require(a["arm"] == "bf16" and b["arm"] in sites.ARMS[1:] and a["order"] == b["order"]
            and a["manifest"] == b["manifest"] and all(
                r["marks"] == marks(r["arm"]) and not r["sampled"] and not r["grouped"]
                and not r["profile"] for r in (a,b)), "Unmatched trials")
    ratios = defaultdict(lambda: defaultdict(list))
    for spec, x, y, left, right in zip(load.matrix("bf16", a["order"]), a["measurements"],
                                      b["measurements"], groups, changed, strict=True):
        require(x["spec"] == y["spec"] == spec and left and all(
            u[k] == v[k] for u, v in zip(left, right, strict=True)
            for k in ("prompt", "output", "tokens", "finish")), "Greedy divergence")
        u, v = x["metrics"], y["metrics"]
        require(all(u[k] == v[k] for k in ("steps", "accepted_by_position", "output_tokens", "verified")),
                "Changed verifier counters")
        bucket = ratios[f'{spec["kind"]}/{spec["clients"]}']
        metrics = ["decode_tps", "aggregate_tps", "ttft_s", "elapsed_s"]
        if spec["clients"] == 1:
            metrics += ["pooled_ms_per_step", "pooled_decode_tps"]
        for key in metrics:
            flags = [m[key]["median"] if isinstance(m[key], dict) else m[key] for m in (u,v)]
            require(all(0 < value < math.inf for value in flags), "Invalid timing")
            bucket[key].append(flags[1]/flags[0])
        bucket["candidate_decode_tps"].append(v["decode_tps"]["median"])
        bucket["control_decode_tps"].append(u["decode_tps"]["median"])
        if spec["clients"] == 1:
            bucket["candidate_round_ms"].append(v["pooled_ms_per_step"])
            bucket["control_round_ms"].append(u["pooled_ms_per_step"])
    return {k: {name: median(values) for name, values in row.items()} for k, row in ratios.items()}


def report(manifest, paths):
    record = verify(manifest)
    trials = [audited(p, record, manifest) for p in paths]
    require([s["order"] for s,_ in trials] == [0,0,1,1] and trials[1][0]["arm"] == trials[2][0]["arm"],
            "Need matched ABBA runs for one candidate")
    comparisons = [paired(trials[0], trials[1]), paired(trials[3], trials[2])]
    return dict(arm=trials[1][0]["arm"], orders=comparisons,
                application=[serial_application(*trial) for trial in trials])


def serial_application(summary, groups):
    """Across all short application repeats, excluding first-token and close time."""
    requests = [r for block, group in zip(summary["measurements"], groups, strict=True)
                if block["spec"]["kind"] == "application" and block["spec"]["clients"] == 1
                for r in group]
    require(len(requests) == 12*len(load.SEEDS)
            and all(0 < r["decode_tps"] < math.inf and r["finish"] in ("length", "stop")
                    for r in requests), "Incomplete C1 applications")
    speed = median(r["decode_tps"] for r in requests)
    return dict(arm=summary["arm"], order=summary["order"], requests=len(requests),
                capped=sum(r["finish"] == "length" for r in requests),
                median_decode_tps=speed, reaches_100=speed >= 100)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="mode", required=True)
    build = commands.add_parser("freeze")
    for key in ("builds", "offline", "head", "out"):
        build.add_argument(key, type=Path)
    dry = commands.add_parser("rehearse")
    for key in ("release", "inputs", "destination"):
        dry.add_argument(key, type=Path)
    dry.add_argument("checksum")
    screen = commands.add_parser("shortlist")
    screen.add_argument("manifest")
    screen.add_argument("paths", type=Path, nargs=5)
    args = vars(cli.parse_args())
    mode = args.pop("mode")
    if mode == "freeze":
        print(freeze(**args))
    elif mode == "shortlist":
        print(json.dumps(shortlist(**args), indent=2))
    else:
        rehearse(**args)
