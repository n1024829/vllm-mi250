"""One supervised, isolated launch. The module has no provider or rental entry point."""
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import time

from cdna2 import dspark, dspark_observe as obs, serve, trace
from cdna2.io import digest, read, save, sha
from cdna2.models import checkpoint_check
from cdna2.precision import expert_formats
from cdna2.runtime import check_version
from scripts import dspark_pair, mini_dspark_bench as bench, mini_load as load, mini_load_sites as sites
from scripts.dspark_pair import require
from scripts.mini_study import RESERVE
from scripts.mini_study_device import Device
from scripts.mini_study_driver import replay_counts

LIMIT = 45*60


def deadline(end, now):
    require(math.isfinite(end) and end-now >= RESERVE+LIMIT, "Insufficient time for a full launch")
    return now+LIMIT


def profile_summary(events):
    """Sum named kernel intervals and separately measure their union. No latency claims."""
    spans, totals = [], Counter()
    graphs = 0
    for event in events:
        if event.get("ph") != "X":
            continue
        name = event.get("name", "")
        if re.search("(?:hip|cuda)GraphLaunch", name, re.I):
            graphs += 1
        if event.get("cat") != "kernel":
            continue
        t, us = event["ts"], event["dur"]
        require(name and math.isfinite(t) and math.isfinite(us) and us >= 0, "Bad profiler interval")
        spans.append((t, t+us))
        group = next((group for regex, group in (
            ("_packed_mm", "packed"), ("_paired_mm|_prefill_next", "prefill"),
            ("reject|rejection", "rejection"), ("dspark|markov|draft", "draft"),
            ("gumbel|sample|argmax|top_k", "sampling")) if re.search(regex, name, re.I)), trace.category(name))
        totals[group] += us
    require(graphs and totals["packed"] > 0, "Incomplete packed graph profile")
    spans.sort()
    busy, right = 0., spans[0][0]
    for left, end in spans:
        busy += max(0., end-max(left, right))
        right = max(right, end)
    return dict(graph_launches=graphs, kernels=len(spans), kernel_us=dict(totals), busy_us=busy,
                gap_us=right-spans[0][0]-busy, overlap_us=sum(totals.values())-busy)


def wait(directory, phase, size):
    if size != 12:
        obs.wait_for_returns(directory, phase, native_size=size)
        return
    # The old barrier helper accepts only 1/2/4/16. The application queue
    # contains 12 distinct owners over the lifetime of this single phase.
    stop = time.monotonic()+15
    while time.monotonic() < stop:
        try:
            if obs._drained(directory, phase, native_size=size):
                return
        except json.JSONDecodeError:
            pass
        time.sleep(.02)
    raise ValueError("Outstanding scheduler returns")


def reduce_phase(directory, phase, items, streams, before, after, spec, depth, *, grouped=False, batch_policy=None):
    n = spec["clients"]
    for item, stream in zip(items, streams, strict=True):
        load.validate(item, stream, spec["kind"] != "application")
    start = read(directory/obs.MARKER)["start_id"]
    require(obs._drained(directory, phase, native_size=len(items)), "Undrained or mismatched observations")
    proof = bench.verify_streams(directory, start, phase, items, streams, spec["seed"], clients=n, depth=depth,
                                 batch_policy=batch_policy)
    counters = dspark_pair.delta(before, after, len(items), True, width_arm="direct4" if depth == 4 else None)
    metrics = load.summarize(streams, n, grouped=grouped)
    if batch_policy is not None:
        widths = proof["verified_widths"]
        require(counters["steps"] == len(widths) and counters["verified"] == counters["proposed"] == sum(widths)
                and counters["pos4"] <= widths.count(7), "Scheduled verification counters differ")
        metrics["verified_widths"] = dict(Counter(map(str, widths)))
    emitted = metrics["output_tokens"]-len(items)
    require(counters["steps"]+counters["accepted"] >= emitted, "Verifier counters too low")
    metrics.update(server_prefill_s=counters["prefill_sum"]/len(items), emitted_per_step=emitted/counters["steps"],
                   accepted_by_position=[counters[f"pos{i}"] for i in range(depth)],
                   verified=counters["verified"], steps=counters["steps"],
                   graphs=dict(Counter(str(w) for w in proof["target_widths"])))
    if spec["kind"] == "prefill":
        metrics.update(input_tokens=spec["length"], server_input_tps=spec["length"]/metrics["server_prefill_s"])
    return dict(spec=spec, metrics=metrics, proof=proof)


class LoadDevice(Device):
    batch_policy = None
    dispatch_table = staticmethod(sites.table)

    def send(self, item, i, spec, phase, sampled):
        return load.fetch(item, spec["seed"]+i, spec["kind"] != "application", sampled)

    def check_dispatch(self, out, cfg, *, final=False):
        arm = cfg["arm"]
        keys = []
        if arm == "prefill":
            seen = read(out/"verifier-dispatch.json")["keys"]
            possible = {f"prefill/{n}/{fmt}" for n in (256, 512) for fmt in ("mx", "nv")}
            keys = sorted(possible.intersection(seen))
            require(not final or set(keys) == possible, "Missing live prefill shape or format")
        bench.check(out, cfg, self.formats, width_arm="direct4" if arm == "direct4" else None,
                    table=self.dispatch_table(arm), prefill_keys=keys)

    def collect(self, spec, sampled):
        directory = self.directory
        kind, n = spec["kind"], spec["clients"]
        if kind == "drain":
            items = [dict(input_ids=[130+i]*32, max_tokens=k) for i, k in enumerate((32, 96, 160, 256))]
        else:
            items = load.workloads(self.inputs, kind, n, length=spec["length"])
        phase = f"measured-{self.index}"
        grouped = self.settings["grouped"] and kind in ("fixed", "application")
        self.index += 1
        self.phase(phase)
        before = self.snapshot(phase+"-before")
        if kind == "profile":
            serve.call("/start_profile", {"profile_prefix": f"load{n}"})
        try:
            streams = load.pump(items, n, lambda item, i: self.send(item, i, spec, phase, sampled),
                                grouped=grouped)
        finally:
            if kind == "profile":
                serve.call("/stop_profile", {}, timeout=300)
        wait(directory, phase, len(items))
        after = self.snapshot(phase+"-after")
        save(directory/(phase+".private.json"), streams)
        result = reduce_phase(directory, phase, items, streams, before, after, spec, self.settings["depth"],
                              grouped=grouped, batch_policy=self.batch_policy)
        if kind == "drain":
            shape = self.settings["depth"]+1
            widths = result["proof"]["draft_widths"]
            tail = widths[widths.index(4*shape):]
            require(set(tail) == {shape*i for i in (1, 2, 3, 4)} and tail == sorted(tail, reverse=True),
                    "Missing shrinking verifier replay")
        save(directory/(phase+".json"), result)
        return result

    def launch(self, cfg, out, jobs, sampled, profile):
        self.directory, self.settings = out, cfg
        self.config, self.long, self.index = "bf16/greedy", False, 0
        bench.initialize(out, cfg)
        save(out/"verifier-enable.json", dict(table=digest(self.dispatch_table(cfg["arm"]))))
        try:
            self.open()
            self.admit()
            mark = self.offset()
            drain = self.collect(dict(kind="drain", clients=4, seed=181220), False)
            warmups = [self.collect(dict(kind="warmup", clients=n, length=1024, seed=181220), sampled)
                       for n in cfg["clients"]]
            if cfg["arm"].startswith("prefill"):
                warmups += [self.collect(dict(kind="prefill", clients=1, length=k, seed=181220), False)
                            for k in load.LENGTHS]
            replay_counts(self.graph_log(mark), [r["proof"] for r in [drain, *warmups]])
            offset = self.log.stat().st_size
            results = [self.collect(job, sampled) for job in jobs]
            counts = replay_counts(self.graph_log(offset), [r["proof"] for r in results])
            self.check_dispatch(out, cfg, final=True)
            summary = dict(status="complete", peak_hbm_bytes=self.peak(), target_graphs=counts,
                           profile=profile, sampled=sampled, grouped=cfg["grouped"],
                           arm=cfg["arm"], site=cfg["site_sha256"])
            if profile:
                summary["profiles"] = {}
                for job in jobs:
                    n = job["clients"]
                    path, = (out/"traces").rglob(f"*load{n}*.json")
                    summary["profiles"][str(n)] = profile_summary(read(path)["traceEvents"])
            else:
                summary["measurements"] = [dict(spec=r["spec"], metrics=r["metrics"]) for r in results]
                save(out/"pairs.private.json", [r["proof"]["requests"] for r in results])
            return summary
        finally:
            self.close()


def supervised(inputs, out, *, end, manifest, arm, order, sampled=False, profile=False, grouped=False):
    """Call from an externally supervised offline container, only after authorisation."""
    from scripts.mini_load_package import verify
    require(os.name == "posix" and os.environ.get("ROCR_VISIBLE_DEVICES") == "0" and not out.exists()
            and type(profile) is bool and type(sampled) is bool, "Wrong host, output or flags")
    require(type(grouped) is bool and (not grouped or (arm == "bf16" and not profile and not sampled)),
            "The grouped control requires the greedy packed baseline")
    cutoff = deadline(end, time.time())
    plan = verify(manifest)
    require(arm in sites.ARMS, "Unknown load study arm")
    return _run_launch(LoadDevice, plan, inputs, out, cutoff, manifest, arm, order, sampled, profile, grouped)


def _run_launch(driver_type, plan, inputs, out, cutoff, manifest, arm, order, sampled, profile, grouped):
    check_version()
    require(not checkpoint_check(Path("/model"), hash_weights=True)
            and dspark.verify_draft(Path("/mtp")) == plan["draft"], "Invalid Mini inputs")
    cfg = plan["servers"][arm]
    cfg["grouped"] = grouped
    if not sampled:
        cfg["sampling"] = dict(cfg["sampling"], temperature=0.)
    jobs = load.matrix(arm, order, sampled=sampled, profile=profile)
    if profile:
        cfg["argv"].extend(["--profiler-config", json.dumps(dict(
            profiler="torch", torch_profiler_dir=str((out/"traces").resolve()), ignore_frontend=True,
            torch_profiler_with_stack=False, torch_profiler_dump_cuda_time_total=False,
            torch_profiler_use_gzip=False))])
    driver = driver_type(read(inputs), {})
    driver.formats = expert_formats(read(Path("/model/hf_quant_config.json")), 24)
    require(time.time() < cutoff, "Preflight expired")
    try:
        with driver.limit(cutoff):
            report = driver.launch(cfg, out, jobs, sampled, profile)
            report.update(manifest=manifest, order=order, synthetic=False)
            save(out/"summary.json", report)
            save(out/"receipt.json", dict(summary=sha(out/"summary.json"),
                 pairs=None if profile else sha(out/"pairs.private.json")))
            return report
    except BaseException as error:
        if out.is_dir():
            save(out/"failure.json", dict(status="failed", arm=arm, error=type(error).__name__,
                                          phases=driver.index))
        raise
