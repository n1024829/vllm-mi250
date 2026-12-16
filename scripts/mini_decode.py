"""Evidence and comparisons only. No execution or qualification entry point."""
from collections import Counter
import math
import random
import re
from statistics import median

from cdna2 import dspark_proof, serve, spec_bench
from cdna2.io import digest, read, rows, sha
from scripts import dspark_pair as pair, mini_decode_fixed as fixed
from scripts.dspark_pair import require
from scripts.mi210 import decode_trace

PAIRS = {"A": ("control", "A"), "AB": ("A", "AB"), "B": ("control", "B")}
COUNTS = ("steps", "proposed", "verified", "accepted", *(f"pos{i}" for i in range(7)))
TIMINGS = ("c1", "c2", "fixed")
# The four verified 14 December application jobs agree on both answers and
# position counts. Hash the twelve tasks in cohort order, without timing data.
ANSWERS = "3022f0aeed3e78049198b416cb5675f8bbdf7a671bf18e6d7bc46cbfca6dbdef"
NATIVE_COUNTS = {1: "769c553c07dddb01046023a553eb7df968c033e2b50c39b7b460f1c974809360",
                 2: "f55ddba71ef5e702e03a026a75500afc104ee2db832cd8e72baf221cd8353ad0"}
FIXED_STREAMS = ("9efdfbc2d908d6eae59eba45099baefa157fa49213cdd5c29e0d0a0a45253ce5",
                 "60e42280275f33820674fb0c2ecaa7506351f1d1292999586498649b5f1752ed")
FIXED_COUNTS = ([115, 805, 805, 525, 115, 115, 65, 60, 60, 55, 55],
                [100, 700, 700, 540, 100, 80, 75, 75, 70, 70, 70])


def schedule(candidate):
    a, b = PAIRS[candidate]
    for kind in ("probe", "profile", "profile2"):
        yield kind, a, 0
        yield kind, b, 0
    for kind in TIMINGS:
        for arm, i in ((a, 0), (b, 0), (b, 1), (a, 1)):
            yield kind, arm, i


def native_plan(inputs, site, kind, repeats):
    require(sha(inputs) == pair.INPUT_SHA, "native input hash")
    plan = dict(source="device", mode=fixed.MODE, cases=read(inputs), inputs_sha256=pair.INPUT_SHA,
                cases_sha256=pair.CASES_SHA, graph_only=True, checkpoint="/model", mtp="/mtp",
                build=site, vllm=fixed.VERSION, concurrency=1 if kind == "c1" else 2, repeats=repeats)
    pair.cohorts(plan)
    return plan


def application_trace(out, arm):
    # The dedicated two-client capture covers the complete first measured
    # batch, including prefills, mixed steps and already retired slots.
    events, checksum, synthetic = decode_trace._load(out)
    require(not synthetic, "synthetic application profile")
    calls = [c for c in rows(out / dspark_proof.CALLS) if c["phase"] == "measured-0"]
    require(any(c["scheduled"] == [8, 8] and c["draft_tokens"] == 14 for c in calls), "no width 16")
    windows, launches = [], []
    for e in events:
        name = e.get("name", "")
        if e.get("cat") == "user_annotation" and name.startswith("execute_context_"):
            match = decode_trace.STEP.fullmatch(name)
            require(match and e.get("ph") == "X", "worker annotation")
            geometry = tuple(map(int, match.groups()))
            if geometry == (0, 0, 2, 16):
                windows.append(decode_trace._interval(e))
        if e.get("cat") in decode_trace._RUNTIME and decode_trace._LAUNCH.fullmatch(name):
            launches.append(decode_trace._time(e, "ts"))
    require(len(windows) == sum(c["draft_tokens"] == 14 for c in calls) > 0, "missing width-16 steps")
    require(all(any(a <= ts < b for ts in launches) for a, b in windows), "two-client graph fallback")
    counts, times = fixed.kernel_counts(events, arm, len(calls))
    return dict(trace_sha256=checksum, kernel_counts=counts, kernel_ms=times, traced_steps=len(calls),
                width16=len(windows))


def native_record(root, plan, arm, index, kind, *, record_graph=False):
    out = root / f"dspark-{index}"
    groups = pair.cohorts(plan)
    site, synthetic = plan["build"], plan["source"] == "synthetic"
    require(synthetic and plan["mode"] == fixed.MODE
            and plan["concurrency"] == (1 if kind == "c1" else 2), "native plan")
    config = pair.trial(plan, "dspark")
    d = read(out / "dispatch.json")
    worker = read(out / "worker-0.json")
    require(d["workers"] == [worker] and worker["device_name"] == "synthetic MI210"
            and worker["site_sha256"] == site and worker["fusion_enabled"] is (arm != "control")
            and worker.get("dspark_fusion") == (None if arm == "control" else arm)
            and read(out / "trial.json") == config
            and read(out / "server-command.json") == serve.serve_command(config), "synthetic dispatch")
    start = d["start_id"]
    (recovery, answers), values, proof = pair.inspect_streams(
        out, plan, "dspark", start, groups, d, record_graph=record_graph)
    require(proof["version"] == 3 and proof["measured_steps"] == sum(x[4]["steps"] for x in values),
            "native verification")
    # Reconcile measured FULL statistics against submitted verifier batches,
    # including in-flight work that returned after EOS. Never credit it to acceptance.
    submitted = Counter(str(c["width"]) for c in rows(out / dspark_proof.CALLS)
                        if c["phase"].startswith("measured-") and c["draft_tokens"] == 7*c["num_reqs"])
    require(submitted == d["full_graph_counts"] and submitted[str(plan["concurrency"] * 8)] > 0,
            "unexplained or missing target replay")
    info = dict(kind=kind, arm=arm, site=site, index=index, synthetic=synthetic, bus="fake",
                start_sha256=digest(start), worker_sha256=digest(worker), proof_sha256=proof["proof_sha256"],
                full_counts=dict(submitted), recovery_sha256=digest(recovery), stream_sha256=digest(answers),
                warmup_count=3, outputs={key: digest(answer) for group, result in zip(groups, answers, strict=True)
                                        for key, answer in zip(group, result, strict=True)})
    info["batches"] = []
    for group, lengths, frames, metrics, counts in values:
        info["batches"].append(dict(cases=group, lengths=lengths, finish=[f["finish"] for f in frames],
                                    counts={k: counts[k] for k in COUNTS}, metrics=metrics))
    # Include the warmup acceptance series in equivalence, but exclude its latency.
    info["warmup_counts"] = []
    for phase in pair.phases(groups)[:3]:
        snapshots = [spec_bench.metrics((out / f"{phase}-{s}.prom").read_text(), True) for s in ("before", "after")]
        counters = pair.delta(*snapshots, 1, True)
        info["warmup_counts"].append({k: counters[k] for k in COUNTS})
    return info


def check_counts(c):
    require(all(type(c[k]) is int and c[k] >= 0 for k in COUNTS), "missing or invalid counter")
    pos = [c[f"pos{i}"] for i in range(7)]
    require(c["steps"]*7 == c["proposed"] == c["verified"] > 0 and c["steps"] >= pos[0]
            and pos == sorted(pos, reverse=True) and sum(pos) == c["accepted"], "inconsistent K=7")
    return [c[k] for k in COUNTS]


def check_records(records, sites, candidate, repeats, *, synthetic=False, complete=True):
    """Validate each prefix before admitting the next engine. Raw receipts checked separately."""
    expected = list(schedule(candidate))
    require(len(records) <= len(expected) and (not complete or len(records) == len(expected)), "incomplete jobs")
    require(repeats in (3, 5) and len(set(sites.values())) == len(sites), "unmatched sites or repeats")
    seen, same, outputs = set(), {}, {}
    for row, triple in zip(records, expected):
        kind, arm, i = triple
        require((row["kind"], row["arm"], row["index"]) == triple and row["synthetic"] is synthetic
                and row["site"] == sites[arm] and re.fullmatch("[0-9a-f]{64}", sites[arm]), "source, order or site")
        if kind == "probe":
            require(row["cases"] == 14 and re.fullmatch("[0-9a-f]{64}", row["probe_sha256"])
                    and same.setdefault("bits", row["probe_sha256"]) == row["probe_sha256"], "intermediate bits")
            continue
        start = row["start_sha256"]
        require(re.fullmatch("[0-9a-f]{64}", start) and start not in seen and row["warmup_count"] == 3
                and row["bus"] and same.setdefault("bus", row["bus"]) == row["bus"], "reused start, bus or warmup")
        seen.add(start)
        for key in ("worker_sha256", "proof_sha256", "recovery_sha256", "stream_sha256"):
            require(re.fullmatch("[0-9a-f]{64}", row[key]), "missing evidence " + key)
        require(same.setdefault("recovery", row["recovery_sha256"]) == row["recovery_sha256"], "recovery")
        profile = kind in ("profile", "profile2")
        require(profile == ("trace_sha256" in row), "instrumented timing or missing profile")
        if profile:
            require(re.fullmatch("[0-9a-f]{64}", row["trace_sha256"]), "profile digest")
            steps = row["target_replays" if kind == "profile" else "traced_steps"]
            require(steps > 0 and (kind != "profile2" or row["width16"] > 0), "profile replay")
            require(row["kernel_counts"] == fixed.expected_counts(arm, steps), "actual kernel dispatch")
        if kind in ("fixed", "profile"):
            c = row["counters"]
            require(row["full_counts"] == {"8": c["steps"] + row["retired_slots"]}
                    and row["live_draft_replays"] > 0 and row["prompt_sha256"] == fixed.PROMPTS[i]
                    and row["combined"] is (arm != "control") and row["fusion_enabled"] is (arm != "control"),
                    "fixed replay, input or selection")
            identity = [row["stream_sha256"], check_counts(c)]
            if not synthetic:
                require(identity == [FIXED_STREAMS[i], FIXED_COUNTS[i]], "changed fixed IDs or acceptance")
            key = ("fixed", i)
        else:
            width = 1 if kind == "c1" else 2
            require(len(row["outputs"]) == 12 and row["full_counts"].get(str(8*width), 0) > 0, "native replay")
            for name, h in row["outputs"].items():
                require(outputs.setdefault(name, h) == h, "output ID or stop changed")
            identity = [row["stream_sha256"], *[check_counts(c) for c in row["warmup_counts"]]]
            require(len(row["warmup_counts"]) == 3 and len(row["batches"]) == 12*repeats//width,
                    "missing native pairs")
            for batch in row["batches"]:
                require(len(batch["cases"]) == len(batch["finish"]) == len(batch["lengths"]) == width,
                        "incomplete batch")
                identity.append([batch["cases"], batch["lengths"], batch["finish"], check_counts(batch["counts"])])
            if not synthetic:
                require(digest(row["outputs"]) == ANSWERS, "changed application answers or stops")
                n = 12 // width
                for start_at in range(0, len(row["batches"]), n):
                    counts = [check_counts(b["counts"]) for b in row["batches"][start_at:start_at+n]]
                    require(digest(counts) == NATIVE_COUNTS[width], "changed application acceptance")
            key = ("native", width)
        require(same.setdefault(key, identity) == identity, "ID, stop or acceptance mismatch")
        if not profile:
            require(kind != "fixed" or len(row["batches"]) == 5, "incomplete fixed pairs")
            for b in row["batches"]:
                require(all(0 < b["metrics"][k] < math.inf for k in
                            ("ttft_s", "total_s", "decode_tps", "throughput_tps", "peak_hbm_bytes")), "bad timing")


def compare(records, sites, candidate, repeats, *, synthetic=False):
    check_records(records, sites, candidate, repeats, synthetic=synthetic)
    result = dict(diagnostic=True, qualified=False, synthetic=synthetic, candidate=candidate,
                  baseline=PAIRS[candidate][0], repeats=repeats, sites=sites)
    if synthetic:
        return dict(result, verified_jobs=len(records), execution_authorized=False)
    return dict(result, **measurements(records))


def measurements(records):
    """Aggregate already checked pairs. Intervals describe repeated blocks only."""
    result = {}
    for kind in TIMINGS:
        starts = [r for r in records if r["kind"] == kind]
        a, b = [starts[0], starts[3]], starts[1:3]
        def aggregate(engine):
            events = [batch for r in engine for batch in r["batches"]]
            counts = Counter()
            for r in engine:
                for c in ([r["counters"]] if kind == "fixed" else [x["counts"] for x in r["batches"]]):
                    counts.update({k: c[k] for k in COUNTS})
            return dict(median={k: median(x["metrics"][k] for x in events) for k in
                                ("total_s", "ttft_s", "throughput_tps", "decode_tps")},
                        peak_hbm_bytes=max(x["metrics"]["peak_hbm_bytes"] for x in events),
                        counters=dict(counts), acceptance=counts["accepted"]/counts["proposed"])
        blocks = []
        for left, right in zip(a, b, strict=True):
            for x, y in zip(left["batches"], right["batches"], strict=True):
                v, w = x["metrics"], y["metrics"]
                blocks.append(dict(cases=x["cases"], engine=left["index"], finish=x["finish"],
                                   total=v["total_s"]/w["total_s"], decode=w["decode_tps"]/v["decode_tps"],
                                   ttft_ratio=w["ttft_s"]/v["ttft_s"], throughput=w["throughput_tps"]/v["throughput_tps"]))
        summary = dict(control=aggregate(a), candidate=aggregate(b), pairs=len(blocks), blocks=blocks)
        summary["peak_ratio"] = summary["candidate"]["peak_hbm_bytes"] / summary["control"]["peak_hbm_bytes"]
        summary["by_workload"] = {key: median(x["total"] for x in blocks if "+".join(x["cases"]) == key)
                                  for key in sorted({"+".join(x["cases"]) for x in blocks})}
        for metric in ("total", "decode", "ttft_ratio", "throughput"):
            ratios = [x[metric] for x in blocks]
            rng = random.Random(97)
            sample = sorted(median(rng.choices(ratios, k=len(ratios))) for _ in range(2000))
            summary[metric] = dict(median=median(ratios), ci95=[sample[49], sample[1949]],
                                   by_start=[median(x[metric] for x in blocks if x["engine"] == i) for i in (0, 1)])
        if kind == "fixed":
            summary["numeric_screen_only"] = (summary["decode"]["median"] >= 1.05
                and summary["decode"]["ci95"][0] > 1 and summary["ttft_ratio"]["median"] <= 1.05
                and summary["peak_ratio"] <= 1.05)
        result[kind] = summary
    return result


def check_components(data, config):
    arm = config["candidate"]
    name = "prepare" if arm == "A" else "sum8"
    require(data["arm"] == arm and data["site"] == config["sites"][arm] and data["seed"] == 7128,
            "component build")
    expected = [(f, n) for f in ("nvfp4", "mxfp8") for n in (8, 64, 128)]
    for row, case in zip(data["results"], expected, strict=True):
        require((row["format"], row["rows"]) == case and row["component"] == name and row["bits_equal"] is True
                and len(row["pairs_ms"]) == 20 and all(0 < b[k] < math.inf for b in row["pairs_ms"]
                for k in ("base", "test")), "component parity or samples")
    return data
