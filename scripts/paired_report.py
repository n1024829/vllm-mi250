"""Read-only Mini pair reporting. Run with the verified checkout and tests on PYTHONPATH.

Guest: paired_report.py raw RUN --build SITE_SHA256
Desktop: paired_report.py check FINAL_ZIP SUMMARY_JSON --build SITE_SHA256
Only raw mode verifies token IDs, recovery, deployment and the original live gates.
Check mode verifies the guest summary against the linked, redacted aggregate evidence.
"""

import argparse
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path
from statistics import median

from cdna2 import dspark, oracle, spec_bench
from cdna2.io import digest, read, rows, sha
from scripts import dspark_device as device

# Pinned tokenizer, add_special_tokens=False, bench.prompt repetition, cdna2.io.digest.
# Also checked against the earlier short_pair receipts in the same prompt order.
PROMPTS = ("cb1525287feec61b8789bac380fb588bd60e8f92eb9cabd6c8ce6afc21e1cf87",
           "1f0855d948c4c6da4c5aacca7ddd5005396ad6fc0eee44f73ec92c22ca3da0b2")
ORDER = (("none", 0), ("dspark", 0), ("dspark", 1), ("none", 1))
JOBS = ("smoke", "eager", "graph")
METHODS = ("none", "dspark")
MTP = dict(target_revision=dspark.REVISION, tensors=54, **dspark.assets()[dspark.WEIGHT])


class Refusal(ValueError):
    """Only fixed messages from this module may appear on stdout."""


def need(ok, reason):
    if not ok:
        raise Refusal(reason)


def checksum(value):
    return isinstance(value, str) and re.fullmatch("[0-9a-f]{64}", value)


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def unique(pairs):
    data = dict(pairs)
    need(len(data) == len(pairs), "duplicate evidence field")
    return data


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique)


def verify_private(run, build):
    """Delegate all fixed gates to the verified extraction before exposing any metrics."""
    base = run / "results"
    need((run / "complete").is_file() and sha(run / "status.json") == sha(base / "status.json"),
         "unfinished or mismatched queue")
    state = read(run / "status.json")
    for job in device.PREREQUISITES:
        need(state[job]["log"] == sha(run / "logs" / (job + ".log")), "job log changed")
    # This verifies the ordinary status chain, original controls, raw smoke,
    # every measured counter against Prometheus and graph logs against eager.
    device.admission(base, build, MTP)
    seen, streams = set(), {}
    recovery = None
    for job in JOBS:
        smoke = job == "smoke"
        order = ORDER[:2] if smoke else ORDER
        log = (run / "logs" / (job + ".log")).read_text(encoding="utf-8", errors="replace")
        actual = [s for s in log.splitlines() if s.startswith("Starting ") and " for prompt " in s]
        need(actual == [f"Starting {arm} for prompt {i}" for arm, i in order], "wrong launch order")
        root = base / job
        need({p.name for p in root.iterdir() if p.is_dir()} == {f"{a}-{i}" for a, i in order},
             "missing or extra launch")
        for arm, i in order:
            path = root / f"{arm}-{i}"
            dispatch = read(path / "dispatch.json")
            worker, = dispatch["workers"]
            cmd = read(path / "server-command.json")
            need(worker["rank"] == 0 and worker["rocr"] == "0" and "MI210" in worker["device_name"]
                 and worker["vllm"].split("+")[0] == "0.35.0" and worker["kv"] == "bfloat16"
                 and worker["method"] == arm and dispatch["start_id"] and dispatch["start_id"] not in seen
                 and cmd[cmd.index("--max-model-len")+1] == "4096"
                 and cmd[cmd.index("--max-num-batched-tokens")+1] == "512"
                 and "--no-enable-prefix-caching" in cmd, "worker, launch or scheduler changed")
            seen.add(dispatch["start_id"])
            current = spec_bench.checked_recovery(path)
            if recovery is None:
                recovery = current
            need(recovery == current, "recovery or slot order mismatch")
            requests = rows(path / "warmups.jsonl") + rows(path / "requests.jsonl")
            need(len(requests) == (1 if smoke else 8), "warmup or measurement count")
            for row in requests:
                ids = row["output_token_ids"]
                need(digest(row["prompt_token_ids"]) == PROMPTS[i]
                     and all(type(x) is int and 0 <= x < oracle.vocab_size() for x in ids),
                     "wrong fixed prompt or invalid output")
                need(streams.setdefault(i, ids) == ids, "greedy IDs changed across starts or modes")


def draft_counts(receipt, calls, mode, blocks, steps):
    phases = ["recovery"] + ([] if blocks == 1 else ["warmup-3", "warmup-2", "warmup-1"])
    phases += [f"measured-{i}" for i in range(blocks)]
    groups = receipt["by_phase"]
    # The public exporter removes the recovery key from the phase rollup,
    # but retains each call's phase, geometry, execution mode and sequence.
    need(receipt["mode"] == mode and receipt["steps"] == steps
         and set(groups) - {"startup", "recovery"} == set(phases[1:]), "wrong draft phases")
    serial = dict.fromkeys(phases, 0)
    observed = []
    for seq, call in enumerate(calls):
        phase = call["phase"]
        need(call["seq"] == seq and call["query_width"] == 8, "missing or reordered draft calls")
        if not observed or observed[-1] != phase:
            observed.append(phase)
        if (phase in serial and call["execution"] == mode and call["width"] == 8
                and call["num_reqs"] == 1 and call["scheduled"] == [8] and call["draft_tokens"] == 7
                and call["is_prefilling"] == [False] and call["decode_graph_eligible"] is True):
            serial[phase] += 1
    need(observed in (phases, ["startup", *phases]) and min(serial.values()) > 0, "missing live draft phase")
    for phase in phases:
        if phase not in groups:  # Redacted recovery only.
            continue
        group = groups[phase]
        other = "eager" if mode == "decode-graph" else "decode-graph"
        need(group["serial/" + mode] == serial[phase] and not any(group.get(k + "/" + other, 0)
             for k in ("serial", "batched", "mixed")), "wrong live draft counts or fallback")
    need(sum(serial[f"measured-{i}"] for i in range(blocks)) == receipt["measured_serial"] >= max(steps, blocks),
         "insufficient measured draft calls")
    return serial


def metrics(measured, counters, peaks, spec):
    result = dict(counters=counters, peak_hbm_bytes=max(peaks),
                  median_decode_tps=median(1/r["tpot_s"] for r in measured),
                  median_ttft_s=median(r["ttft_s"] for r in measured),
                  median_total_s=median(r["end"]-r["start"] for r in measured),
                  mean_prefill_s=counters["prefill_sum"]/len(measured),
                  mean_decode_s=counters["decode_sum"]/len(measured))
    if spec:
        result.update(acceptance=counters["accepted"]/counters["proposed"],
                      accepted_per_step=counters["accepted"]/counters["steps"],
                      acceptance_by_position=[counters[f"pos{i}"]/counters["steps"] for i in range(7)])
    return result


def aggregate(load, original_hash, build):
    """Same metric calculations on raw files and the allowlisted redacted subset."""
    hashes = {}

    def get(name):
        name_hash = original_hash(name)
        need(checksum(name_hash), "missing raw file binding")
        hashes[name] = name_hash
        raw = load(name)
        if name.endswith(".jsonl"):
            return [parse(line) for line in raw.splitlines() if line]
        return parse(raw)

    state = get("status.json")
    need(all(state[j]["state"] == "pass" and state[j]["code"] == 0 for j in device.PREREQUISITES),
         "failed or incomplete prerequisites")
    result = dict(schema_version=1, diagnostic=True, build_sha256=build, modes={})
    previous = max(state[j]["end"] for j in device.PREREQUISITES if j not in JOBS)
    for job in JOBS:
        smoke, graph = job == "smoke", job == "graph"
        mode = "decode-graph" if graph else "eager"
        blocks, order = (1, ORDER[:2]) if smoke else (5, ORDER)
        task = state[job]
        need(previous <= task["start"] < task["end"], "wrong job chronology")
        previous = task["end"]
        report = get(job + "/result.json")
        need(report["gates_passed"] is True and report["greedy_parity"] is True and report["mode"] == mode,
             "incomplete benchmark result")
        arms = {arm: dict(measured=[], peaks=[], counters=[], replay=[], samples=0) for arm in METHODS}
        last_sample = task["start"]
        for arm, index in order:
            spec = arm == "dspark"
            path = f"{job}/{arm}-{index}/"
            data = arms[arm]
            dispatch = get(path + "dispatch.json")
            need(dispatch["method"] == arm and dispatch["engine"] == index and dispatch["prefix_cache"] is False,
                 "dispatch mismatch")
            get(path + "isolation.json")
            samples = get(path + "hbm.jsonl")
            peak = 0
            for sample in samples:
                gpu, = sample["hbm_devices"]
                v, stamp = gpu["used_bytes"], sample["time"]
                need(type(v) is int and v >= 0 and finite(stamp) and last_sample <= stamp <= task["end"],
                     "bad memory samples or launch order")
                last_sample, peak = stamp, max(peak, v)
            need(peak > 0, "missing peak HBM")
            data["peaks"].append(peak)
            data["samples"] += len(samples)
            counters = get(path + "counters.json")
            # A second check of the measured deltas, including all seven position counts.
            need(spec_bench.delta(dict.fromkeys(counters, 0), counters, blocks, spec) == counters,
                 "invalid measured counters")
            expected = {"prefill_count", "prefill_sum", "decode_count", "decode_sum"}
            if spec:
                expected.update(spec_bench.COUNTERS)
                expected.update(f"pos{i}" for i in range(7))
            need(set(counters) == expected and all(finite(v) and (key.endswith("_sum") or type(v) is int)
                 for key, v in counters.items()), "unexpected counters")
            start = report[arm]["starts"][index]
            need(start["peak_hbm_bytes"] == peak and start["counters"] == counters, "start summary changed")
            data["counters"].append(counters)
            replay = {}
            if graph:
                g = get(path + "graphs.json")
                width, minimum = (8, max(blocks, counters["steps"])) if spec else (1, blocks*127)
                count = g["full_counts"][str(width)]
                need(dispatch["graph_replay_verified"] is True and dispatch["full_graph_counts"] == g["full_counts"]
                     and g["target_width"] == width and g["minimum"] == minimum
                     and type(count) is int and count >= minimum, "missing target replay")
                replay.update(full_width=width, full_count=count, minimum=minimum)
            if spec:
                verify = get(path + "draft-verification.json")
                calls = path + "draft-calls.jsonl"
                need(verify["calls_sha256"] == original_hash(calls), "draft call evidence changed")
                replay["live_serial_calls"] = draft_counts(verify, get(calls), mode, blocks, counters["steps"])
            data["replay"].append(replay)
            timed = get(path + "requests.jsonl")
            warmups = [] if smoke else get(path + "warmups.jsonl")
            need(len(timed) == blocks and len(warmups) == (0 if smoke else 3), "incomplete streams")
            last_end = None
            for block, row in enumerate(warmups + timed, -len(warmups)):
                need(row["engine"] == index and row["block"] == block and row["concurrency"] == 1
                     and row["input_tokens"] == 1024 and row["output_tokens"] == 128 and row["done"] is True
                     and row["status"] == "pass" and row["first_event_tokens"] == 1
                     and all(finite(row[k]) for k in ("start", "end", "ttft_s", "tpot_s"))
                     and (last_end is None or row["start"] >= last_end)
                     and min(row["ttft_s"], row["tpot_s"]) > 0
                     and row["ttft_s"] + 127*row["tpot_s"] <= row["end"]-row["start"] + 1e-9,
                     "incomplete, overlapping or reordered serial streams")
                last_end = row["end"]
            data["measured"].extend(timed)
        if smoke:
            need(report["paired_decode_speedup"] is None and task["detail"]["paired_ratio"] is None,
                 "smoke cannot claim speed")
            result["smoke"] = dict(greedy_parity=True, recovery=True,
                                   live_serial_calls=arms["dspark"]["replay"][0]["live_serial_calls"])
            continue
        ratios = [a["tpot_s"]/b["tpot_s"] for a, b in zip(arms["none"]["measured"],
                                                          arms["dspark"]["measured"], strict=True)]
        ratio = median(ratios)
        need(ratio == report["paired_decode_speedup"] == report["dspark"]["paired_decode_speedup"]
             == task["detail"]["paired_ratio"], "paired speedup mismatch")
        summary = dict(launch_order=[f"{a}-{i}" for a, i in order], paired_decode_speedup=ratio,
                       identical_warmups=6, identical_timed=10, greedy_parity=True, both_slot_orders=True,
                       recovery_starts=4, suffix_recovered=True)
        for arm, data in arms.items():
            totals = {k: sum(c[k] for c in data["counters"]) for k in data["counters"][0]}
            stats = metrics(data["measured"], totals, data["peaks"], arm == "dspark")
            need(all(report[arm][k] == v for k, v in stats.items()), "benchmark aggregate mismatch")
            if arm == "dspark":
                need(all(report[k] == stats[k] for k in ("acceptance", "accepted_per_step")),
                     "top-level acceptance mismatch")
            summary[arm] = dict(stats, timed=10, warmups_excluded=6, starts=2,
                                hbm_samples=data["samples"], replay_by_start=data["replay"])
        result["modes"][mode] = summary
    result.update(cross_mode_parity=True, raw_files_sha256=digest(hashes),
                  result_sha256={j: hashes[j + "/result.json"] for j in JOBS}, status_sha256=hashes["status.json"])
    return result


def raw(run, build):
    need(checksum(build), "expected verified site digest")
    verify_private(run, build)
    root = run / "results"
    return aggregate(lambda name: (root / name).read_bytes(), lambda name: sha(root / name), build)


def check(path, summary, build):
    need(checksum(build) and path.with_suffix(".zip.sha256").read_text().split() == [sha(path), path.name],
         "wrong build or archive sidecar")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        need(len(set(names)) == len(names) and sum(e.file_size for e in archive.infolist()) <= 160 << 20,
             "duplicate or oversized export")
        entries = parse(archive.read("SHA256SUMS.json"))
        need(set(entries) | {"SHA256SUMS.json"} == set(names) and
             all(hashlib.sha256(archive.read(k)).hexdigest() == v for k, v in entries.items()),
             "member checksums")
        index = parse(archive.read("index.json"))
        need(not index["malformed_or_large"] and parse(archive.read("plan.json"))["sites"]["mini-parity"] == build,
             "missing export evidence or wrong site")
        result = aggregate(archive.read, index["raw"].__getitem__, build)
    need(digest(result) == digest(parse(summary.read_bytes())), "summary differs from redacted evidence")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True)
    parser.add_argument("action", choices=("raw", "check"))
    parser.add_argument("path", type=Path)
    parser.add_argument("summary", type=Path, nargs="?")
    args = parser.parse_args(argv)
    try:
        need((args.action == "check") == (args.summary is not None), "expected summary only for check")
        data = raw(args.path, args.build) if args.action == "raw" else check(args.path, args.summary, args.build)
        print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
        return 0
    except Exception as exc:
        # Validation errors in the harness may include private paths, messages, IDs or model text.
        reason = str(exc) if isinstance(exc, Refusal) else "missing or inconsistent private evidence or export"
        print(json.dumps(dict(status="refused", reason=reason)))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
