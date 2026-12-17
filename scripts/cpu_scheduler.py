"""Plan or review the reversed 8K Mini scheduler scan. No device or server operations."""

import argparse
import hashlib
import json
import math
import re
import zipfile
from pathlib import Path

from cdna2 import serve
from cdna2.io import digest, sha
from scripts.mi210 import prefill_scan as scan

REPEAT = (512, 4096, 2048, 8192)


def need(ok, message):
    if not ok:
        raise ValueError(message)


def checksum(value):
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


def positive(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def unique(pairs):
    obj = dict(pairs)
    need(len(obj) == len(pairs), "duplicate JSON key")
    return obj


def profile(budget):
    trial, length = scan.profile(budget, False)
    effective = dict(mode=trial["mode"], method="none", tp=trial["tp"], world_size=1, kv="bfloat16",
                     max_num_batched_tokens=budget, max_num_seqs=trial["max_seqs"],
                     max_model_len=length, prefix_cache=trial["prefix_cache"])
    return dict(name=f"budget{budget}", fresh_server=True, effective=effective,
                request_sha256=digest(serve.serve_command(trial, max_model_len=length)))


def plan(build_sha256):
    need(checksum(build_sha256), "need one build SHA-256")
    requests = [dict(block=b, phase="warmup" if b < 0 else "measured", prompt_tokens=n,
                     generated=scan.GENERATE) for b, n in scan.schedule(False)]
    return dict(execution_authorized=False, build_sha256=build_sha256, site="Mini parity", clients=1,
                reuse_kernel_cache=True, sample_interval_s=1, prompt_index=0, requests_per_launch=requests,
                launches=[profile(budget) for budget in REPEAT])


def archive(path, audit, names):
    """Read the redacted final export in memory. Server directory indices do not indicate launch order."""
    meta = audit["archives"]["final"]
    need(path.stat().st_size == meta["bytes"] and sha(path) == meta["sha256"]
         and path.with_suffix(".zip.sha256").read_text().split() == [meta["sha256"], path.name],
         "archive or sidecar changed")
    with zipfile.ZipFile(path) as z:
        def data(name):
            return json.loads(z.read(name), object_pairs_hook=unique)

        files = z.namelist()
        need(len(files) == len(set(files)) and sum(x.file_size for x in z.infolist()) <= 160 << 20,
             "duplicate or oversized archive")
        manifest = data("SHA256SUMS.json")
        need(len(manifest) == meta["members"] and set(files) == set(manifest) | {"SHA256SUMS.json"}
             and all(hashlib.sha256(z.read(n)).hexdigest() == h for n, h in manifest.items()),
             "member inventory or digest changed")
        seen = set()
        for name in files:
            if not name.endswith("/receipt.json"):
                continue
            report = data(name)
            key = f"budget{report['chunk_budget']}"
            need(key in names and key not in seen and digest(report) == digest(audit[key]), "receipt mismatch")
            seen.add(key)
            server = name.removesuffix("receipt.json")
            dispatch, worker = data(server + "dispatch.json"), data(server + "worker-0.json")
            need(dispatch["method"] == worker["method"] == "none" and dispatch["prefix_cache"] is False
                 and dispatch["workers"] == [worker] and type(worker["rank"]) is int and worker["rank"] == 0,
                 "wrong worker or dispatch")
        status = data("status.json")
        need(seen == set(status) == set(names), "missing launch")
        samples = [json.loads(line, object_pairs_hook=unique) for line in z.read("telemetry.jsonl").splitlines()]
    need(len(samples) == audit["health"]["count"] and all(row["job"] in status for row in samples),
         "unaccounted memory samples")
    coverage = {}
    end = None
    for name in names:
        job = status[name]
        start, stop = job["start"], job["end"]
        need(job["state"] == "pass" and type(job["code"]) is int and job["code"] == 0
             and positive(start) and positive(stop)
             and (end is None or end <= start) and round(stop-start, 2) == audit["jobs"][name]["duration_s"],
             "wrong launch order, duration or status")
        end = stop
        rows = [s for s in samples if s["job"] == name]
        times = [start, *(s["time"] for s in rows), stop]
        gaps = [b-a for a, b in zip(times, times[1:])]
        need(len(rows) >= 2 and all(positive(t) for t in times) and min(gaps) >= 0 and max(gaps) <= 2
             and all(g > 0 for g in gaps[1:-1]),
             "gap in one-second sampling or sample outside launch")
        used = [s["hbm_devices"][0]["used_bytes"] for s in rows if len(s["hbm_devices"]) == 1]
        need(len(used) == len(rows) and all(type(x) is int and x > 0 for x in used)
             and max(used) == audit["jobs"][name]["peak_sampled_bytes"], "wrong sampled peak")
        coverage[name] = dict(samples=len(rows), max_gap_s=max(gaps))
    return coverage


def sweep(audit, order, export, launches):
    names = [f"budget{b}" for b in order]
    need(audit["expected"] == names and set(audit["jobs"]) == set(names)
         and {k for k in audit if k.startswith("budget")} == set(names)
         and audit["states"] == {"pass": len(order)}, "incomplete, mixed or reordered sweep")
    reports = [audit[n] for n in names]
    need(checksum(reports[0]["build_sha256"]), "invalid build digest")
    for name, budget, report in zip(names, order, reports):
        job = audit["jobs"][name]
        need(job["state"] == "pass" and type(job["code"]) is int and job["code"] == 0
             and positive(job["duration_s"]) and type(job["peak_sampled_bytes"]) is int
             and job["peak_sampled_bytes"] > 0, "failed job or missing launch peak")
        need(report["chunk_budget"] == budget and type(report["length"]) is int
             and report["length"] == 8320 and report["diagnostic"] is True
             and report["graph_replay_verified"] is True and type(report["full_graph_counts"]["1"]) is int,
             "wrong setting or skipped replay")
        need(sum(c["elapsed"] for c in report["checks"]) <= job["duration_s"] + .005,
             "serial requests exceed rounded job duration")
        for c in report["checks"]:
            need(checksum(c["generated_sha256"]) and checksum(c["prompt_sha256"])
                 and all(type(c[k]) is int for k in ("prompt_tokens", "generated", "block", "token_events"))
                 and all(positive(c[k]) for k in ("elapsed", "ttft_s", "tpot_s"))
                 and c["ttft_s"] + c["tpot_s"] * (scan.GENERATE - 1) <= c["elapsed"] + 1e-9,
                 "invalid stream timing or digest")
    rates = scan.compare(reports)  # Includes validate(), command hash, ordered requests and the warmups.
    need(all(x["token_match"] for x in rates), "warmup or measured output changed")
    need("rates" not in audit or digest(audit["rates"]) == digest(rates), "stale reported rates")
    peaks = {b: audit["jobs"][n]["peak_sampled_bytes"] for b, n in zip(order, names)}
    need(max(peaks.values()) == audit["health"]["peak_sampled_bytes"], "inconsistent peak")
    missing, starts = [], set()
    coverage = {}
    if export is None:
        missing.append("ordered status, worker dispatch and per-launch memory samples")
    else:
        coverage = archive(export, audit, names)
    if launches is None:
        missing.append("fresh start digests and observed scheduler, TP and BF16 KV settings")
    else:
        for entry, report, b in zip(launches, reports, order, strict=True):
            need(entry["receipt_sha256"] == digest(report)
                 and digest(entry["effective"]) == digest(profile(b)["effective"]), "effective profile mismatch")
            need(checksum(entry["starts"]) and entry["starts"] not in starts, "invalid or repeated start")
            starts.add(entry["starts"])
    by_key = {(x["chunk_budget"], x["prompt_tokens"]): x for x in rates}
    rows = []
    for x in rates:
        b, n = x["chunk_budget"], x["prompt_tokens"]
        report = audit[f"budget{b}"]
        measured = [c for c in report["checks"] if c["phase"] == "measured" and c["prompt_tokens"] == n]
        row = dict(x, peak_sampled_bytes=peaks[b], warmups=1, measured=len(measured),
                   full_width_one=report["full_graph_counts"]["1"])
        for key in ("ttft_s", "elapsed"):
            values = [c[key] for c in measured]
            row[key + "_range"] = [min(values), max(values)]
        for base in (512, 4096):
            ref = by_key[base, n]
            row[f"vs_{base}"] = dict(ttft_saved_ms=1000*(ref["ttft_s"]-x["ttft_s"]),
                                     ttft_saved_pct=100*(1-x["ttft_s"]/ref["ttft_s"]),
                                     elapsed_saved_ms=1000*(ref["elapsed"]-x["elapsed"]),
                                     decode_tps_delta=x["decode_tps"]-ref["decode_tps"],
                                     peak_bytes_delta=peaks[b]-peaks[base])
        rows.append(row)
    return dict(rows=rows, missing=missing, coverage=coverage), starts


def compare(history, repeat=None, *, history_export=None, repeat_export=None,
            history_launches=None, repeat_launches=None):
    result = dict(status="incomplete", latency_leader=None, adoption_authorized=False)
    try:
        result["history"], starts = sweep(history, scan.BUDGETS, history_export, history_launches)
        if repeat is None:
            result["reason"] = "no reversed sweep"
            return result
        result["repeat"], more = sweep(repeat, REPEAT, repeat_export, repeat_launches)
        need(starts.isdisjoint(more), "reused start across sweeps")
        a, b = history["budget512"], repeat["budget512"]
        need(a["build_sha256"] == b["build_sha256"], "different builds across sweeps")
        for left, right in zip(a["checks"], b["checks"], strict=True):
            need(all(left[k] == right[k] for k in ("prompt_sha256", "generated_sha256")),
                 "different control prompt or output across sweeps")
        if result["history"]["missing"] or result["repeat"]["missing"]:
            result["reason"] = "missing launch evidence"
            return result
        # Separate descriptive observations. A stream is not an independent launch.
        leaders, flags = [], []
        for phase in ("history", "repeat"):
            group = [r for r in result[phase]["rows"] if r["prompt_tokens"] == 8192 and r["chunk_budget"] in REPEAT]
            fastest = min(group, key=lambda x: x["ttft_s"])
            others = [r for r in group if r is not fastest]
            leaders.append(fastest["chunk_budget"])
            if min(r["ttft_s_range"][0] for r in others) <= fastest["ttft_s_range"][1]:
                flags.append(phase + " tied or overlapping first-token ranges")
            result[phase]["tradeoffs"] = dict(
                elapsed_lead_clear=fastest["elapsed_range"][1] < min(r["elapsed_range"][0] for r in others),
                slower_decode_vs_4096=fastest["vs_4096"]["decode_tps_delta"] < 0,
                higher_peak_vs_4096=fastest["vs_4096"]["peak_bytes_delta"] > 0)
        if leaders[0] != leaders[1]:
            flags.append("inconsistent first-token leaders")
        if flags:
            result.update(status="inconclusive", reason=", ".join(flags))
        else:
            result.update(status="consistent_ttft_lead", latency_leader=leaders[0])
    except ValueError as exc:
        result.update(status="invalid", reason=str(exc))
    except (TypeError, KeyError, IndexError, AttributeError, OSError, OverflowError, zipfile.BadZipFile):
        result.update(status="invalid", reason="missing or malformed sweep evidence")
    return result


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    sub.add_parser("plan").add_argument("--build-sha256", required=True)
    review = sub.add_parser("compare")
    for name in ("history", "repeat"):
        review.add_argument("--" + name, type=Path, required=name == "history")
        review.add_argument("--" + name + "-export", type=Path)
        review.add_argument("--" + name + "-launches", type=Path)
    args = vars(cli.parse_args(argv))
    try:
        if args.pop("action") == "plan":
            output = plan(**args)
        else:
            output = compare(**{k: p if p is None or k.endswith("_export") else
                                json.loads(p.read_text(encoding="utf-8"), object_pairs_hook=unique)
                                for k, p in args.items()})
    except (OSError, ValueError):
        output = dict(status="invalid", latency_leader=None, reason="unreadable evidence or invalid plan")
    print(json.dumps(output, indent=2, sort_keys=True, allow_nan=False))
    return int(output.get("status") in ("invalid", "incomplete"))


if __name__ == "__main__":
    raise SystemExit(main())
