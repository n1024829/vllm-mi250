"""Offline reports and checksum-verified exports."""
import csv
import hashlib
import html
import io
import math
import os
import random
import statistics
import tempfile
import zipfile
from pathlib import Path

from .campaign import completed
from .redact import PUBLIC, clean, include
from .io import atomic, canonical, read, rows, save, sha
from .isolation import GEOMETRIES, PAIRS
from .telemetry import summarize


def median(values):
    return statistics.median(values) if values else None


def request_groups(data):
    groups = {}
    for row in data:
        key = (row["input_tokens"], row["concurrency"])
        groups.setdefault(key, []).append(row)
    return groups


def cohort_valid(batch, size):
    from .bench import valid_stream
    try:
        return (len(batch) == size and size > 0
                and len({r["prompt_id"] for r in batch}) == size
                and len({tuple(r["prompt_token_ids"]) for r in batch}) == size
                and all(r["status"] == "pass" and r["done"] and r["finish_reason"] == "length"
                        and r["output_tokens"] == len(r["output_token_ids"]) == 128
                        and r["input_tokens"] == len(r["prompt_token_ids"])
                        and r["first_event_tokens"] == 1 and valid_stream(r) for r in batch)
                and max(r["first"] for r in batch) < min(r["last"] for r in batch))
    except (TypeError, KeyError, ValueError):
        return False


def request_metrics(data):
    output = []
    for (length, concurrency), group in sorted(request_groups(data).items()):
        successes = [r for r in group if r["status"] == "pass"]
        cohorts = {}
        for row in group:
            cohorts.setdefault((row.get("engine", 0), row["block"]), []).append(row)
        throughput, partial = [], []
        for block in cohorts.values():
            duration = max(r["end"] for r in block) - min(r["start"] for r in block)
            if duration > 0 and math.isfinite(duration) and any(r["status"] == "pass" for r in block):
                valid = cohort_valid(block, concurrency) if concurrency > 1 else len(block) == 1
                dest = throughput if valid else partial
                dest.append(sum(r["output_tokens"] or 0 for r in block if r["status"] == "pass") / duration)
        output.append({"input_tokens": length, "concurrency": concurrency, "requests": len(group),
                       "successes": len(successes), "success_fraction": len(successes) / len(group),
                       "ttft_ms": median([r["ttft_s"] * 1000 for r in successes if r["ttft_s"] is not None]),
                       "decode_tps": median([1 / r["tpot_s"] for r in successes if r["tpot_s"] and r["tpot_s"] > 0]),
                       "failed_requests": len(group)-len(successes), "complete_cohorts": len(throughput),
                       "incomplete_cohorts": len(cohorts)-len(throughput),
                       "cohort_success_fraction": len(throughput) / len(cohorts),
                       "cohort_status": "complete" if len(throughput) == len(cohorts) else "incomplete",
                       "partial_tps": median(partial), "complete_only_tps": median(throughput),
                       "aggregate_tps": median(throughput) if len(throughput) == len(cohorts) else None})
    return output


def paired(base, candidate):
    def collect(data):
        blocks = {}
        for row in data:
            if (row["status"] == "pass" and row["concurrency"] == 1 and row["input_tokens"] == 1024
                    and row["tpot_s"] and row["tpot_s"] > 0 and row["ttft_s"] is not None):
                key = (row.get("engine", 0), row["block"], row["prompt_id"], row["input_tokens"],
                       row["output_tokens"], tuple(row.get("prompt_token_ids", [])))
                if key in blocks:
                    return {}
                blocks[key] = row
        return blocks
    old, new = collect(base), collect(candidate)
    keys = sorted(old.keys() & new.keys())
    if old.keys() != new.keys():
        return {"pairs": 0}
    # Resample independent blocks, not multiple requests from one cohort.
    grouped = {}
    for key in keys:
        grouped.setdefault(key[:2], []).append(old[key]["tpot_s"] / new[key]["tpot_s"])
    ratios = [median(values) for values in grouped.values()]
    ratios_ttft = [new[k]["ttft_s"] / old[k]["ttft_s"] for k in keys if old[k]["ttft_s"] > 0]
    if not ratios:
        return {"pairs": 0}
    rng = random.Random(97)
    boot = sorted(median(rng.choices(ratios, k=len(ratios))) for _ in range(2000))
    return {"pairs": len(ratios), "ratio": median(ratios), "range_low": min(ratios), "range_high": max(ratios),
            "ci_low": boot[49], "ci_high": boot[1949], "ttft_ratio": median(ratios_ttft)}


def evidence_gap(item):
    trial = item["trial"]
    dispatch = item.get("dispatch") or {}
    engines = dispatch.get("engines", [])
    if trial.get("mode") == "graph" and dispatch.get("graph_replay_verified") is not True:
        return "graph replay unverified"
    if trial.get("screen") or trial.get("runtime") != "plugin":
        return "screen or legacy control only"
    if len(engines) < 2 or len({e.get("server_pid") for e in engines}) != len(engines):
        return "fresh engine records missing"
    for index, engine in enumerate(engines):
        if (engine.get("engine") != index or engine.get("prefix_cache") != trial["prefix_cache"]
                or engine.get("mode_requested") != trial["mode"]):
            return "mismatched engine configuration"
        workers = engine.get("workers", [])
        if ([w.get("rank") for w in workers] != list(range(trial["tp"]))
                or any(w.get("model") != "cdna2.mini" or w.get("experts") != "cdna2_inkling.moe"
                       or w.get("vllm", "").split("+")[0] != trial["version"]
                       or w.get("loop_passes") != 3 or sum(w.get("visits", [])) != 48
                       or w.get("kv") != "bfloat16" or w.get("activation") != "nvfp4/mxfp8"
                       or w.get("formats") != ["nvfp4"] * 20 + ["mxfp8"] * 4 for w in workers)):
            return "per-rank dispatch missing or changed"
        if trial["mode"] == "graph":
            cells = engine.get("graph_cells", [])
            if not cells or not all(c.get("observed") and c.get("full_graph_counts", {}).get(
                    str(c["concurrency"]), 0) >= 2 for c in cells):
                return "graph replay unverified"
        accuracy = [r for r in item.get("accuracy", []) if r.get("engine") == index]
        if not accuracy or any(r.get("verdict") != "pass" for r in accuracy):
            return "accuracy or isolation failure"
        stages = {r["stage"] for r in accuracy}
        if not trial["prefix_cache"]:
            required = {"A-vs-AB", "A-vs-BA"}
            if index:
                required.add("A-first-vs-after-B")
            if not required <= {r["case"] for r in accuracy if r["stage"] == "greedy_isolation"}:
                return "greedy request isolation evidence missing"
        if not {"independent_teacher_forcing", "independent_greedy", "application", "geometry"} <= stages:
            return "teacher, greedy, application or geometry evidence missing"
        matrix = {(tuple(r["geometry"]), r["repetition"], r["case"]) for r in accuracy
                  if r["stage"] == "isolation" and 0 <= r.get("max_difference", 1) < .10}
        if any((shape, rep, f"{a}-{b}-slot{slot}") not in matrix
               for shape in GEOMETRIES for rep in range(3) for a, b, slot in PAIRS):
            return "incomplete partner isolation matrix"
        requests = [r for r in item["requests"] if r.get("engine") == index]
        if not requests or any(r.get("status") != "pass" or not r.get("done")
                               or len(r.get("prompt_token_ids", [])) != r["input_tokens"]
                               or len(r.get("output_token_ids", [])) != trial["output_tokens"]
                               or r["output_tokens"] != trial["output_tokens"]
                               or not r.get("tpot_s") or r["tpot_s"] <= 0 for r in requests):
            return "incomplete streaming evidence"
    return None


def compare(entry, baseline, simulated):
    current, old = entry["trial"], baseline["trial"]
    result = {"candidate": current["candidate"], "baseline": old["candidate"],
              "model": current["model"], "eligible": False, "runtime": current.get("runtime")}
    for key in ("runtime", "nccl_p2p_disable", "device_family", "image", "version", "prefix_cache", "screen", "shape", "pair", "model", "revision", "format", "gpu_ids", "scope", "fixture_kind", "tp",
                "concurrency", "input_tokens", "output_tokens"):
        if current.get(key) != old.get(key):
            result["reason"] = f"unmatched {key}"
            return result
    result.update(revision=current.get("revision"), scope=current.get("scope"), format=current.get("format"),
                  fixture=current.get("fixture_kind"), evidence=entry.get("evidence"))
    result.update(paired(baseline["requests"], entry["requests"]))
    if entry.get("peak_bytes") and baseline.get("peak_bytes"):
        result["peak_memory_ratio"] = entry["peak_bytes"] / baseline["peak_bytes"]
    if not simulated:
        for item in (entry, baseline):
            gap = evidence_gap(item)
            if gap:
                result["reason"] = gap
                return result
    if any(item["verdict"] in {"failed", "oom", "crash", "timeout"} for item in (entry, baseline)):
        result["reason"] = "correctness or execution failure"
    elif any(any(r.get("verdict") != "pass" for r in item.get("accuracy", [])) for item in (entry, baseline)):
        result["reason"] = "correctness or execution failure"
    elif not simulated:
        result["reason"] = "separate Q0-Q5 evidence review required"
    elif any(item["verdict"] != "pass" for item in (entry, baseline)):
        result["reason"] = "qualification evidence incomplete"
    elif not all(item["independent_reference"] and item["fresh_starts"] >= 2
                 for item in (entry, baseline)):
        result["reason"] = "independent reference or repeated starts missing"
    elif result["pairs"] == 0:
        result["reason"] = "unmatched or missing request blocks"
    elif result["pairs"] < 10:
        result["reason"] = "fewer than ten matched pairs"
    elif (result["ratio"] < 1.05 or result["ci_low"] <= 1 or result["ttft_ratio"] is None
          or result["ttft_ratio"] > 1.05):
        result["reason"] = "decode or TTFT acceptance criterion failed"
    elif entry["peak_bytes"] is None or baseline["peak_bytes"] is None:
        result["reason"] = "peak memory evidence missing"
    elif entry["peak_bytes"] > baseline["peak_bytes"] * 1.05:
        result["reason"] = "peak memory increased by more than 5%"
    else:
        result["eligible"] = True
        result["reason"] = "simulation only" if simulated else "qualified"
    return result


def analyse(run):
    report = run / "report"
    report.mkdir(exist_ok=True)
    manifest = read(run / "manifest.json")
    entries = []
    comparisons = []
    changes = []
    resources, traces = [], []
    baselines = {}
    simulated = manifest["simulated"]
    devices = set()
    items = rows(run / "queue.jsonl")
    for trial in items:
        outcome = completed(run, trial)
        entry = {"trial": trial, "verdict": "pending", "requests": [], "accuracy": [], "components": [],
                 "fresh_starts": 0, "independent_reference": False, "peak_bytes": None,
                 "error": None, "evidence": None, "coverage": None}
        if outcome:
            directory, result = outcome
            entry.update({key: result[key] for key in entry if key in result})
            relative = directory.relative_to(run).as_posix()
            entry.update(evidence=relative, requests=rows(directory / "requests.jsonl"),
                         accuracy=rows(directory / "accuracy.jsonl"), components=rows(directory / "components.jsonl"))
            samples = summarize(rows(directory / "telemetry.jsonl"))
            resources.extend({"trial": trial["id"], "run": trial.get("candidate", trial["kind"]), **s}
                             for s in samples)
            if trial["kind"] == "profile":
                entry["requests"] = []  # Instrumented requests never enter serving curves.
                if (directory / "trace-summary.json").is_file():
                    summary = read(directory / "trace-summary.json")
                    if "phases" in summary:
                        for phase, data in summary["phases"].items():
                            for rank, kernel in enumerate(data["kernels"][:5], 1):
                                traces.append({"trial": trial["id"], "phase": phase, "rank": rank,
                                               "tokens_per_s": data["tokens_per_s"], **kernel})
                    else:
                        traces.append({"trial": trial["id"], **summary})
            if trial["kind"] == "mini" and len(samples) == trial["tp"]:
                entry["peak_bytes"] = sum(s["sampled_peak_bytes"] for s in samples)
            witnesses = sorted(directory.rglob("first-failure.json"))
            if witnesses:
                entry["witness"] = witnesses[0].relative_to(run).as_posix()
                entry["process_mode"] = trial["kind"]
            dispatch = directory / "dispatch.json"
            if dispatch.is_file():
                details = read(dispatch)
                entry["dispatch"] = details
                if trial["kind"] == "device":
                    devices.update(d["name"] for d in details.get("devices", []) if d.get("name"))
                if trial["kind"] == "mini":
                    devices.update(e["device_name"] for e in details.get("engines", []) if e.get("device_name"))
                if entry["peak_bytes"] is None:
                    entry["peak_bytes"] = details.get("peak_bytes")
            if any(row["verdict"] == "failed" for row in entry["accuracy"]):
                entry["verdict"] = "failed"
        entry["metrics"] = request_metrics(entry["requests"])
        entries.append(entry)
        name = trial.get("candidate")
        pair = trial.get("pair")
        if pair and name in {"eager", "baseline"}:
            baselines[pair] = entry
        elif pair and entry["verdict"] != "pending":
            if pair in baselines:
                comparisons.append(compare(entry, baselines[pair], simulated))
            else:
                comparisons.append({"candidate": name, "model": trial["model"], "eligible": False,
                                    "reason": "no matched baseline"})
    if len(devices) > 1:
        raise ValueError("Refusing to pool different accelerator products")
    device = "simulation" if simulated else next(iter(devices), "unverified gfx90a")
    eligible = sorted((item for item in comparisons if item["eligible"]),
                      key=lambda item: item["ratio"], reverse=True)
    failures = [{"trial": item["trial"]["id"], "model": item["trial"]["model"], "verdict": item["verdict"],
                 "runtime": item["trial"].get("runtime"),
                 "reason": item["error"], "witness": item.get("witness"), "process_mode": item.get("process_mode"), "first_accuracy_failure": next(
                     (row["case"] for row in item["accuracy"] if row["verdict"] == "failed"), None),
                 "evidence": item["evidence"]} for item in entries
                if item["verdict"] in {"blocked", "unsupported", "failed", "oom", "crash", "timeout", "transient"}]
    save(report / "failures.json", failures)
    save(report / "next-run.json", {"trials": [item["trial"] for item in entries
                                             if item["verdict"] in {"pending", "budget", "blocked", "transient"}]})
    rows_for_table = []
    for item in entries:
        trial = item["trial"]
        primary = next((cell for cell in item["metrics"] if cell["input_tokens"] == 1024
                        and cell["concurrency"] == 1), {})
        rows_for_table.append({"device": device, "nccl_p2p_disable": trial.get("nccl_p2p_disable"), "model": trial["model"], "revision": trial["revision"], "scope": trial["scope"],
                               "runtime": trial.get("runtime", "unknown"), "version": trial.get("version"),
                               "tp": trial.get("tp"),
                               "format": trial["format"], "source": trial["fixture_kind"],
                               "run": trial.get("candidate", trial.get("gate", trial["kind"])),
                               "verdict": item["verdict"], "decode_tps": primary.get("decode_tps"),
                               "ttft_ms": primary.get("ttft_ms"), "peak_bytes": item["peak_bytes"],
                               "coverage": item["coverage"], "evidence": item["evidence"]})
        for metric in item["components"]:
            changes.append({"model": trial["model"], "revision": trial["revision"], "format": trial["format"],
                            "trial": trial["id"], "kind": trial["kind"], "scope": trial["scope"],
                            "runtime": trial["runtime"], "evidence": item["evidence"],
                            "fixture": trial["fixture_kind"], **metric})
    csv_file(report / "trials.csv", rows_for_table)
    csv_file(report / "comparisons.csv", comparisons, ("model", "candidate", "baseline", "eligible", "reason"))
    csv_file(report / "components.csv", changes, ("model", "revision", "format", "fixture", "operation", "latency_ms", "verdict"))
    csv_file(report / "telemetry.csv", resources, ("trial", "bus", "samples", "sampled_peak_bytes", "last_bytes"))
    winner = (f"Best {'simulated' if simulated else 'qualified'} candidate is "
              f"{eligible[0]['candidate']} ({eligible[0]['ratio']:.2f}× median decode speed)."
              if eligible else "No candidate qualified.")
    tagline = "CPU-only simulation. All GPU measurements below are invented.\n\n" if simulated else ""
    prose = [f"# CDNA 2 campaign results on {device}", "", tagline + winner, "",
             "| Model | Runtime | Scope | Run | TP | Verdict | Decode tokens/s | TTFT ms | Evidence |",
             "|---|---|---|---|---:|---|---:|---:|---|"]
    for row in rows_for_table:
        link = f"[raw evidence](../{row['evidence']}/status.json)" if row["evidence"] else ""
        prose.append(f"| {row['model']} | {row['runtime']} {row['version'] or ''} | {row['scope']} | "
                     f"{row['run']} | {row['tp'] or ''} | {row['verdict']} | "
                     f"{display(row['decode_tps'])} | {display(row['ttft_ms'])} | {link} |")
    prose.extend(["", "See comparisons.csv for acceptance decisions and components.csv for per-operation results.",
                  "See failures.json for the first recorded failure and next-run.json for unfinished trials."])
    if failures:
        failure = failures[0]
        reason = failure["reason"] or failure["first_accuracy_failure"] or failure["verdict"]
        prose.extend(["", f"First issue in `{failure['trial']}` — {reason}.",
                      "Review the failed gate before selecting another configuration."])
        for failure in failures:
            if failure.get("witness") and failure.get("process_mode") == "mini":
                prose.append(f"With the matching fresh loopback server, run "
                             f"`python3 -m cdna2.isolation {failure['witness']}` from the campaign directory.")
        if simulated:
            prose.append("Reproduce the synthetic failures with `python -m unittest discover -s tests -v`.")
    if samples_path := next((run / p for p in ("sample-blocked.json", "checkpoint-blocked.json")
                             if (run / p).exists()), None):
        prose.extend(["", f"Staging issue recorded in [{samples_path.name}](../{samples_path.name})."])
    atomic(report / "summary.md", "\n".join(prose) + "\n")
    curves = [{"device": device, "model": item["trial"]["model"], "runtime": item["trial"].get("runtime"),
               "run": item["trial"].get("candidate"),
               "verdict": item["verdict"], **cell} for item in entries for cell in item["metrics"]]
    drift = [{"run": item["trial"].get("candidate", item["trial"]["kind"]),
              "model": item["trial"]["model"], "format": item["trial"]["format"],
              "trial": item["trial"]["id"], "runtime": item["trial"].get("runtime"),
              "stage": row["stage"], "case": row["case"],
              "verdict": row["verdict"], "max_difference": row.get("max_difference",
                  row["observed"].get("max_abs") if isinstance(row.get("observed"), dict) else None),
              "mean_nll_delta": row.get("mean_nll_delta")} for item in entries for row in item["accuracy"]]
    samples_path = run / "official-prefix-checks.json"
    samples = read(samples_path) if samples_path.exists() else []
    csv_file(report / "requests.csv", curves, ("model", "run", "input_tokens", "concurrency", "decode_tps"))
    csv_file(report / "accuracy.csv", drift, ("run", "stage", "case", "verdict"))
    dashboard = "<!doctype html><html lang='en'><meta charset='utf-8'><title>CDNA 2 campaign</title>"
    dashboard += """<style>body{font:15px system-ui;color:#182533;margin:2rem;line-height:1.45}
table{width:100%;border-collapse:collapse;margin-bottom:2rem}th,td{text-align:left;padding:.45rem;border-bottom:1px solid #cbd5e1}
th{background:#eaf1f4;cursor:pointer}tr:nth-child(even){background:#f6f8fa}article{overflow:auto}
meter{width:8rem;vertical-align:middle}</style><article>"""
    dashboard += "<h1>CDNA 2 campaign on " + html.escape(device) + "</h1><p>" + html.escape(tagline + winner) + "</p>"
    for heading, data in (("Compatibility", rows_for_table), ("Matched comparisons", comparisons),
                          ("Throughput and latency by context", curves), ("Accuracy checks", drift),
                          ("Sampled device memory and CPU load", resources), ("Trace attribution", traces),
                          ("Component operations", changes), ("Official prefix checks", samples),
                          ("Failures", failures)):
        dashboard += "<h2>" + heading + "</h2>" + table(data)
    for model, fmt in sorted({(r["model"], r["format"]) for r in changes if r.get("format")}):
        dashboard += "<h2>" + html.escape(model + " · " + fmt) + "</h2>"
        dashboard += table([r for r in changes if r["model"] == model and r["format"] == fmt])
    dashboard += """</article><script>
for(const header of document.querySelectorAll('th')) header.addEventListener('click',()=>{
  const body=header.closest('table').tBodies[0], i=header.cellIndex;
  const direction=header.dataset.direction==='asc' ? -1 : 1;
  header.dataset.direction=direction===1 ? 'asc' : 'desc';
  [...body.rows].sort((a,b)=>direction*a.cells[i].innerText.localeCompare(
    b.cells[i].innerText,undefined,{numeric:true})).forEach(row=>body.append(row));
});</script></html>"""
    atomic(report / "index.html", dashboard)
    return report / "summary.md"


def display(value):
    if value is None:
        return "—"
    return f"{value:.3f}" if isinstance(value, float) and math.isfinite(value) else str(value)


def csv_file(path, data, default_fields=()):
    stream = io.StringIO()
    fields = list(dict.fromkeys(key for row in data for key in row)) or default_fields
    if fields:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)
    atomic(path, stream.getvalue())


def table(data):
    if not data:
        return "<p>No observations</p>"
    fields = list(dict.fromkeys(key for row in data for key in row))
    out = "<table><thead><tr>" + "".join(f"<th>{html.escape(key)}</th>" for key in fields) + "</tr></thead><tbody>"
    for row in data:
        out += "<tr>" + "".join(f"<td>{html.escape(display(row.get(key)))}</td>" for key in fields) + "</tr>"
    return out + "</tbody></table>"


def export(run, destination):
    destination = destination.resolve()
    if destination.is_relative_to(run.resolve()):
        raise ValueError("Export file must be outside the run directory")
    destination.parent.mkdir(parents=True, exist_ok=True)
    cfg_path = run / "manifest.json"
    internal = read(cfg_path)
    public = {key: value for key, value in internal.items() if key not in {"config", "owner"}}
    public["config"] = {k: v for k, v in internal["config"].items() if k in PUBLIC}
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        checksums = {}
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            def emit(name, data):
                checksums[name] = hashlib.sha256(data).hexdigest()
                archive.writestr(name, data)

            statuses = []
            for path in sorted(run.rglob("*")):
                relative = path.relative_to(run)
                if (not include(relative) or path.is_symlink() or not path.is_file()
                        or not path.resolve().is_relative_to(run.resolve())):
                    continue
                name = relative.as_posix()
                if path.name == "status.json":
                    statuses.append(path)
                    continue
                if path.name.endswith(".pt.trace.json"):
                    # Keep what the offline phase report consumes. Full worker/host metadata
                    # and arbitrary profiler arguments stay in the original local capture.
                    events = [{k: e[k] for k in ("name", "ph", "cat", "dur", "ts", "pid", "tid") if k in e}
                              for e in read(path)["traceEvents"] if e.get("cat") in {"user_annotation", "kernel"}]
                    content = canonical({"traceEvents": events})
                elif path == cfg_path:
                    content = canonical(public) + "\n"
                else:
                    content = path.read_text(encoding="utf-8", errors="replace")
                data = clean(content, internal["config"], run).encode()
                emit(name, data)
            # Hashes must refer to the public, redacted bytes. Never bless corrupted raw evidence.
            for path in statuses:
                status = read(path)
                prefix = path.parent.relative_to(run).as_posix() + "/"
                hashes = {}
                for member, expected in status.get("hashes", {}).items():
                    key = prefix + member
                    if not include(Path(key)):
                        continue
                    if key not in checksums or sha(path.parent / member) != expected:
                        raise ValueError(f"Changed raw evidence {key}")
                    hashes[member] = checksums[key]
                status["hashes"] = hashes
                emit(prefix + "status.json", clean(canonical(status) + "\n", internal["config"], run).encode())
            archive.writestr("checksums.sha256", "".join(f"{checksum}  {name}\n" for name, checksum in checksums.items()))
        with zipfile.ZipFile(temporary) as archive:
            for name, expected in checksums.items():
                if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
        os.replace(temporary, destination)
        atomic(destination.with_suffix(destination.suffix + ".sha256"), f"{sha(destination)}  {destination.name}\n")
        verify_export(destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def verify_export(archive):
    sidecar = archive.with_suffix(archive.suffix + ".sha256")
    if sidecar.read_text(encoding="utf-8").strip() != f"{sha(archive)}  {archive.name}":
        raise ValueError("Archive SHA-256 mismatch")
    try:
        with zipfile.ZipFile(archive) as package:
            names = package.namelist()
            if len(names) != len(set(names)) or "checksums.sha256" not in names:
                raise ValueError("Invalid member list")
            checks = {}
            for line in package.read("checksums.sha256").decode().splitlines():
                expected, name = line.split("  ", 1)
                if name in checks or not include(Path(name)) or ".." in Path(name).parts or "\\" in name:
                    raise ValueError("Invalid archive path")
                checks[name] = expected
            if set(checks) != set(names) - {"checksums.sha256"} or "manifest.json" not in checks:
                raise ValueError("Incomplete member checksums")
            for name, expected in checks.items():
                if hashlib.sha256(package.read(name)).hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
            return len(checks)
    except zipfile.BadZipFile as exc:
        raise ValueError("Unreadable ZIP archive") from exc
