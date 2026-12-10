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
from .io import atomic, canonical, read, rows, save, sha


def median(values):
    return statistics.median(values) if values else None


def request_groups(data):
    groups = {}
    for row in data:
        key = (row["input_tokens"], row["concurrency"])
        groups.setdefault(key, []).append(row)
    return groups


def request_metrics(data):
    output = []
    for (length, concurrency), group in sorted(request_groups(data).items()):
        successes = [r for r in group if r["status"] == "pass"]
        cohorts = {}
        for row in group:
            cohorts.setdefault(row["block"], []).append(row)
        throughput = []
        for block in cohorts.values():
            duration = max(r["end"] for r in block) - min(r["start"] for r in block)
            if duration > 0:
                throughput.append(sum(r["output_tokens"] for r in block if r["status"] == "pass") / duration)
        output.append({"input_tokens": length, "concurrency": concurrency, "requests": len(group),
                       "successes": len(successes),
                       "ttft_ms": median([r["ttft_s"] * 1000 for r in successes if r["ttft_s"] is not None]),
                       "decode_tps": median([1 / r["tpot_s"] for r in successes if r["tpot_s"] and r["tpot_s"] > 0]),
                       "aggregate_tps": median(throughput)})
    return output


def paired(base, candidate):
    def collect(data):
        blocks = {}
        for row in data:
            if (row["status"] == "pass" and row["concurrency"] == 1 and row["input_tokens"] == 1024
                    and row["tpot_s"] and row["tpot_s"] > 0 and row["ttft_s"] is not None):
                key = (row["block"], row["prompt_id"], row["input_tokens"], row["output_tokens"])
                blocks[key] = row
        return blocks
    old, new = collect(base), collect(candidate)
    keys = sorted(old.keys() & new.keys())
    ratios = [old[k]["tpot_s"] / new[k]["tpot_s"] for k in keys]
    ratios_ttft = [new[k]["ttft_s"] / old[k]["ttft_s"] for k in keys if old[k]["ttft_s"] > 0]
    if not ratios:
        return {"pairs": 0}
    rng = random.Random(97)
    boot = sorted(median(rng.choices(ratios, k=len(ratios))) for _ in range(2000))
    return {"pairs": len(keys), "ratio": median(ratios), "range_low": min(ratios), "range_high": max(ratios),
            "ci_low": boot[49], "ci_high": boot[1949], "ttft_ratio": median(ratios_ttft)}


def compare(entry, baseline, simulated):
    current, old = entry["trial"], baseline["trial"]
    result = {"candidate": current["candidate"], "baseline": old["candidate"],
              "model": current["model"], "eligible": False, "runtime": current.get("runtime")}
    for key in ("runtime", "image", "model", "revision", "format", "gpu_ids", "scope", "fixture_kind", "tp",
                "concurrency", "input_tokens", "output_tokens"):
        if current.get(key) != old.get(key):
            result["reason"] = f"unmatched {key}"
            return result
    result.update(paired(baseline["requests"], entry["requests"]))
    if any(item["verdict"] in {"failed", "oom", "crash", "timeout"} for item in (entry, baseline)):
        result["reason"] = "correctness or execution failure"
    elif any(item["verdict"] != "pass" for item in (entry, baseline)):
        result["reason"] = "qualification evidence incomplete"
    elif not all(item["independent_reference"] and item["fresh_starts"] >= 2
                 for item in (entry, baseline)):
        result["reason"] = "independent reference or repeated starts missing"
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
    baselines = {}
    simulated = manifest["simulated"]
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
            dispatch = directory / "dispatch.json"
            if dispatch.is_file():
                details = read(dispatch)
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
    eligible = sorted((item for item in comparisons if item["eligible"]),
                      key=lambda item: item["ratio"], reverse=True)
    failures = [{"trial": item["trial"]["id"], "model": item["trial"]["model"], "verdict": item["verdict"],
                 "runtime": item["trial"].get("runtime"),
                 "reason": item["error"], "first_accuracy_failure": next(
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
        rows_for_table.append({"model": trial["model"], "revision": trial["revision"], "scope": trial["scope"],
                               "runtime": trial.get("runtime", "unknown"), "version": trial.get("version"),
                               "tp": trial.get("tp"),
                               "format": trial["format"], "source": trial["fixture_kind"],
                               "run": trial.get("candidate", trial.get("gate", trial["kind"])),
                               "verdict": item["verdict"], "decode_tps": primary.get("decode_tps"),
                               "ttft_ms": primary.get("ttft_ms"), "peak_bytes": item["peak_bytes"],
                               "coverage": item["coverage"], "evidence": item["evidence"]})
        for metric in item["components"]:
            changes.append({"model": trial["model"], "revision": trial["revision"], "format": trial["format"],
                            "evidence": item["evidence"], "fixture": trial["fixture_kind"], **metric})
    csv_file(report / "trials.csv", rows_for_table)
    csv_file(report / "comparisons.csv", comparisons)
    csv_file(report / "components.csv", changes)
    winner = (f"Best {'simulated' if simulated else 'qualified'} candidate is "
              f"{eligible[0]['candidate']} ({eligible[0]['ratio']:.2f}× median decode speed)."
              if eligible else "No candidate qualified.")
    tagline = "CPU-only simulation. All GPU measurements below are invented.\n\n" if simulated else ""
    prose = ["# MI210 campaign results", "", tagline + winner, "",
             "| Model | Runtime | Scope | Run | TP | Verdict | Decode tokens/s | TTFT ms | Evidence |",
             "|---|---|---|---|---:|---|---:|---:|---|"]
    for row in rows_for_table:
        link = f"[raw evidence](../{row['evidence']}/status.json)" if row["evidence"] else ""
        prose.append(f"| {row['model']} | {row['runtime']} {row['version'] or ''} | {row['scope']} | "
                     f"{row['run']} | {row['tp'] or ''} | {row['verdict']} | "
                     f"{display(row['decode_tps'])} | {display(row['ttft_ms'])} | {link} |")
    prose.extend(["", "See comparisons.csv for acceptance decisions and components.csv for per-operation results.",
                  "See failures.json for the first recorded failure and next-run.json for unfinished trials."])
    atomic(report / "summary.md", "\n".join(prose) + "\n")
    curves = [{"model": item["trial"]["model"], "runtime": item["trial"].get("runtime"),
               "run": item["trial"].get("candidate"),
               "verdict": item["verdict"], **cell} for item in entries for cell in item["metrics"]]
    drift = [{"run": item["trial"].get("candidate"), "runtime": item["trial"].get("runtime"),
              "stage": row["stage"], "case": row["case"],
              "verdict": row["verdict"], "max_difference": row.get("max_difference"),
              "mean_nll_delta": row.get("mean_nll_delta")} for item in entries for row in item["accuracy"]]
    samples_path = run / "official-prefix-checks.json"
    samples = read(samples_path) if samples_path.exists() else []
    dashboard = "<!doctype html><html lang='en'><meta charset='utf-8'><title>MI210 campaign</title>"
    dashboard += """<style>body{font:15px system-ui;color:#182533;margin:2rem;line-height:1.45}
table{width:100%;border-collapse:collapse;margin-bottom:2rem}th,td{text-align:left;padding:.45rem;border-bottom:1px solid #cbd5e1}
th{background:#eaf1f4;cursor:pointer}tr:nth-child(even){background:#f6f8fa}article{overflow:auto}
meter{width:8rem;vertical-align:middle}</style><article>"""
    dashboard += "<h1>MI210 campaign</h1><p>" + html.escape(tagline + winner) + "</p>"
    for heading, data in (("Compatibility", rows_for_table), ("Matched comparisons", comparisons),
                          ("Throughput and latency by context", curves), ("Accuracy checks", drift),
                          ("Component operations", changes), ("Official prefix checks", samples),
                          ("Failures", failures)):
        dashboard += "<h2>" + heading + "</h2>" + table(data)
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


def csv_file(path, data):
    stream = io.StringIO()
    fields = list(dict.fromkeys(key for row in data for key in row))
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
    allowed = {".json", ".jsonl", ".md", ".html", ".csv", ".log", ".txt", ".patch", ".pftrace"}
    cfg_path = run / "manifest.json"
    internal = read(cfg_path)
    public = {key: value for key, value in internal.items() if key != "config"}
    public["config"] = {key: value for key, value in internal["config"].items()
                        if key not in {"mini_checkpoint", "inkling_source", "export_directory",
                                       "sample_directory", "reference_scores", "plugin_directory"}}
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        checksums = {}
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(run.rglob("*")):
                if path.is_symlink() or not path.is_file() or path.suffix not in allowed or path.name.startswith("."):
                    continue
                name = path.relative_to(run).as_posix()
                if name in {"active.json"}:
                    continue
                data = (canonical(public) + "\n").encode() if path == cfg_path else path.read_bytes()
                checksums[name] = hashlib.sha256(data).hexdigest()
                archive.writestr(name, data)
            archive.writestr("checksums.sha256", "".join(f"{checksum}  {name}\n" for name, checksum in checksums.items()))
        with zipfile.ZipFile(temporary) as archive:
            for name, expected in checksums.items():
                if hashlib.sha256(archive.read(name)).hexdigest() != expected:
                    raise ValueError(f"Checksum mismatch for {name}")
        os.replace(temporary, destination)
        atomic(destination.with_suffix(destination.suffix + ".sha256"), f"{sha(destination)}  {destination.name}\n")
    finally:
        temporary.unlink(missing_ok=True)
    return destination
