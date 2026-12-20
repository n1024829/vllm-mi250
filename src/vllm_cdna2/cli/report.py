"""Offline reports and checksum-verified exports."""

import math
import random
import statistics

from vllm_cdna2.isolation import GEOMETRIES, PAIRS


def median(values):
    return statistics.median(values) if values else None


def request_groups(data):
    groups = {}
    for row in data:
        key = (row["input_tokens"], row["concurrency"])
        groups.setdefault(key, []).append(row)
    return groups


def cohort_valid(batch, size):
    from vllm_cdna2.cli.bench import valid_stream

    try:
        return (
            len(batch) == size
            and size > 0
            and len({r["prompt_id"] for r in batch}) == size
            and len({tuple(r["prompt_token_ids"]) for r in batch}) == size
            and all(
                r["status"] == "pass"
                and r["done"]
                and r["finish_reason"] == "length"
                and r["output_tokens"] == len(r["output_token_ids"]) == 128
                and r["input_tokens"] == len(r["prompt_token_ids"])
                and r["first_event_tokens"] == 1
                and valid_stream(r)
                for r in batch
            )
            and max(r["first"] for r in batch) < min(r["last"] for r in batch)
        )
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
        output.append(
            {
                "input_tokens": length,
                "concurrency": concurrency,
                "requests": len(group),
                "successes": len(successes),
                "success_fraction": len(successes) / len(group),
                "ttft_ms": median([r["ttft_s"] * 1000 for r in successes if r["ttft_s"] is not None]),
                "decode_tps": median([1 / r["tpot_s"] for r in successes if r["tpot_s"] and r["tpot_s"] > 0]),
                "failed_requests": len(group) - len(successes),
                "complete_cohorts": len(throughput),
                "incomplete_cohorts": len(cohorts) - len(throughput),
                "cohort_success_fraction": len(throughput) / len(cohorts),
                "cohort_status": "complete" if len(throughput) == len(cohorts) else "incomplete",
                "partial_tps": median(partial),
                "complete_only_tps": median(throughput),
                "aggregate_tps": median(throughput) if len(throughput) == len(cohorts) else None,
            }
        )
    return output


def paired(base, candidate):
    def collect(data):
        blocks = {}
        for row in data:
            if (
                row["status"] == "pass"
                and row["concurrency"] == 1
                and row["input_tokens"] == 1024
                and row["tpot_s"]
                and row["tpot_s"] > 0
                and row["ttft_s"] is not None
            ):
                key = (
                    row.get("engine", 0),
                    row["block"],
                    row["prompt_id"],
                    row["input_tokens"],
                    row["output_tokens"],
                    tuple(row.get("prompt_token_ids", [])),
                )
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
    return {
        "pairs": len(ratios),
        "ratio": median(ratios),
        "range_low": min(ratios),
        "range_high": max(ratios),
        "ci_low": boot[49],
        "ci_high": boot[1949],
        "ttft_ratio": median(ratios_ttft),
    }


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
        if (
            engine.get("engine") != index
            or engine.get("prefix_cache") != trial["prefix_cache"]
            or engine.get("mode_requested") != trial["mode"]
        ):
            return "mismatched engine configuration"
        workers = engine.get("workers", [])
        if [w.get("rank") for w in workers] != list(range(trial["tp"])) or any(
            w.get("model") != "vllm_cdna2.models.inkling2_mini.mini"
            or w.get("experts") != "vllm_cdna2.models.inkling2.backend.moe"
            or w.get("vllm", "").split("+")[0] != trial["version"]
            or w.get("loop_passes") != 3
            or sum(w.get("visits", [])) != 48
            or w.get("kv") != "bfloat16"
            or w.get("activation") != "nvfp4/mxfp8"
            or w.get("formats") != ["nvfp4"] * 20 + ["mxfp8"] * 4
            for w in workers
        ):
            return "per-rank dispatch missing or changed"
        if trial["mode"] == "graph":
            cells = engine.get("graph_cells", [])
            if not cells or not all(
                c.get("observed") and c.get("full_graph_counts", {}).get(str(c["concurrency"]), 0) >= 2
                for c in cells
            ):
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
        matrix = {
            (tuple(r["geometry"]), r["repetition"], r["case"])
            for r in accuracy
            if r["stage"] == "isolation" and 0 <= r.get("max_difference", 1) < 0.10
        }
        if any(
            (shape, rep, f"{a}-{b}-slot{slot}") not in matrix
            for shape in GEOMETRIES
            for rep in range(3)
            for a, b, slot in PAIRS
        ):
            return "incomplete partner isolation matrix"
        requests = [r for r in item["requests"] if r.get("engine") == index]
        if not requests or any(
            r.get("status") != "pass"
            or not r.get("done")
            or len(r.get("prompt_token_ids", [])) != r["input_tokens"]
            or len(r.get("output_token_ids", [])) != trial["output_tokens"]
            or r["output_tokens"] != trial["output_tokens"]
            or not r.get("tpot_s")
            or r["tpot_s"] <= 0
            for r in requests
        ):
            return "incomplete streaming evidence"
    return None


def compare(entry, baseline, simulated):
    current, old = entry["trial"], baseline["trial"]
    result = {
        "candidate": current["candidate"],
        "baseline": old["candidate"],
        "model": current["model"],
        "eligible": False,
        "runtime": current.get("runtime"),
    }
    for key in (
        "runtime",
        "nccl_p2p_disable",
        "device_family",
        "image",
        "version",
        "prefix_cache",
        "screen",
        "shape",
        "pair",
        "model",
        "revision",
        "format",
        "gpu_ids",
        "scope",
        "fixture_kind",
        "tp",
        "concurrency",
        "input_tokens",
        "output_tokens",
    ):
        if current.get(key) != old.get(key):
            result["reason"] = f"unmatched {key}"
            return result
    result.update(
        revision=current.get("revision"),
        scope=current.get("scope"),
        format=current.get("format"),
        fixture=current.get("fixture_kind"),
        evidence=entry.get("evidence"),
    )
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
    elif not all(item["independent_reference"] and item["fresh_starts"] >= 2 for item in (entry, baseline)):
        result["reason"] = "independent reference or repeated starts missing"
    elif result["pairs"] == 0:
        result["reason"] = "unmatched or missing request blocks"
    elif result["pairs"] < 10:
        result["reason"] = "fewer than ten matched pairs"
    elif (
        result["ratio"] < 1.05
        or result["ci_low"] <= 1
        or result["ttft_ratio"] is None
        or result["ttft_ratio"] > 1.05
    ):
        result["reason"] = "decode or TTFT acceptance criterion failed"
    elif entry["peak_bytes"] is None or baseline["peak_bytes"] is None:
        result["reason"] = "peak memory evidence missing"
    elif entry["peak_bytes"] > baseline["peak_bytes"] * 1.05:
        result["reason"] = "peak memory increased by more than 5%"
    else:
        result["eligible"] = True
        result["reason"] = "simulation only" if simulated else "qualified"
    return result
