"""Bounded full-model paired MI210 comparison for Nano MXFP4 optics.

Fresh processes test ordered control and the opt-in stream/group/both arms in
symmetric ABBA order with 4K graph decode and selected prefill workloads.
``review`` is offline and fails closed. No serving defaults are changed.
"""

import argparse
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
from pathlib import Path

from vllm_cdna2.io import digest, read, save, sha

STREAM = "VLLM_CDNA2_NANO_MXFP4_STREAM"
GROUP = "VLLM_CDNA2_NANO_MXFP4_GROUP"
ARMS = ("off-1", "stream-1", "group-1", "both-1", "both-2", "group-2", "stream-2", "off-2")
ORDERS = (
    ("off-1", "stream-1", "group-1", "both-1"),
    ("both-2", "group-2", "stream-2", "off-2"),
)
TIMED = ("english", "code")
CASES = ("english", "french", "code", "maths", "json")
ATOL = 0.10
ARM_TIMEOUT = 1800
TRIALS = 3
DECISIONS = 64
CLEARS = 29
PARITY_CLEARS = 17
TIMING_CLEARS = 12
HEX = re.compile(r"[0-9a-f]{64}")
ALLOWED_COUNTERS = {"tile16", "stream", "groups", "sort"}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def expected_flags(arm):
    require(arm in ARMS, f"Unknown arm: {arm}")
    stream = arm.startswith("stream") or arm.startswith("both")
    group = arm.startswith("group") or arm.startswith("both")
    return {
        "VLLM_CDNA2_NANO_4K": "1",
        "VLLM_CDNA2_NANO_GRAPH_4K": "1",
        "VLLM_CDNA2_NANO_PREFILL_4K": "1",
        STREAM: "1" if stream else "0",
        GROUP: "1" if group else "0",
    }


def arm_modes(arm):
    flags = expected_flags(arm)
    return {"stream": flags[STREAM] == "1", "group": flags[GROUP] == "1"}


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def positive(value):
    return number(value) and value > 0


def hex_digest(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def snapshot(target):
    graph = target.decode_graph
    require(graph is not None and not graph.failed, "Missing or failed decode graph")
    replays = graph.replay_count
    require(type(replays) is int and replays >= 0, "Invalid graph replay counter")
    ordered = target.model.ordered
    counters = dict(ordered.expert_dispatch)
    require(
        all(isinstance(k, str) and type(v) is int and v >= 0 for k, v in counters.items()),
        "Invalid expert dispatch counters",
    )
    prefill = getattr(ordered, "prefill_count", 0)
    require(type(prefill) is int and prefill >= 0, "Invalid prefill counter")
    return {
        "graph_replays": replays,
        "graph_failed": False,
        "prefill_count": prefill,
        "expert_dispatch": counters,
        "stream_attr": bool(getattr(ordered, "expert_stream", False)),
        "groups_attr": bool(getattr(ordered, "expert_groups", False)),
    }


def check_snapshot_state(snapshot_value, arm):
    require(isinstance(snapshot_value, dict), "Missing dispatch snapshot")
    require(
        type(snapshot_value.get("graph_replays")) is int
        and snapshot_value["graph_replays"] >= 0
        and snapshot_value.get("graph_failed") is False,
        "Invalid graph dispatch state",
    )
    prefill = snapshot_value.get("prefill_count")
    require(type(prefill) is int and prefill >= 0, "Invalid prefill dispatch state")
    counters = snapshot_value.get("expert_dispatch")
    require(
        isinstance(counters, dict)
        and set(counters) <= ALLOWED_COUNTERS
        and all(type(v) is int and v >= 0 for v in counters.values()),
        "Invalid expert dispatch snapshot",
    )
    modes = arm_modes(arm)
    require(
        snapshot_value.get("stream_attr") is modes["stream"]
        and snapshot_value.get("groups_attr") is modes["group"],
        "Wrong MXFP4 dispatch attributes",
    )


def check_dispatch(arm, record, first):
    before, after = record["dispatch"]["before"], record["dispatch"]["after"]
    for state in (before, after):
        check_snapshot_state(state, arm)
    length = record.get("length")
    require(type(length) is int and length >= 2, "Invalid request length for dispatch")
    kind = record.get("kind")
    require(kind in ("decode", "prefill"), "Invalid request kind")
    graph_delta = after["graph_replays"] - before["graph_replays"]
    if first:
        require(
            graph_delta in (length - 2, length - 1),
            f"Wrong first graph replay delta {graph_delta} for length {length}",
        )
    else:
        require(
            graph_delta == length - 1,
            f"Wrong graph replay delta {graph_delta} for length {length}",
        )
    prefill_delta = after["prefill_count"] - before["prefill_count"]
    if kind == "prefill":
        require(prefill_delta > 0, "Selected prefill path did not execute")
    else:
        require(prefill_delta == 0, "Unexpected prefill during decode request")
    for key, value in after["expert_dispatch"].items():
        require(
            value >= before["expert_dispatch"].get(key, 0),
            "Expert dispatch counter regressed",
        )


def stats(values):
    require(len(values) == TRIALS and all(positive(v) for v in values), "Invalid trial values")
    return {"median": statistics.median(values), "minimum": min(values), "maximum": max(values)}


def validate_errors(errors, label):
    require(isinstance(errors, dict) and set(errors) == set(CASES), f"Missing parity cases: {label}")
    for name, value in errors.items():
        require(number(value) and 0 <= value <= ATOL, f"Parity error outside bound: {label}/{name}")
    return max(errors.values())


def validate_outputs(record, cap, label):
    require(isinstance(record, dict), f"Missing output record: {label}")
    for key in ("digests", "finishes", "lengths"):
        mapping = record.get(key)
        require(isinstance(mapping, dict) and set(mapping) == set(CASES), f"Missing case outputs: {label}")
    for name in CASES:
        require(hex_digest(record["digests"][name]), f"Invalid token digest: {label}/{name}")
        require(record["finishes"][name] in ("length", "stop"), f"Invalid finish: {label}/{name}")
        require(
            type(record["lengths"][name]) is int and 0 < record["lengths"][name] <= cap,
            f"Invalid length: {label}/{name}",
        )


def validate_requests(requests, output, cap, label, kind="decode"):
    require(isinstance(requests, list) and len(requests) == len(CASES), f"Missing requests: {label}")
    cases = set()
    for record in requests:
        require(isinstance(record, dict), f"Invalid request record: {label}")
        case = record.get("case")
        require(case in CASES and case not in cases, f"Duplicate or unknown request case: {label}")
        cases.add(case)
        require(record.get("kind") == kind, f"Wrong request kind: {label}")
        require(record.get("length") == output["lengths"][case], f"Request length mismatch: {label}/{case}")
        require(record.get("digest") == output["digests"][case], f"Request digest mismatch: {label}/{case}")
        require(record.get("finish") == output["finishes"][case], f"Request finish mismatch: {label}/{case}")
    require(cases == set(CASES), f"Incomplete request cases: {label}")


def validate_prefill(parity, label):
    rows = parity.get("prefill")
    require(isinstance(rows, dict), f"Missing prefill parity: {label}")
    require(set(rows) == set(TIMED), f"Missing prefill cases: {label}")
    for name in TIMED:
        row = rows[name]
        require(
            isinstance(row, dict)
            and hex_digest(row.get("digest"))
            and row.get("finish") in ("length", "stop")
            and type(row.get("length")) is int
            and 0 < row["length"] <= 8
            and number(row.get("max_error"))
            and isinstance(row.get("request"), dict),
            f"Invalid prefill parity: {label}/{name}",
        )
        require(0 <= row["max_error"] <= ATOL, f"Prefill parity outside bound: {label}/{name}")
        request = row["request"]
        require(
            request.get("kind") == "prefill"
            and request.get("length") == row["length"]
            and request.get("digest") == row["digest"]
            and request.get("finish") == row["finish"],
            f"Prefill request mismatch: {label}/{name}",
        )
    errors = parity.get("max_error")
    require(number(errors) and 0 <= errors <= ATOL, f"Prefill parity outside bound: {label}")


def validate_parity(row, arm):
    parity = row.get("parity")
    require(isinstance(parity, dict), f"Missing parity: {arm}")
    for key in ("tokenizer", "inputs", "reference"):
        require(isinstance(parity.get(key), str) and parity[key], f"Missing parity identity: {arm}/{key}")
    short = parity.get("short")
    require(isinstance(short, dict) and short.get("cap") == 8, f"Missing short parity: {arm}")
    short_max = validate_errors(short.get("errors"), f"{arm}/short")
    require(short.get("max_error") == short_max, f"Wrong short max error: {arm}")
    require(hex_digest(short.get("signature")), f"Missing short signature: {arm}")
    validate_outputs(short, 8, f"{arm}/short")
    validate_requests(short.get("requests"), short, 8, f"{arm}/short")
    passes = parity.get("long")
    require(isinstance(passes, list) and len(passes) == 2, f"Missing long parity passes: {arm}")
    for index, record in enumerate(passes):
        label = f"{arm}/long-{index + 1}"
        require(isinstance(record, dict) and record.get("cap") == DECISIONS, f"Invalid long pass: {label}")
        require(record.get("pass") == index + 1, f"Wrong long pass index: {label}")
        errors = validate_errors(record.get("errors"), label + "/expected")
        prefixes = validate_errors(record.get("prefix_errors"), label + "/prefix")
        require(record.get("max_error") == max(errors, prefixes), f"Wrong max error: {label}")
        require(hex_digest(record.get("signature")), f"Missing long signature: {label}")
        validate_outputs(record, DECISIONS, label)
        validate_requests(record.get("requests"), record, DECISIONS, label)
    require(passes[0]["signature"] == passes[1]["signature"], f"Non-repeatable passes: {arm}")
    require(
        parity.get("repeatable") is True and parity.get("signature") == passes[0]["signature"],
        "Bad passes",
    )
    for key in ("digests", "finishes", "lengths"):
        require(passes[0][key] == passes[1][key], f"Non-repeatable {key}: {arm}")
    validate_prefill(parity, arm)
    require(parity.get("clear_count") == PARITY_CLEARS, f"Wrong parity cache clears: {arm}")
    overall = max(
        short_max,
        *(record["max_error"] for record in passes),
        *(result["max_error"] for result in parity["prefill"].values()),
    )
    require(parity.get("max_error") == overall, f"Wrong parity max error: {arm}")
    require(overall <= ATOL, f"Parity error outside bound: {arm}")


def validate_timing_group(timing, name, expected):
    require(isinstance(timing, dict), f"Missing timing group: {name}")
    require(timing.get("clear_count") == expected, f"Wrong timing clears: {name}")
    for case in TIMED:
        trials = timing.get(case)
        require(
            isinstance(trials, list) and len(trials) == TRIALS,
            f"Missing timed trials: {name}/{case}",
        )
        for index, trial in enumerate(trials):
            label = f"{name}/{case}/{index}"
            require(isinstance(trial, dict) and trial.get("trial") == index, f"Invalid trial: {label}")
            require(hex_digest(trial.get("digest")), f"Missing timing digest: {label}")
            require(trial.get("finish") in ("length", "stop"), f"Wrong timed finish: {label}")
            require(type(trial.get("length")) is int and trial["length"] > 0, f"Wrong timed length: {label}")
            for metric in ("ttft", "prompt_tps", "elapsed", "decode_tps"):
                require(positive(trial.get(metric)), f"Invalid timing: {label}/{metric}")
            require(trial["elapsed"] > trial["ttft"], f"Invalid elapsed time: {label}")


def validate_timing(row, arm):
    timing = row.get("timing")
    require(isinstance(timing, dict), f"Missing timing: {arm}")
    validate_timing_group(timing.get("decode"), "decode", TIMING_CLEARS // 2)
    validate_timing_group(timing.get("prefill"), "prefill", TIMING_CLEARS // 2)
    long_ref = row["parity"]["long"][0]
    for name in TIMED:
        for trial in timing["decode"][name]:
            require(
                trial["length"] == DECISIONS
                and trial["digest"] == long_ref["digests"][name]
                and trial["finish"] == long_ref["finishes"][name],
                f"Timed decode output drift: {arm}/{name}",
            )
        prefill_ref = row["parity"]["prefill"][name]
        for trial in timing["prefill"][name]:
            require(
                trial["length"] == prefill_ref["length"]
                and trial["digest"] == prefill_ref["digest"]
                and trial["finish"] == prefill_ref["finish"],
                f"Timed prefill output drift: {arm}/{name}",
            )


def validate_mx_dispatch(row, arm):
    dispatch = row.get("dispatch")
    require(isinstance(dispatch, dict), f"Missing dispatch summary: {arm}")
    modes = arm_modes(arm)
    require(
        dispatch.get("stream") is modes["stream"] and dispatch.get("group") is modes["group"],
        f"Wrong dispatch mode: {arm}",
    )
    counters = dispatch.get("counters")
    require(
        isinstance(counters, dict)
        and set(counters) <= ALLOWED_COUNTERS
        and all(type(v) is int and v >= 0 for v in counters.values()),
        f"Invalid final counters: {arm}",
    )
    if modes["stream"]:
        require(counters.get("stream", 0) > 0, f"Missing stream dispatch: {arm}")
    else:
        require(counters.get("stream", 0) == 0, f"Unexpected stream dispatch: {arm}")
    if modes["group"]:
        require(
            counters.get("groups", 0) > 0 and counters.get("sort", 0) > 0, f"Missing group dispatch: {arm}"
        )
    else:
        require(
            counters.get("groups", 0) == 0 and counters.get("sort", 0) == 0,
            f"Unexpected group dispatch: {arm}",
        )
    require(dispatch.get("stream_attr") is modes["stream"], f"Wrong stream attribute: {arm}")
    require(dispatch.get("groups_attr") is modes["group"], f"Wrong group attribute: {arm}")
    require(
        type(dispatch.get("prefill_count")) is int and dispatch["prefill_count"] > 0,
        f"Missing prefill: {arm}",
    )
    require(
        dispatch.get("requests") == PARITY_CLEARS and dispatch.get("trials") == 4 * TRIALS,
        f"Wrong counts: {arm}",
    )
    records = [*row["parity"]["short"]["requests"]]
    for record in row["parity"]["long"]:
        records.extend(record["requests"])
    for name in TIMED:
        records.append(row["parity"]["prefill"][name]["request"])
    for group_name in ("decode", "prefill"):
        for name in TIMED:
            records.extend(row["timing"][group_name][name])
    require(len(records) == CLEARS, f"Incomplete dispatch sequence: {arm}")
    for index, record in enumerate(records):
        check_dispatch(arm, record, index == 0)
    final = records[-1]["dispatch"]["after"]
    require(dispatch.get("graph_replays") == final["graph_replays"], f"Wrong final graph replays: {arm}")
    require(counters == final["expert_dispatch"], f"Final counters mismatch: {arm}")
    require(dispatch.get("prefill_count") == final["prefill_count"], f"Final prefill mismatch: {arm}")


def validate_arm(row, arm):
    require(row.get("arm") == arm, f"Wrong arm identity: {arm}")
    require(row.get("stage") == "complete" and row.get("status") == "complete", f"Incomplete arm: {arm}")
    require(row.get("flags") == expected_flags(arm), f"Wrong flags: {arm}")
    require(isinstance(row.get("manifest"), str) and row["manifest"], f"Missing manifest: {arm}")
    require(isinstance(row.get("identity"), str) and row["identity"], f"Missing identity: {arm}")
    require(
        isinstance(row.get("peak_bytes"), int)
        and not isinstance(row["peak_bytes"], bool)
        and row["peak_bytes"] > 0,
        f"Invalid peak memory: {arm}",
    )
    for key in ("hardware", "compiler", "wheel", "checkpoint"):
        require(isinstance(row.get(key), dict) and row[key], f"Missing {key}: {arm}")
    wheel = row["wheel"]
    require(
        isinstance(wheel.get("name"), str)
        and wheel["name"].endswith(".whl")
        and hex_digest(wheel.get("sha256")),
        f"Invalid wheel identity: {arm}",
    )
    require(isinstance(row["checkpoint"].get("revision"), str), f"Missing checkpoint revision: {arm}")
    require(hex_digest(row["checkpoint"].get("reference")), f"Missing checkpoint reference: {arm}")
    clears = row.get("clears")
    require(isinstance(clears, list) and len(clears) == CLEARS, f"Wrong cache clears: {arm}")
    require(all(type(value) is int and value == 72 for value in clears), f"Wrong cache clear count: {arm}")
    require(row.get("clear_count") == CLEARS, f"Wrong total clear count: {arm}")
    validate_parity(row, arm)
    validate_timing(row, arm)
    validate_mx_dispatch(row, arm)
    rollback = row.get("rollback")
    require(
        isinstance(rollback, dict) and rollback.get("defaults_retained") is True,
        f"Missing rollback state: {arm}",
    )
    require(
        rollback.get("flags") == expected_flags(arm),
        f"Wrong rollback flags: {arm}",
    )


def compare_order(by_arm, arms, label):
    off = next(arm for arm in arms if arm.startswith("off"))
    result = {"order": list(arms), "off": off, "candidates": {}}
    off_arm = by_arm[off]
    for arm in arms:
        if arm.startswith("off"):
            continue
        row = by_arm[arm]
        metrics = {}
        for group_name in ("decode", "prefill"):
            for case in TIMED:
                off_trials = off_arm["timing"][group_name][case]
                cand_trials = row["timing"][group_name][case]
                item = {}
                for metric in ("decode_tps", "ttft", "prompt_tps", "elapsed"):
                    off_stats = stats([trial[metric] for trial in off_trials])
                    cand_stats = stats([trial[metric] for trial in cand_trials])
                    item[metric] = {
                        "off": off_stats,
                        "candidate": cand_stats,
                        "delta": cand_stats["median"] - off_stats["median"],
                        "ratio": cand_stats["median"] / off_stats["median"],
                    }
                metrics[f"{group_name}-{case}"] = item
        peak = {
            "off": off_arm["peak_bytes"],
            "candidate": row["peak_bytes"],
            "delta": row["peak_bytes"] - off_arm["peak_bytes"],
            "ratio": row["peak_bytes"] / off_arm["peak_bytes"],
        }
        result["candidates"][arm] = {"metrics": metrics, "peak_bytes": peak}
    return result


def review(outdir):
    """Validate complete paired evidence offline; fail closed on any gap."""
    outdir = Path(outdir)
    require(outdir.is_dir(), "Missing evidence directory")
    by_arm = {}
    for path in sorted(outdir.glob("*.json")):
        try:
            row = read(path)
        except Exception as exc:
            raise ValueError(f"Malformed evidence file: {path.name}") from exc
        if not isinstance(row, dict) or "arm" not in row:
            continue
        arm = row["arm"]
        require(arm in ARMS, f"Unknown arm: {arm}")
        require(arm not in by_arm, f"Duplicate arm: {arm}")
        by_arm[arm] = row
    require(set(by_arm) == set(ARMS), "Missing arm evidence")
    for arm in ARMS:
        validate_arm(by_arm[arm], arm)
    rows = [by_arm[arm] for arm in ARMS]
    for key in ("identity", "manifest", "hardware", "compiler", "wheel", "checkpoint"):
        require(all(row[key] == rows[0][key] for row in rows), f"Mismatched {key}")
    hardware = rows[0]["hardware"]
    require(
        isinstance(hardware.get("device"), str)
        and "MI210" in hardware["device"]
        and isinstance(hardware.get("arch"), str)
        and hardware["arch"].split(":")[0] == "gfx90a"
        and hardware.get("count") == 1,
        "Expected one MI210 gfx90a device",
    )
    compiler = rows[0]["compiler"]
    require(
        isinstance(compiler.get("triton"), str) and isinstance(compiler.get("triton_distribution"), str),
        "Missing compiler identity",
    )
    for key in ("tokenizer", "inputs", "reference"):
        require(len({row["parity"][key] for row in rows}) == 1, f"Mismatched parity {key}")
    for key in ("digests", "finishes", "lengths"):
        require(
            len({json.dumps(row["parity"]["short"][key], sort_keys=True) for row in rows}) == 1,
            f"Mismatched short {key}",
        )
        for index in range(2):
            require(
                len({json.dumps(row["parity"]["long"][index][key], sort_keys=True) for row in rows}) == 1,
                f"Mismatched long {key}",
            )
    for name in TIMED:
        require(
            len(
                {
                    (
                        row["parity"]["prefill"][name]["digest"],
                        row["parity"]["prefill"][name]["finish"],
                        row["parity"]["prefill"][name]["length"],
                    )
                    for row in rows
                }
            )
            == 1,
            f"Mismatched prefill output: {name}",
        )
        for group_name in ("decode", "prefill"):
            reference = None
            for row in rows:
                trials = row["timing"][group_name][name]
                signatures = {(trial["digest"], trial["finish"], trial["length"]) for trial in trials}
                require(len(signatures) == 1, f"Unmatched timed work: {row['arm']}/{group_name}/{name}")
                signature = next(iter(signatures))
                if reference is None:
                    reference = signature
                require(signature == reference, f"Cross-arm timed drift: {group_name}/{name}")
    # Rollback: both off arms must have ordered-only dispatch and matching signatures.
    off_rows = [by_arm[arm] for arm in ARMS if arm.startswith("off")]
    for row in off_rows:
        require(
            set(row["dispatch"]["counters"]) <= {"tile16"},
            f"Rollback arm has experimental counters: {row['arm']}",
        )
        require(
            row["dispatch"]["stream_attr"] is False and row["dispatch"]["groups_attr"] is False,
            f"Rollback arm has experimental attributes: {row['arm']}",
        )
    require(
        off_rows[0]["parity"]["signature"] == off_rows[1]["parity"]["signature"],
        "Rollback parity drift",
    )
    orders = []
    for index, arms in enumerate(ORDERS):
        orders.append(compare_order(by_arm, arms, f"order-{index + 1}"))
    max_error = max(row["parity"]["max_error"] for row in rows)
    summary = {
        "arms": list(ARMS),
        "manifest": rows[0]["manifest"],
        "identity": rows[0]["identity"],
        "wheel": rows[0]["wheel"],
        "checkpoint": rows[0]["checkpoint"],
        "hardware": hardware,
        "compiler": compiler,
        "arm_peak_bytes": {arm: by_arm[arm]["peak_bytes"] for arm in ARMS},
        "parity_max_error": max_error,
        "parity_signature": {arm: by_arm[arm]["parity"]["signature"] for arm in ARMS},
        "clears_per_arm": {arm: by_arm[arm]["clear_count"] for arm in ARMS},
        "trials_per_workload": TRIALS,
        "rollback": "passed",
        "defaults_retained": True,
    }
    return {
        "status": "passed",
        "action": "paired-evidence-valid",
        "orders": orders,
        "summary": summary,
    }


def arm_environment(source, arm):
    from vllm_cdna2.models.mistral5_nano import run_4k

    require(arm in ARMS, f"Unknown arm: {arm}")
    env = {key: value for key, value in source.items() if not key.startswith("VLLM_CDNA2_")}
    env.update({key: value for key, value in run_4k.ENV.items() if key != "ROCR_VISIBLE_DEVICES"})
    env["ROCR_VISIBLE_DEVICES"] = source.get(
        "ROCR_VISIBLE_DEVICES", run_4k.ENV.get("ROCR_VISIBLE_DEVICES", "0")
    )
    env.update(expected_flags(arm))
    return env


def spawn_arm(model, kit, checksum, out, arm, identity, timeout):
    env = arm_environment(os.environ, arm)
    code = "from scripts.nano_mxfp4_compare import child_main; child_main()"
    command = [sys.executable, "-c", code, str(model), str(kit), checksum, str(out), arm, identity]
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / f"{arm}.log").open("wb") as log:
        process = subprocess.Popen(
            command, stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True
        )
        try:
            code = process.wait(timeout=timeout)
            require(code == 0, f"Arm {arm} failed ({code})")
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired as exc:
                        raise RuntimeError("Arm worker could not be reaped") from exc
                raise RuntimeError(f"Arm timed out after {timeout}s: {arm}")


def component_gate(path):
    """Require at least one retained component flag before a full-model run."""
    from scripts import nano_mxfp4_qualify as qualify

    path = Path(path)
    if path.is_dir():
        qualify.review(path)
        result = read(path / "result.json")
    else:
        result = read(path)
        require(
            isinstance(result, dict) and result.get("status") == "complete", "Incomplete component result"
        )
        require(
            isinstance(result.get("rollback"), dict)
            and result["rollback"].get("status") == "passed"
            and result["rollback"].get("defaults_retained") is True,
            "Incomplete component rollback",
        )
        prefill = result.get("grouped_prefill")
        require(
            isinstance(prefill, dict)
            and prefill.get("production_candidate") is False
            and prefill.get("wrapper_removed") is True,
            "Grouped prefill candidate must remain rejected",
        )
    stream_modes = result.get("stream", {})
    group_modes = result.get("groups", {})
    stream_pairs = {}
    for entry in stream_modes.get("timings", []):
        off = entry.get("off", {}).get("median_ms")
        on = entry.get("stream", {}).get("median_ms")
        if number(off) and number(on):
            stream_pairs[entry.get("order")] = (off, on)
    retain_stream = set(stream_pairs) == {"01", "10"} and all(on < off for off, on in stream_pairs.values())
    retain_group = False
    for case in group_modes.get("cases", []):
        medians = {}
        for entry in case.get("timings", []):
            off = entry.get("off", {}).get("median_ms")
            on = entry.get("on", {}).get("median_ms")
            if number(off) and number(on):
                medians[entry.get("order")] = (off, on)
        if all(on < off for off, on in medians.values()) and set(medians) == {"01", "10"}:
            retain_group = True
    gate = {
        "stream": retain_stream,
        "group": retain_group,
        "retained": [name for name, keep in (("stream", retain_stream), ("group", retain_group)) if keep],
    }
    if not gate["retained"]:
        raise ValueError("Component evidence rejected both flags; skip full-model qualification")
    return gate


def run(model, kit, checksum, outdir, *, launch=None, timeout=ARM_TIMEOUT, component=None):
    from vllm_cdna2.models.mistral5_nano import qualification as q
    from vllm_cdna2.models.mistral5_nano import run_4k
    from vllm_cdna2.models.mistral5_nano.nano_full import require as check

    out = Path(outdir)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Evidence directory must be new")
    out.mkdir(parents=True, exist_ok=True)
    run_4k.verify(kit, checksum)
    manifest = read(Path(kit) / "manifest.json")
    wheel_name = manifest["wheel"]
    wheel_path = Path(kit) / wheel_name
    wheel = {"name": wheel_name, "sha256": sha(wheel_path)}
    baseline, expected, identity = q.inputs(kit, model, verify=True)
    del baseline, expected
    identity_digest = digest(identity)
    save(out / "identity.json", identity)
    checkpoint = {
        "revision": identity.get("revision"),
        "plan": identity.get("plan"),
        "reference": identity.get("reference"),
        "prompts": identity.get("prompts"),
        "files": digest(identity["files"]),
    }
    summary = {
        "status": "running",
        "order": [],
        "attempted_order": [],
        "planned_order": list(ARMS),
        "arms": list(ARMS),
        "manifest": checksum,
        "identity": identity_digest,
        "wheel": wheel,
        "checkpoint": checkpoint,
        "hardware": None,
        "compiler": None,
        "arm_peak_bytes": {},
        "component_gate": None,
        "defaults_retained": False,
    }
    save(out / "summary.json", summary)
    try:
        if component is not None:
            gate = component_gate(component)
            summary["component_gate"] = gate
            save(out / "summary.json", summary)
        for arm in ARMS:
            summary["attempted_order"].append(arm)
            summary["stage"] = arm
            save(out / "summary.json", summary)
            if launch is None:
                spawn_arm(model, kit, checksum, out, arm, identity_digest, timeout)
            else:
                launch(arm)
            result_path = out / f"{arm}.json"
            check(result_path.is_file(), f"Missing result for {arm}")
            result = read(result_path)
            check(result.get("arm") == arm, f"Wrong arm file: {arm}")
            check(
                result.get("stage") == "complete" and result.get("status") == "complete",
                f"Incomplete arm: {arm}",
            )
            check(result.get("identity") == identity_digest, f"Changed identity: {arm}")
            check(result.get("manifest") == checksum, f"Changed manifest: {arm}")
            check(result.get("flags") == expected_flags(arm), f"Wrong flags: {arm}")
            check(result.get("wheel") == wheel, f"Changed wheel: {arm}")
            check(result.get("checkpoint") == checkpoint, f"Changed checkpoint: {arm}")
            check(isinstance(result.get("hardware"), dict) and result["hardware"], f"Missing hardware: {arm}")
            check(isinstance(result.get("compiler"), dict) and result["compiler"], f"Missing compiler: {arm}")
            check(
                isinstance(result.get("peak_bytes"), int) and result["peak_bytes"] > 0,
                f"Missing peak memory: {arm}",
            )
            if summary["hardware"] is None:
                summary["hardware"] = result["hardware"]
                summary["compiler"] = result["compiler"]
            else:
                check(result.get("hardware") == summary["hardware"], f"Changed hardware: {arm}")
                check(result.get("compiler") == summary["compiler"], f"Changed compiler: {arm}")
            summary["order"].append(arm)
            summary["arm_peak_bytes"][arm] = result["peak_bytes"]
            save(out / "summary.json", summary)
        summary["defaults_retained"] = all(
            arm_modes(arm) == {"stream": False, "group": False} for arm in ARMS if arm.startswith("off")
        )
    except BaseException as exc:
        summary.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
        save(out / "summary.json", summary)
        raise
    summary["status"] = "complete"
    summary.pop("stage", None)
    save(out / "summary.json", summary)
    return summary


def prefill_prompt(name, expected):
    from vllm_cdna2.models.mistral5_nano.nano_full import CASES as CASES_BY_NAME

    ref = expected[name]
    split = len(ref["tokens"]) - 8
    require(split > 0, "Extended prefill fixture too short")
    prompt = CASES_BY_NAME[name][1] + ref["tokens"][:split]
    require(len(prompt) > 16, "Prefill workload is too short")
    return prompt, dict(tokens=ref["tokens"][split:], scores=ref["scores"][split:], finish=ref["finish"])


def prefill_trial(engine, name, tag, prompt, ref):
    import time

    import torch

    from vllm_cdna2.models.mistral5_nano import qualification_worker as worker

    params = worker.sampling(len(ref["tokens"]), scored=False)
    torch.cuda.synchronize()
    start = time.perf_counter()
    engine.add_request(tag, {"prompt_token_ids": prompt.copy()}, params)
    times = []
    finish = None
    tokens = []
    while engine.has_unfinished_requests():
        for row in engine.step():
            (out,) = row.outputs
            current = list(out.token_ids)
            require(
                row.request_id == tag
                and list(row.prompt_token_ids) == prompt
                and current[: len(tokens)] == tokens
                and finish is None,
                "Unmatched timed prefill request",
            )
            now = time.perf_counter() - start
            times.extend([now] * (len(current) - len(tokens)))
            tokens = current
            if row.finished:
                finish = out.finish_reason
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    require(
        tokens == ref["tokens"] and finish == ref["finish"] and len(times) > 1 and times[-1] > times[0],
        "Timed prefill output drift",
    )
    return dict(
        digest=digest(tokens),
        length=len(tokens),
        finish=finish,
        ttft=times[0],
        prompt_tps=len(prompt) / times[0],
        elapsed=elapsed,
        decode_tps=(len(tokens) - 1) / (times[-1] - times[0]),
    )


def run_arm(model, kit, checksum, outdir, arm, identity_digest):
    from importlib.metadata import version

    import torch
    from vllm import LLM
    from vllm.plugins import load_general_plugins

    from vllm_cdna2.models.mistral5_nano import candidate, layout, run_4k
    from vllm_cdna2.models.mistral5_nano import nano_full as nf
    from vllm_cdna2.models.mistral5_nano import qualification as q
    from vllm_cdna2.models.mistral5_nano import qualification_worker as worker
    from vllm_cdna2.models.mistral5_nano.decode_graph import DecodeGraph
    from vllm_cdna2.models.mistral5_nano.integration import CDNA2NanoForCausalLM
    from vllm_cdna2.models.mistral5_nano.nano_full import CASES as CASES_BY_NAME
    from vllm_cdna2.models.mistral5_nano.reference_4k import prefix

    require(arm in ARMS, f"Unknown arm: {arm}")
    flags = expected_flags(arm)
    modes = arm_modes(arm)
    for key, value in run_4k.ENV.items():
        if key == "ROCR_VISIBLE_DEVICES":
            continue
        require(os.getenv(key) == value, f"Wrong base environment: {key}")
    for key, value in flags.items():
        require(os.getenv(key) == value, f"Wrong arm flag: {key}")
    run_4k.verify(kit, checksum)
    manifest = read(kit / "manifest.json")
    wheel_name = manifest["wheel"]
    wheel = {"name": wheel_name, "sha256": sha(kit / wheel_name)}
    identity = read(outdir / "identity.json")
    require(digest(identity) == identity_digest, "Changed identity file")
    baseline, expected = q.worker_inputs(kit, model, identity)
    require(layout.petit_tiles(candidate=True, draft=False) == (0, 0), "Expected default Petit layout")
    require(layout.single_widths((0, 0)) is None, "Expected default single layout")
    require(candidate.expert_options() == (16, False), "Expected default expert layout")
    require(candidate.fusion_options() == (False, False), "Fusion must stay off")
    require(candidate.mxfp4_options() == (modes["stream"], modes["group"]), "Wrong MXFP4 options")
    require(
        candidate.mxfp4_layout((0, 0), None, 16, False, fusion=(False, False))
        == (modes["stream"], modes["group"]),
        "MXFP4 layout validation failed",
    )
    compiler = worker.check_environment(torch)
    props = torch.cuda.get_device_properties(0)
    device_name = torch.cuda.get_device_name(0)
    require(
        torch.cuda.device_count() == 1
        and "MI210" in device_name
        and props.gcnArchName.split(":")[0] == "gfx90a",
        "Expected one MI210 gfx90a device",
    )
    hardware = {
        "device": device_name,
        "arch": props.gcnArchName,
        "count": torch.cuda.device_count(),
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "vllm": version("vllm"),
    }
    compiler = dict(compiler)
    checkpoint = {
        "revision": identity.get("revision"),
        "plan": identity.get("plan"),
        "reference": identity.get("reference"),
        "prompts": identity.get("prompts"),
        "files": digest(identity["files"]),
    }
    report = {
        "arm": arm,
        "stage": "verified",
        "status": "running",
        "manifest": checksum,
        "identity": identity_digest,
        "flags": flags,
        "wheel": wheel,
        "checkpoint": checkpoint,
        "hardware": hardware,
        "compiler": compiler,
        "clears": [],
        "clear_count": 0,
        "peak_bytes": None,
        "rollback": {"flags": flags, "defaults_retained": True},
    }
    result_path = outdir / f"{arm}.json"

    def progress(stage):
        torch.cuda.synchronize()
        report["peak_bytes"] = torch.cuda.max_memory_allocated()
        report["free_bytes"], report["total_bytes"] = torch.cuda.mem_get_info()
        report["stage"] = stage
        save(result_path, report)
        print(arm, stage, flush=True)

    try:
        torch.cuda.reset_peak_memory_stats()
        progress("load")
        load_general_plugins()
        settings = q.settings(model, 0)
        llm = LLM(**settings)
        engine = llm.llm_engine
        (target,) = llm.apply_model(lambda module: module)
        require(isinstance(target, CDNA2NanoForCausalLM), "Missing Nano target")
        require(
            target.candidate
            and target.tp == 1
            and not target.draft
            and isinstance(target.model.ordered, candidate.Ordered)
            and target.model.serial_projections,
            "Missing ordered TP1 target",
        )
        require(
            isinstance(target.decode_graph, DecodeGraph) and getattr(target.decode_graph, "max_rows", 1) == 1,
            "Missing single-row decode graph",
        )
        require(target.model.observer is None, "Observer active")
        require(target.prefill and target.model.ordered.prefill, "Prefill must be enabled")
        context = engine.vllm_config.compilation_config.static_forward_context
        require(
            not [item for item in context.values() if getattr(item, "is_draft_layer", False)],
            "Draft present",
        )
        ordered = target.model.ordered
        require(
            bool(getattr(ordered, "expert_stream", False)) is modes["stream"]
            and bool(getattr(ordered, "expert_groups", False)) is modes["group"],
            "Wrong MXFP4 target attributes",
        )
        require(getattr(ordered, "fusion", None) is None, "Fusion dispatch present")
        graph = target.decode_graph
        graph.invalidate()
        graph.replay_count = 0
        require(
            graph.failed is False and graph.owner is None and graph.replay_count == 0, "Graph reset failed"
        )
        ordered.expert_dispatch.clear()
        ordered.prefill_count = 0
        initial = snapshot(target)
        check_snapshot_state(initial, arm)
        require(initial["expert_dispatch"] == {} and initial["prefill_count"] == 0, "Dispatch did not reset")
        tokenizer = llm.get_tokenizer()
        template = q.check_tokenizer(tokenizer)
        tokenizer_info = {
            "template": template,
            "vocab_size": tokenizer.vocab_size,
            "bos_token_id": tokenizer.bos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        tokenizer_digest = digest(tokenizer_info)
        input_digest = digest({name: ids for name, (_, ids) in CASES_BY_NAME.items()})
        report["tokenizer"] = tokenizer_digest
        report["inputs"] = input_digest
        report["settings"] = settings
        progress("ready")

        def reset():
            require(not engine.has_unfinished_requests(), "Reset with active requests")
            count = nf.clear_state(engine, target, draft=None)
            require(count == 72, "Wrong cache count")
            report["clears"].append(count)
            report["clear_count"] = len(report["clears"])

        first_request = True

        def record_request(case, row, kind, before, after):
            nonlocal first_request
            record = {
                "case": case,
                "kind": kind,
                "length": len(row["tokens"]),
                "digest": digest(row["tokens"]) if "tokens" in row else row["digest"],
                "finish": row["finish"],
                "dispatch": {"before": before, "after": after},
            }
            check_dispatch(arm, record, first_request)
            first_request = False
            return record

        parity = {
            "tokenizer": tokenizer_digest,
            "inputs": input_digest,
            "reference": identity.get("reference"),
            "short": {},
            "long": [],
            "prefill": {},
        }
        report["parity"] = parity
        short_rows = {}
        short_requests = []
        for name, (_, prompt) in CASES_BY_NAME.items():
            reset()
            before = snapshot(target)
            row = nf.generate(engine, prompt, f"{arm}-short-{name}", worker.sampling(8), cap=8)
            after = snapshot(target)
            record = record_request(name, row, "decode", before, after)
            short_requests.append(record)
            short_rows[name] = row
        short_errors = nf.compare(short_rows, baseline, cap=8)
        short_max = max(short_errors.values())
        short_record = {
            "cap": 8,
            "errors": short_errors,
            "max_error": short_max,
            "signature": digest(
                {name: [row["tokens"], row["scores"], row["finish"]] for name, row in short_rows.items()}
            ),
            "digests": {name: digest(row["tokens"]) for name, row in short_rows.items()},
            "finishes": {name: row["finish"] for name, row in short_rows.items()},
            "lengths": {name: len(row["tokens"]) for name, row in short_rows.items()},
            "requests": short_requests,
        }
        parity["short"] = short_record
        progress("parity-short")
        for rep in (1, 2):
            rows = {}
            requests = []
            for name, (_, prompt) in CASES_BY_NAME.items():
                reset()
                before = snapshot(target)
                row = nf.generate(
                    engine, prompt, f"{arm}-long-{rep}-{name}", worker.sampling(DECISIONS), cap=DECISIONS
                )
                after = snapshot(target)
                record = record_request(name, row, "decode", before, after)
                requests.append(record)
                rows[name] = row
            errors = nf.compare(rows, expected, cap=DECISIONS)
            prefix_errors = {}
            for name, row in rows.items():
                observed = prefix(row)
                q.check_pair(observed, baseline[name])
                prefix_errors[name] = max(
                    abs(a - b) for a, b in zip(observed["scores"], baseline[name]["scores"], strict=True)
                )
            signature = digest(
                {name: [row["tokens"], row["scores"], row["finish"]] for name, row in rows.items()}
            )
            if rep == 2:
                require(signature == parity["long"][0]["signature"], "Non-repeatable clean passes")
            parity["long"].append(
                {
                    "pass": rep,
                    "cap": DECISIONS,
                    "errors": errors,
                    "prefix_errors": prefix_errors,
                    "max_error": max(max(errors.values()), max(prefix_errors.values())),
                    "signature": signature,
                    "digests": {name: digest(row["tokens"]) for name, row in rows.items()},
                    "finishes": {name: row["finish"] for name, row in rows.items()},
                    "lengths": {name: len(row["tokens"]) for name, row in rows.items()},
                    "requests": requests,
                }
            )
            progress(f"parity-long-{rep}")
        # Selected prefill workload parity and exact suffix history.
        for name in TIMED:
            prompt, suffix_ref = prefill_prompt(name, expected)
            reset()
            before = snapshot(target)
            row = nf.generate(
                engine, prompt, f"{arm}-prefill-{name}", worker.sampling(len(suffix_ref["tokens"])), cap=8
            )
            after = snapshot(target)
            request = record_request(name, row, "prefill", before, after)
            q.check_pair(row, suffix_ref)
            max_error = max(abs(a - b) for a, b in zip(row["scores"], suffix_ref["scores"], strict=True))
            parity["prefill"][name] = {
                "digest": digest(row["tokens"]),
                "finish": row["finish"],
                "length": len(row["tokens"]),
                "max_error": max_error,
                "request": request,
            }
        parity["signature"] = parity["long"][0]["signature"]
        parity["repeatable"] = True
        parity["max_error"] = max(
            short_max,
            *(record["max_error"] for record in parity["long"]),
            *(row["max_error"] for row in parity["prefill"].values()),
        )
        require(len(report["clears"]) == PARITY_CLEARS, "Wrong parity cache clear count")
        parity["clear_count"] = len(report["clears"])
        progress("parity")

        timing = {
            "decode": {"english": [], "code": [], "clear_count": 0},
            "prefill": {"english": [], "code": [], "clear_count": 0},
        }
        report["timing"] = timing
        for name in TIMED:
            ref = expected[name]
            require(len(ref["tokens"]) == DECISIONS, "Timed reference length changed")
            for index in range(TRIALS):
                reset()
                before = snapshot(target)
                result = worker.trial(engine, name, f"{arm}-trial-{name}-{index}", ref, suffix=False)
                after = snapshot(target)
                require(result["length"] == DECISIONS, "Timed output length changed")
                require(result["digest"] == digest(ref["tokens"]), "Timed output digest drift")
                require(result["finish"] == ref["finish"], "Timed finish drift")
                for metric in ("ttft", "prompt_tps", "elapsed", "decode_tps"):
                    require(positive(result[metric]), "Invalid timed metric")
                require(result["elapsed"] > result["ttft"], "Invalid elapsed timing")
                record = {
                    "trial": index,
                    "kind": "decode",
                    "digest": result["digest"],
                    "length": result["length"],
                    "finish": result["finish"],
                    "ttft": result["ttft"],
                    "prompt_tps": result["prompt_tps"],
                    "elapsed": result["elapsed"],
                    "decode_tps": result["decode_tps"],
                    "dispatch": {"before": before, "after": after},
                }
                check_dispatch(arm, record, first_request)
                first_request = False
                timing["decode"][name].append(record)
                progress(f"timing-decode-{name}-{index}")
        timing["decode"]["clear_count"] = len(report["clears"]) - PARITY_CLEARS
        prefill_start = len(report["clears"])
        for name in TIMED:
            prompt, suffix_ref = prefill_prompt(name, expected)
            for index in range(TRIALS):
                reset()
                before = snapshot(target)
                result = prefill_trial(
                    engine, name, f"{arm}-prefill-trial-{name}-{index}", prompt, suffix_ref
                )
                after = snapshot(target)
                record = {
                    "trial": index,
                    "kind": "prefill",
                    "digest": result["digest"],
                    "length": result["length"],
                    "finish": result["finish"],
                    "ttft": result["ttft"],
                    "prompt_tps": result["prompt_tps"],
                    "elapsed": result["elapsed"],
                    "decode_tps": result["decode_tps"],
                    "dispatch": {"before": before, "after": after},
                }
                check_dispatch(arm, record, first_request)
                first_request = False
                timing["prefill"][name].append(record)
                progress(f"timing-prefill-{name}-{index}")
        timing["prefill"]["clear_count"] = len(report["clears"]) - prefill_start
        require(len(report["clears"]) == CLEARS, "Wrong total cache clear count")
        final = snapshot(target)
        report["dispatch"] = {
            "stream": modes["stream"],
            "group": modes["group"],
            "counters": final["expert_dispatch"],
            "stream_attr": final["stream_attr"],
            "groups_attr": final["groups_attr"],
            "prefill_count": final["prefill_count"],
            "graph_replays": final["graph_replays"],
            "requests": PARITY_CLEARS,
            "trials": 4 * TRIALS,
        }
        require(report["peak_bytes"] is not None and report["peak_bytes"] > 0, "Missing peak memory")
        progress("complete")
        report["stage"] = "complete"
        report["status"] = "complete"
        save(result_path, report)
        return report
    except BaseException as exc:
        report.update(stage="failed", status="failed", failure=f"{type(exc).__name__}: {exc}")
        try:
            save(result_path, report)
        except Exception:
            pass
        raise


def child_main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("kit", type=Path)
    parser.add_argument("sha256")
    parser.add_argument("outdir", type=Path)
    parser.add_argument("arm")
    parser.add_argument("identity")
    args = parser.parse_args()
    run_arm(args.model, args.kit, args.sha256, args.outdir, args.arm, args.identity)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("model", type=Path)
    run_parser.add_argument("kit", type=Path)
    run_parser.add_argument("manifest_sha256")
    run_parser.add_argument("outdir", type=Path)
    run_parser.add_argument("--component", type=Path)
    run_parser.add_argument("--timeout", type=int, default=ARM_TIMEOUT)
    review_parser = commands.add_parser("review")
    review_parser.add_argument("outdir", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        summary = run(
            args.model,
            args.kit,
            args.manifest_sha256,
            args.outdir,
            timeout=args.timeout,
            component=args.component,
        )
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    else:
        report = review(args.outdir)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
