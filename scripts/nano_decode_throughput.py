"""Bounded MI210 Nano graph-fusion throughput comparison and offline review."""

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

ARMS = ("off-1", "fusion-1", "fusion-2", "off-2")
ORDERS = (("off-1", "fusion-1"), ("fusion-2", "off-2"))
TIMED = ("english", "code")
CASES = ("english", "french", "code", "maths", "json")
FUSION_FLAGS = ("VLLM_CDNA2_NANO_CONV_SILU", "VLLM_CDNA2_NANO_GATED_RMS")
NANO_FLAGS = (
    "VLLM_CDNA2_NANO_4K",
    "VLLM_CDNA2_NANO_GRAPH_4K",
    "VLLM_CDNA2_NANO_PREFILL_4K",
    *FUSION_FLAGS,
)
ATOL = 0.10
ARM_TIMEOUT = 1200
TRIALS = 3
DECISIONS = 64
CLEARS = 21
PARITY_CLEARS = 15
TIMING_CLEARS = 6
HEX = re.compile(r"[0-9a-f]{64}")


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def expected_flags(arm):
    require(arm in ARMS, f"Unknown arm: {arm}")
    fusion = arm.startswith("fusion")
    return {
        "VLLM_CDNA2_NANO_4K": "1",
        "VLLM_CDNA2_NANO_GRAPH_4K": "1",
        "VLLM_CDNA2_NANO_PREFILL_4K": "0",
        "VLLM_CDNA2_NANO_CONV_SILU": "1" if fusion else "0",
        "VLLM_CDNA2_NANO_GATED_RMS": "1" if fusion else "0",
    }


def expected_calls(arm):
    require(arm in ARMS, f"Unknown arm: {arm}")
    enabled = 32 if arm.startswith("fusion") else 0
    return {"conv": enabled, "rms": enabled}


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def hex_digest(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def snapshot(target):
    graph = target.decode_graph
    require(graph is not None and not graph.failed, "Missing or failed decode graph")
    replays = graph.replay_count
    require(type(replays) is int and replays >= 0, "Invalid graph replay counter")
    fusion = getattr(target.model.ordered, "fusion", None)
    return {
        "graph_replays": replays,
        "graph_failed": graph.failed,
        "fusion": None if fusion is None else fusion.receipt(),
    }


def check_dispatch(arm, record, first):
    fusion_arm = arm.startswith("fusion")
    expected = expected_calls(arm)
    endpoints = record.get("dispatch")
    require(isinstance(endpoints, dict), "Missing dispatch record")
    before, after = endpoints.get("before"), endpoints.get("after")
    require(isinstance(before, dict) and isinstance(after, dict), "Missing dispatch snapshot")
    for state in (before, after):
        require(
            type(state.get("graph_replays")) is int
            and state["graph_replays"] >= 0
            and state.get("graph_failed") is False,
            "Invalid graph dispatch state",
        )
    length = record.get("length")
    require(type(length) is int and length >= 2, "Invalid request length for dispatch")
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
    if not fusion_arm:
        require(before.get("fusion") is None and after.get("fusion") is None, "Off arm has fusion dispatch")
        return
    fb, fa = before.get("fusion"), after.get("fusion")
    require(isinstance(fb, dict) and isinstance(fa, dict), "Missing fusion receipt")
    for receipt in (fb, fa):
        require(receipt.get("conv") is True and receipt.get("rms") is True, "Wrong fusion flags")
        require(receipt.get("expected") == expected, "Wrong expected fusion calls")
        require(receipt.get("active") is False, "Fusion dispatch left active")
        require(receipt.get("failed") is False, "Fusion dispatch failed")
        calls = receipt.get("calls")
        require(isinstance(calls, dict), "Missing fusion call counts")
        for key in ("conv", "rms"):
            require(type(calls.get(key)) is int and calls[key] >= 0, "Invalid fusion call count")
        for key in ("warmups", "captures", "replays"):
            require(type(receipt.get(key)) is int and receipt[key] >= 0, "Invalid fusion counter")
    before_calls = {key: fb["calls"][key] for key in ("conv", "rms")}
    after_calls = {key: fa["calls"][key] for key in ("conv", "rms")}
    if first:
        warmups, captures = fb["warmups"], fb["captures"]
        require(
            (warmups, captures) in ((0, 0), (1, 0), (1, 1)),
            f"Invalid initial fusion warmup/capture state: {warmups}/{captures}",
        )
        initial_calls = expected if warmups == 1 else {"conv": 0, "rms": 0}
        require(before_calls == initial_calls, f"Wrong initial fusion calls: {before_calls}")
        require(
            fa["warmups"] == 1 and fa["captures"] == 1,
            f"First request ended with warmups/captures {fa['warmups']}/{fa['captures']}",
        )
        require(after_calls == expected, f"Wrong last-bound fusion calls: {after_calls}")
    else:
        require(
            fb["warmups"] == 1 and fb["captures"] == 1,
            f"Unexpected warmups/captures before replay: {fb['warmups']}/{fb['captures']}",
        )
        require(
            fa["warmups"] == 1 and fa["captures"] == 1,
            f"Warmup/capture changed on a replay request: {fa['warmups']}/{fa['captures']}",
        )
        require(before_calls == expected, f"Wrong prior fusion calls: {before_calls}")
        require(after_calls == expected, f"Wrong last-bound fusion calls: {after_calls}")
    require(
        fa["replays"] - fb["replays"] == graph_delta,
        f"Fusion replay delta {fa['replays'] - fb['replays']} != graph delta {graph_delta}",
    )
    require(
        fa["replays"] == after["graph_replays"],
        f"Fusion replays {fa['replays']} != graph replays {after['graph_replays']}",
    )


def validate_errors(errors, label):
    require(isinstance(errors, dict) and set(errors) == set(CASES), f"Missing parity cases: {label}")
    for name, value in errors.items():
        require(number(value) and 0 <= value <= ATOL, f"Parity error outside bound: {label}/{name}")
    return max(errors.values())


def validate_outputs(record, cap, label):
    require(isinstance(record, dict), f"Missing output record: {label}")
    digests = record.get("digests")
    finishes = record.get("finishes")
    lengths = record.get("lengths")
    for mapping in (digests, finishes, lengths):
        require(isinstance(mapping, dict) and set(mapping) == set(CASES), f"Missing case outputs: {label}")
    for name in CASES:
        require(hex_digest(digests[name]), f"Invalid token digest: {label}/{name}")
        require(finishes[name] in ("length", "stop"), f"Invalid finish: {label}/{name}")
        require(type(lengths[name]) is int and 0 < lengths[name] <= cap, f"Invalid length: {label}/{name}")


def validate_requests(requests, output, label):
    require(isinstance(requests, list) and len(requests) == len(CASES), f"Missing requests: {label}")
    cases = set()
    for record in requests:
        require(isinstance(record, dict), f"Invalid request record: {label}")
        case = record.get("case")
        require(case in CASES and case not in cases, f"Duplicate or unknown request case: {label}")
        cases.add(case)
        require(record.get("length") == output["lengths"][case], f"Request length mismatch: {label}/{case}")
        require(record.get("digest") == output["digests"][case], f"Request digest mismatch: {label}/{case}")
        require(record.get("finish") == output["finishes"][case], f"Request finish mismatch: {label}/{case}")
    require(cases == set(CASES), f"Incomplete request cases: {label}")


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
    validate_requests(short.get("requests"), short, f"{arm}/short")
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
        validate_requests(record.get("requests"), record, label)
    require(passes[0]["signature"] == passes[1]["signature"], f"Non-repeatable passes: {arm}")
    require(
        parity.get("repeatable") is True and parity.get("signature") == passes[0]["signature"], "Bad passes"
    )
    for key in ("digests", "finishes", "lengths"):
        require(passes[0][key] == passes[1][key], f"Non-repeatable {key}: {arm}")
    require(parity.get("clear_count") == PARITY_CLEARS, f"Wrong parity cache clears: {arm}")
    overall = max(short_max, *(record["max_error"] for record in passes))
    require(parity.get("max_error") == overall, f"Wrong parity max error: {arm}")
    require(overall <= ATOL, f"Parity error outside bound: {arm}")


def validate_timing(row, arm):
    timing = row.get("timing")
    require(
        isinstance(timing, dict) and timing.get("clear_count") == TIMING_CLEARS, f"Wrong timing clears: {arm}"
    )
    for name in TIMED:
        trials = timing.get(name)
        require(isinstance(trials, list) and len(trials) == TRIALS, f"Missing timed trials: {arm}/{name}")
        for index, trial in enumerate(trials):
            label = f"{arm}/{name}/{index}"
            require(isinstance(trial, dict) and trial.get("trial") == index, f"Invalid trial: {label}")
            require(hex_digest(trial.get("digest")), f"Missing timing digest: {label}")
            require(trial.get("length") == DECISIONS, f"Wrong timed length: {label}")
            require(trial.get("finish") in ("length", "stop"), f"Wrong timed finish: {label}")
            for metric in ("ttft", "prompt_tps", "elapsed", "decode_tps"):
                require(number(trial.get(metric)) and trial[metric] > 0, f"Invalid timing: {label}/{metric}")
            require(trial["elapsed"] > trial["ttft"], f"Invalid elapsed time: {label}")


def validate_dispatch(row, arm):
    dispatch = row.get("dispatch")
    require(isinstance(dispatch, dict), f"Missing dispatch summary: {arm}")
    fusion_arm = arm.startswith("fusion")
    require(dispatch.get("fusion") is fusion_arm, f"Wrong dispatch mode: {arm}")
    require(dispatch.get("expected_calls") == expected_calls(arm), f"Wrong expected calls: {arm}")
    require(dispatch.get("requests") == 15 and dispatch.get("trials") == 6, f"Wrong request counts: {arm}")
    records = [*row["parity"]["short"]["requests"]]
    for record in row["parity"]["long"]:
        records.extend(record["requests"])
    for name in TIMED:
        records.extend(row["timing"][name])
    require(len(records) == CLEARS, f"Incomplete dispatch sequence: {arm}")
    for index, record in enumerate(records):
        check_dispatch(arm, record, index == 0)
    final = records[-1]["dispatch"]["after"]
    require(dispatch.get("graph_replays") == final["graph_replays"], f"Wrong final graph replays: {arm}")
    if fusion_arm:
        receipt = dispatch.get("receipt")
        require(isinstance(receipt, dict) and receipt == final["fusion"], f"Wrong final receipt: {arm}")
        for key in ("warmups", "captures", "replays", "calls"):
            require(dispatch.get(key) == receipt[key], f"Wrong final fusion {key}: {arm}")
        require(receipt["warmups"] == 1 and receipt["captures"] == 1, f"Wrong capture counts: {arm}")
        require(receipt["replays"] == final["graph_replays"], f"Wrong fusion replays: {arm}")
        require(receipt["calls"] == expected_calls(arm), f"Wrong fusion calls: {arm}")
    else:
        require(dispatch.get("receipt") is None, f"Off arm has fusion receipt: {arm}")
        for key in ("warmups", "captures", "replays", "calls"):
            require(key not in dispatch, f"Off arm has fusion counters: {arm}")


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
    require(
        isinstance(row.get("clears"), list) and len(row["clears"]) == CLEARS, f"Wrong cache clears: {arm}"
    )
    require(
        all(type(value) is int and value == 72 for value in row["clears"]), f"Wrong cache clear count: {arm}"
    )
    require(row.get("clear_count") == CLEARS, f"Wrong total clear count: {arm}")
    validate_parity(row, arm)
    validate_timing(row, arm)
    validate_dispatch(row, arm)


def stats(values):
    require(
        len(values) == TRIALS and all(number(value) and value > 0 for value in values), "Invalid trial values"
    )
    return {"median": statistics.median(values), "minimum": min(values), "maximum": max(values)}


def review(outdir):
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
        require(
            len({row["parity"][key] for row in rows}) == 1,
            f"Mismatched parity {key}",
        )
    # Greedy tokens and stops must match across all arms, without comparing
    # exact float score signatures between different arithmetic paths.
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
    long_outputs = {arm: by_arm[arm]["parity"]["long"][0] for arm in ARMS}
    for name in TIMED:
        for arm in ARMS:
            trials = by_arm[arm]["timing"][name]
            signatures = {(trial["digest"], trial["finish"], trial["length"]) for trial in trials}
            require(len(signatures) == 1, f"Unmatched timed work: {arm}/{name}")
            digest_value, finish, length = next(iter(signatures))
            reference = long_outputs[arm]
            require(
                (digest_value, finish, length)
                == (
                    reference["digests"][name],
                    reference["finishes"][name],
                    reference["lengths"][name],
                )
                and length == DECISIONS,
                f"Timed output drift: {arm}/{name}",
            )
        signatures = {
            (trial["digest"], trial["finish"], trial["length"])
            for arm in ARMS
            for trial in by_arm[arm]["timing"][name]
        }
        require(len(signatures) == 1, f"Cross-arm timed drift: {name}")

    arm_peak = {arm: by_arm[arm]["peak_bytes"] for arm in ARMS}
    orders = []
    warnings = []
    for label, pair in zip(("off-first", "fusion-first"), ORDERS, strict=True):
        off_arm = next(arm for arm in pair if arm.startswith("off"))
        fusion_arm = next(arm for arm in pair if arm.startswith("fusion"))
        prompts = {}
        for name in TIMED:
            prompt_stats = {"off": {}, "fusion": {}}
            for side, arm in (("off", off_arm), ("fusion", fusion_arm)):
                trials = by_arm[arm]["timing"][name]
                for metric in ("decode_tps", "ttft", "prompt_tps", "elapsed"):
                    prompt_stats[side][metric] = stats([trial[metric] for trial in trials])
            delta = {}
            ratio = {}
            speedup = {}
            for metric in ("decode_tps", "ttft", "prompt_tps", "elapsed"):
                off_median = prompt_stats["off"][metric]["median"]
                fusion_median = prompt_stats["fusion"][metric]["median"]
                delta[metric] = fusion_median - off_median
                ratio[metric] = fusion_median / off_median
                speedup[metric] = (
                    fusion_median / off_median
                    if metric in ("decode_tps", "prompt_tps")
                    else off_median / fusion_median
                )
            prompts[name] = {
                "off": prompt_stats["off"],
                "fusion": prompt_stats["fusion"],
                "delta": delta,
                "ratio": ratio,
                "speedup": speedup,
            }
            if delta["ttft"] > 0:
                warnings.append(
                    {"order": label, "prompt": name, "metric": "ttft", "message": "TTFT regressed"}
                )
            if delta["prompt_tps"] < 0:
                warnings.append(
                    {
                        "order": label,
                        "prompt": name,
                        "metric": "prompt_tps",
                        "message": "Prompt rate regressed",
                    }
                )
            if delta["elapsed"] > 0:
                warnings.append(
                    {"order": label, "prompt": name, "metric": "elapsed", "message": "Elapsed time regressed"}
                )
        peak = {
            "off": arm_peak[off_arm],
            "fusion": arm_peak[fusion_arm],
            "delta": arm_peak[fusion_arm] - arm_peak[off_arm],
            "ratio": arm_peak[fusion_arm] / arm_peak[off_arm],
        }
        if peak["delta"] > 0:
            warnings.append(
                {"order": label, "prompt": None, "metric": "peak_bytes", "message": "Peak memory regressed"}
            )
        orders.append(
            {
                "label": label,
                "order": list(pair),
                "arms": {"off": off_arm, "fusion": fusion_arm},
                "prompts": prompts,
                "peak_bytes": peak,
            }
        )
    higher = all(
        order["prompts"][name]["fusion"]["decode_tps"]["median"]
        > order["prompts"][name]["off"]["decode_tps"]["median"]
        for order in orders
        for name in TIMED
    )
    action = "accept" if higher else "retain-default"
    max_error = max(by_arm[arm]["parity"]["max_error"] for arm in ARMS)
    summary = {
        "arms": list(ARMS),
        "manifest": rows[0]["manifest"],
        "identity": rows[0]["identity"],
        "wheel": rows[0]["wheel"],
        "checkpoint": rows[0]["checkpoint"],
        "hardware": hardware,
        "compiler": compiler,
        "arm_peak_bytes": arm_peak,
        "parity_max_error": max_error,
        "parity_signature": {arm: by_arm[arm]["parity"]["signature"] for arm in ARMS},
        "decode_tps_higher_all_orders_prompts": higher,
        "clears_per_arm": {arm: by_arm[arm]["clear_count"] for arm in ARMS},
        "trials_per_prompt": TRIALS,
    }
    return {"action": action, "orders": orders, "warnings": warnings, "summary": summary}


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


def reset_qualification_state(target, arm, new_dispatch):
    require(arm in ARMS, f"Unknown arm: {arm}")
    fusion_arm = arm.startswith("fusion")
    graph = target.decode_graph
    if graph is not None:
        graph.invalidate()
        graph.replay_count = 0
        require(
            graph.failed is False and graph.owner is None and graph.replay_count == 0,
            "Decode graph did not reset cleanly",
        )
    ordered = target.model.ordered
    previous = getattr(ordered, "fusion", None)
    if fusion_arm:
        dispatch = new_dispatch()
        require(dispatch is not previous, "Fusion dispatch was not replaced")
        ordered.fusion = dispatch
        receipt = dispatch.receipt()
        require(receipt.get("conv") is True and receipt.get("rms") is True, "Wrong fresh fusion flags")
        require(receipt.get("expected") == expected_calls(arm), "Wrong fresh expected fusion calls")
        require(
            receipt.get("warmups") == 0
            and receipt.get("captures") == 0
            and receipt.get("replays") == 0
            and receipt.get("calls") == {"conv": 0, "rms": 0}
            and receipt.get("active") is False
            and receipt.get("failed") is False,
            "Fusion dispatch did not reset cleanly",
        )
        return dispatch
    require(previous is None, "Off arm has fusion dispatch")
    return None


def spawn_arm(model, kit, checksum, out, arm, identity, timeout):
    env = arm_environment(os.environ, arm)
    code = "from scripts.nano_decode_throughput import child_main; child_main()"
    command = [
        sys.executable,
        "-c",
        code,
        str(model),
        str(kit),
        checksum,
        str(out),
        arm,
        identity,
    ]
    logs = out / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (logs / f"{arm}.log").open("wb") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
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


def run(model, kit, checksum, outdir, *, launch=None, timeout=ARM_TIMEOUT):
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
    }
    save(out / "summary.json", summary)
    try:
        for arm in ARMS:
            summary["attempted_order"].append(arm)
            summary["stage"] = arm
            save(out / "summary.json", summary)
            if launch is None:
                spawn_arm(model, kit, checksum, out, arm, identity_digest, timeout)
            else:
                launch(arm)
            result_path = out / f"{arm}.json"
            require_file = check
            require_file(result_path.is_file(), f"Missing result for {arm}")
            result = read(result_path)
            require_file(result.get("arm") == arm, f"Wrong arm file: {arm}")
            require_file(
                result.get("stage") == "complete" and result.get("status") == "complete",
                f"Incomplete arm: {arm}",
            )
            require_file(result.get("identity") == identity_digest, f"Changed identity: {arm}")
            require_file(result.get("manifest") == checksum, f"Changed manifest: {arm}")
            require_file(result.get("flags") == expected_flags(arm), f"Wrong flags: {arm}")
            require_file(result.get("wheel") == wheel, f"Changed wheel: {arm}")
            require_file(result.get("checkpoint") == checkpoint, f"Changed checkpoint: {arm}")
            require_file(
                isinstance(result.get("hardware"), dict) and result["hardware"], f"Missing hardware: {arm}"
            )
            require_file(
                isinstance(result.get("compiler"), dict) and result["compiler"], f"Missing compiler: {arm}"
            )
            require_file(
                isinstance(result.get("checkpoint"), dict) and result["checkpoint"],
                f"Missing checkpoint: {arm}",
            )
            require_file(isinstance(result.get("wheel"), dict) and result["wheel"], f"Missing wheel: {arm}")
            if summary["hardware"] is None:
                summary["hardware"] = result["hardware"]
                summary["compiler"] = result["compiler"]
            else:
                require_file(result.get("hardware") == summary["hardware"], f"Changed hardware: {arm}")
                require_file(result.get("compiler") == summary["compiler"], f"Changed compiler: {arm}")
            require_file(
                isinstance(result.get("peak_bytes"), int) and result["peak_bytes"] > 0,
                f"Missing peak memory: {arm}",
            )
            summary["order"].append(arm)
            summary["arm_peak_bytes"][arm] = result["peak_bytes"]
            save(out / "summary.json", summary)
    except BaseException as exc:
        summary.update(status="failed", failure=f"{type(exc).__name__}: {exc}")
        save(out / "summary.json", summary)
        raise
    summary["status"] = "complete"
    summary.pop("stage", None)
    save(out / "summary.json", summary)
    return summary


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
    fusion_arm = arm.startswith("fusion")
    flags = expected_flags(arm)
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
    require(layout.petit_tiles(candidate=True, draft=False) == (0, 0), "Fusion requires default Petit layout")
    require(layout.single_widths((0, 0)) is None, "Fusion requires default single layout")
    require(candidate.expert_options() == (16, False), "Fusion requires default expert layout")
    require(candidate.fusion_options() == (fusion_arm, fusion_arm), "Wrong fusion options")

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
        require(not target.prefill and not target.model.ordered.prefill, "Prefill enabled")
        context = engine.vllm_config.compilation_config.static_forward_context
        require(
            not [item for item in context.values() if getattr(item, "is_draft_layer", False)], "Draft present"
        )
        ordered = target.model.ordered
        fusion = getattr(ordered, "fusion", None)
        if fusion_arm:
            require(isinstance(fusion, candidate.FusionDispatch), "Missing fusion dispatch")
            require(
                fusion.receipt()["conv"] is True and fusion.receipt()["rms"] is True, "Wrong fusion dispatch"
            )
            require(fusion.receipt()["expected"] == expected_calls(arm), "Wrong fusion expected calls")
        else:
            require(fusion is None, "Off arm has fusion dispatch")
            require(
                not hasattr(ordered, "conv_count") and not hasattr(ordered, "rms_count"),
                "Off arm has fusion counters",
            )
        fusion = reset_qualification_state(
            target,
            arm,
            lambda: candidate.FusionDispatch(conv=True, rms=True),
        )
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

        def record_request(case, row, length, before, after):
            nonlocal first_request
            record = {
                "case": case,
                "length": length,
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
        }
        report["parity"] = parity
        short_rows = {}
        short_requests = []
        for name, (_, prompt) in CASES_BY_NAME.items():
            reset()
            before = snapshot(target)
            row = nf.generate(engine, prompt, f"{arm}-short-{name}", worker.sampling(8), cap=8)
            after = snapshot(target)
            record = record_request(name, row, len(row["tokens"]), before, after)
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
                    engine,
                    prompt,
                    f"{arm}-long-{rep}-{name}",
                    worker.sampling(DECISIONS),
                    cap=DECISIONS,
                )
                after = snapshot(target)
                record = record_request(name, row, len(row["tokens"]), before, after)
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
        parity["signature"] = parity["long"][0]["signature"]
        parity["repeatable"] = True
        parity["clear_count"] = len(report["clears"])
        parity["max_error"] = max(short_max, *(record["max_error"] for record in parity["long"]))
        require(len(report["clears"]) == PARITY_CLEARS, "Wrong parity cache clear count")
        progress("parity")

        timing = {"english": [], "code": [], "clear_count": 0}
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
                    require(number(result[metric]) and result[metric] > 0, "Invalid timed metric")
                require(result["elapsed"] > result["ttft"], "Invalid elapsed timing")
                record = {
                    "trial": index,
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
                timing[name].append(record)
                progress(f"timing-{name}-{index}")
        timing["clear_count"] = len(report["clears"]) - PARITY_CLEARS
        require(len(report["clears"]) == CLEARS, "Wrong total cache clear count")
        final = snapshot(target)
        dispatch = {
            "fusion": fusion_arm,
            "expected_calls": expected_calls(arm),
            "requests": parity["clear_count"],
            "trials": TRIALS * len(TIMED),
            "graph_replays": final["graph_replays"],
            "receipt": None if fusion is None else fusion.receipt(),
        }
        if fusion is not None:
            receipt = fusion.receipt()
            dispatch.update(
                warmups=receipt["warmups"],
                captures=receipt["captures"],
                replays=receipt["replays"],
                calls=receipt["calls"],
            )
        report["dispatch"] = dispatch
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
    review_parser = commands.add_parser("review")
    review_parser.add_argument("outdir", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        summary = run(args.model, args.kit, args.manifest_sha256, args.outdir)
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    else:
        report = review(args.outdir)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
