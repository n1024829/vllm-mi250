"""Bounded MI210 Nano prefill comparison and offline review."""

import argparse
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5_nano import prefill_profile
from vllm_cdna2.models.mistral5_nano.nano_full import CASES as SEALED_CASES

ARMS = ("control-1", "candidate-1", "candidate-2", "control-2")
ORDERS = (("control-1", "candidate-1"), ("candidate-2", "control-2"))
SEALED = ("english", "french", "code", "maths", "json")
SEALED_PROMPT = {name: ids for name, (_, ids) in SEALED_CASES.items()}
WORKLOADS = {
    "p511": {"length": 511, "cap": 8, "ignore_eos": True, "fixture": "repeat"},
    "p512": {"length": 512, "cap": 8, "ignore_eos": True, "fixture": "repeat"},
    "p513": {"length": 513, "cap": 8, "ignore_eos": True, "fixture": "repeat"},
    "p2048": {"length": 2048, "cap": 8, "ignore_eos": True, "fixture": "repeat"},
    "p2049": {"length": 2049, "cap": 8, "ignore_eos": True, "fixture": "repeat"},
    "boundary-4088": {"length": 4088, "cap": 8, "ignore_eos": True, "fixture": "sealed"},
    "repeat-3968": {"length": 3968, "cap": 128, "ignore_eos": True, "fixture": "repeat"},
    "natural-3968": {"length": 3968, "cap": 128, "ignore_eos": True, "fixture": "natural"},
}
BOUNDARY = tuple(WORKLOADS)
DECISION_WORKLOADS = ("boundary-4088",)
ATOL = 0.10
ARM_TIMEOUT = 3600
TRIALS = 3
COLD_TRIALS = 1
DECISIONS = 64
CAP = 8
ROUTED_LAYERS = 28
CANDIDATE_TILES = (16, 32, 64, 128)
INDEX_MODES = ("scalar", "mfma")
TILE_FLAG = "VLLM_CDNA2_NANO_PREFILL_TILE"
INDEX_FLAG = "VLLM_CDNA2_NANO_INDEX"
FUSION_FLAGS = ("VLLM_CDNA2_NANO_CONV_SILU", "VLLM_CDNA2_NANO_GATED_RMS")
NANO_FLAGS = (
    "VLLM_CDNA2_NANO_4K",
    "VLLM_CDNA2_NANO_GRAPH_4K",
    "VLLM_CDNA2_NANO_PREFILL_4K",
    TILE_FLAG,
    INDEX_FLAG,
    *FUSION_FLAGS,
)
PARITY_CLEARS = 4 * len(SEALED) + len(BOUNDARY)
TIMING_CLEARS = (COLD_TRIALS + TRIALS) * len(BOUNDARY)
CLEARS = PARITY_CLEARS + TIMING_CLEARS
HEX = re.compile(r"[0-9a-f]{64}")
NATURAL_TEXT = (
    "The river runs past the old stone bridge before turning through the valley. "
    "Farmers watch the weather in the morning and bring the carts home at dusk. "
    "This fixed passage is repeated for a deterministic long-text token fixture."
)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate_config(candidate_tile=32, candidate_index="scalar", graph=1):
    require(
        type(candidate_tile) is int and candidate_tile in CANDIDATE_TILES,
        "Expected candidate tile 16, 32, 64 or 128",
    )
    require(candidate_index in INDEX_MODES, "Expected candidate index scalar or mfma")
    require(type(graph) is int and graph in (0, 1), "Expected graph flag 0 or 1")
    return {
        "candidate_tile": candidate_tile,
        "candidate_index": candidate_index,
        "graph": graph,
    }


def check_config(config):
    require(
        isinstance(config, dict)
        and set(config)
        == {
            "candidate_tile",
            "candidate_index",
            "graph",
        },
        "Invalid comparison config",
    )
    return validate_config(config["candidate_tile"], config["candidate_index"], config["graph"])


def expected_flags(arm, candidate_tile=32, candidate_index="scalar", graph=1):
    require(arm in ARMS, f"Unknown arm: {arm}")
    config = validate_config(candidate_tile, candidate_index, graph)
    candidate = arm.startswith("candidate")
    return {
        "VLLM_CDNA2_NANO_4K": "1",
        "VLLM_CDNA2_NANO_GRAPH_4K": str(config["graph"]),
        "VLLM_CDNA2_NANO_PREFILL_4K": "1",
        TILE_FLAG: str(config["candidate_tile"] if candidate else 64),
        INDEX_FLAG: config["candidate_index"] if candidate else "scalar",
        FUSION_FLAGS[0]: "0",
        FUSION_FLAGS[1]: "0",
    }


def expected_tile(arm, config):
    return config["candidate_tile"] if arm.startswith("candidate") else 64


def expected_index(arm, config):
    return config["candidate_index"] if arm.startswith("candidate") else "scalar"


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def hex_digest(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def repeated_prompt(length):
    from vllm_cdna2.models.mistral5_nano.nano_full import CASES

    require(type(length) is int and 0 < length <= 4096, "Invalid repeated prompt length")
    body = []
    for name in ("english", "code", "french"):
        body.extend(CASES[name][1][1:])
    repeated = (body * ((length - 1 + len(body) - 1) // len(body)))[: length - 1]
    return [1, *repeated]


def natural_prompt(tokenizer, length=3968):
    ids = tokenizer.encode(NATURAL_TEXT)
    require(
        isinstance(ids, list) and len(ids) > 1 and ids[0] == 1 and all(type(i) is int for i in ids),
        "Unexpected natural-text tokenization",
    )
    body = ids[1:]
    repeated = (body * ((length - 1 + len(body) - 1) // len(body)))[: length - 1]
    return [ids[0], *repeated]


def workload_prompt(case, tokenizer=None):
    require(case in WORKLOADS, f"Unknown boundary workload: {case}")
    info = WORKLOADS[case]
    fixture = info["fixture"]
    if fixture == "natural":
        require(tokenizer is not None, "Natural prompt requires the locked tokenizer")
        prompt = natural_prompt(tokenizer, info["length"])
    else:
        prompt = repeated_prompt(info["length"])
    require(len(prompt) == info["length"], f"Wrong prompt length: {case}")
    if case == "boundary-4088":
        from vllm_cdna2.models.mistral5_nano import performance

        require(digest(prompt) == performance.BOUNDARY_INPUT, "Changed sealed 4088 prompt fixture")
    return prompt


def expected_prefill_delta(prompt_length):
    return prefill_profile.expected(prompt_length)["prefill_dispatches"]


def single_row_prefill_chunks(prompt_length):
    """One-row prefill tail chunks that also pass through DecodeGraph/Replay."""
    return sum(size == 1 for size in prefill_profile.chunks(prompt_length))


def expected_graph_replay_delta(prompt_length, length, captures):
    """Body replay count for one request including a one-row prefill tail."""
    tail = single_row_prefill_chunks(prompt_length)
    total = (length - 1) + tail
    # A fresh body Replay warms once before its capture call; both body/head
    # captures may be recorded, but only the body warmup is uncounted.
    return total - 1 if captures else total


def snapshot(target, arm, config):
    graph = target.decode_graph
    if config["graph"]:
        require(graph is not None and not graph.failed, "Missing or failed decode graph")
        replays = graph.replay_count
        require(type(replays) is int and replays >= 0, "Invalid graph replay counter")
    else:
        require(graph is None, "Decode graph present with graph flag off")
        replays = 0
    ordered = target.model.ordered
    prefill_count = getattr(ordered, "prefill_count", None)
    require(type(prefill_count) is int and prefill_count >= 0, "Invalid prefill counter")
    require(getattr(ordered, "fusion", None) is None, "Fusion dispatch present")
    tile_attr = getattr(ordered, "prefill_tile", None)
    want_tile = expected_tile(arm, config) if arm.startswith("candidate") else None
    require(tile_attr == want_tile, "Wrong prefill tile attribute")
    index = os.environ.get(INDEX_FLAG, "scalar")
    require(index == expected_index(arm, config), "Wrong index mode")
    return {
        "graph_replays": replays,
        "graph_failed": False,
        "prefill_count": prefill_count,
        "fusion": None,
        "ordered_tile": tile_attr,
        "index": index,
    }


def reset_qualification_state(target, arm, config):
    require(arm in ARMS, f"Unknown arm: {arm}")
    config = check_config(config)
    graph = target.decode_graph
    if config["graph"]:
        require(graph is not None, "Missing decode graph")
        graph.invalidate()
        graph.replay_count = 0
        require(
            graph.failed is False and graph.owner is None and graph.replay_count == 0,
            "Decode graph did not reset cleanly",
        )
    else:
        require(graph is None, "Decode graph present with graph flag off")
    ordered = target.model.ordered
    require(getattr(ordered, "fusion", None) is None, "Fusion dispatch present")
    require(type(getattr(ordered, "prefill_count", None)) is int, "Missing prefill counter")
    ordered.prefill_count = 0
    if arm.startswith("candidate"):
        require(
            getattr(ordered, "prefill_tile", None) == config["candidate_tile"],
            "Wrong fresh prefill tile",
        )
    else:
        require(not hasattr(ordered, "prefill_tile"), "Control has candidate tile attribute")
        require(not hasattr(ordered, "fusion"), "Control has candidate fusion attribute")
    require(not hasattr(ordered, "tile_count"), "Unexpected prefill tile counter")
    return None if graph is None else graph


def check_dispatch(arm, config, record, *, observer=False):
    require(isinstance(record, dict), "Invalid request record")
    prompt_length = record.get("prompt_length")
    length = record.get("length")
    require(type(prompt_length) is int and prompt_length > 0, "Invalid prompt length")
    require(type(length) is int and length > 0, "Invalid generated length")
    captures = record.get("captures")
    require(isinstance(captures, list), "Missing captures")
    require(all(number(value) and value > 0 for value in captures), "Invalid capture time")
    dispatch = record.get("dispatch")
    require(isinstance(dispatch, dict), "Missing dispatch record")
    before, after = dispatch.get("before"), dispatch.get("after")
    require(isinstance(before, dict) and isinstance(after, dict), "Missing dispatch snapshot")
    want_tile = expected_tile(arm, config) if arm.startswith("candidate") else None
    for state in (before, after):
        require(
            type(state.get("graph_replays")) is int
            and state["graph_replays"] >= 0
            and state.get("graph_failed") is False
            and type(state.get("prefill_count")) is int
            and state["prefill_count"] >= 0
            and state.get("fusion") is None
            and state.get("ordered_tile") == want_tile
            and state.get("index") == expected_index(arm, config),
            "Invalid dispatch snapshot",
        )
        if not config["graph"]:
            require(state["graph_replays"] == 0, "Graph replay with graph flag off")
    require(after["prefill_count"] >= before["prefill_count"], "Prefill counter regressed")
    require(after["graph_replays"] >= before["graph_replays"], "Graph replay counter regressed")
    prefill_delta = after["prefill_count"] - before["prefill_count"]
    want_prefill = 0 if observer else expected_prefill_delta(prompt_length)
    require(
        prefill_delta == want_prefill,
        f"Wrong prefill delta {prefill_delta} != {want_prefill} for prompt {prompt_length}",
    )
    graph_delta = after["graph_replays"] - before["graph_replays"]
    if not config["graph"] or observer:
        require(graph_delta == 0 and captures == [], "Unexpected graph activity")
        return
    count = len(captures)
    require(count in (0, 1, 2), f"Unexpected capture count {count}")
    if length <= 2 and count == 0 and graph_delta == 0:
        # A fresh short request can consume its only eligible forward as
        # Replay warmup, without reaching a capture call.
        return
    expected = expected_graph_replay_delta(prompt_length, length, captures)
    require(
        graph_delta == expected,
        f"Wrong graph replay delta {graph_delta} != {expected} for prompt {prompt_length} length {length}",
    )


def validate_snapshot(state, arm, config):
    require(isinstance(state, dict), "Missing snapshot")
    want_tile = expected_tile(arm, config) if arm.startswith("candidate") else None
    require(
        type(state.get("graph_replays")) is int
        and state["graph_replays"] >= 0
        and state.get("graph_failed") is False
        and type(state.get("prefill_count")) is int
        and state["prefill_count"] >= 0
        and state.get("fusion") is None
        and state.get("ordered_tile") == want_tile
        and state.get("index") == expected_index(arm, config),
        "Invalid snapshot",
    )
    if not config["graph"]:
        require(state["graph_replays"] == 0, "Graph replay with graph flag off")


def validate_errors(errors, label):
    require(isinstance(errors, dict) and set(errors) == set(SEALED), f"Missing parity cases: {label}")
    for name, value in errors.items():
        require(number(value) and 0 <= value <= ATOL, f"Parity error outside bound: {label}/{name}")
    return max(errors.values())


def validate_outputs(record, cap, label):
    require(isinstance(record, dict), f"Missing output record: {label}")
    digests = record.get("digests")
    finishes = record.get("finishes")
    lengths = record.get("lengths")
    for mapping in (digests, finishes, lengths):
        require(isinstance(mapping, dict) and set(mapping) == set(SEALED), f"Missing case outputs: {label}")
    for name in SEALED:
        require(hex_digest(digests[name]), f"Invalid token digest: {label}/{name}")
        require(finishes[name] in ("length", "stop"), f"Invalid finish: {label}/{name}")
        require(type(lengths[name]) is int and 0 < lengths[name] <= cap, f"Invalid length: {label}/{name}")


def validate_request(arm, config, record, prompt_length, output, label, *, observer=False):
    require(isinstance(record, dict), f"Invalid request record: {label}")
    require(record.get("prompt_length") == prompt_length, f"Prompt length mismatch: {label}")
    require(record.get("length") == output["lengths"][record.get("case")], f"Length mismatch: {label}")
    require(record.get("digest") == output["digests"][record.get("case")], f"Digest mismatch: {label}")
    require(record.get("finish") == output["finishes"][record.get("case")], f"Finish mismatch: {label}")
    require(record.get("profiled") is False, f"Profiled parity request: {label}")
    check_dispatch(arm, config, record, observer=observer)


def validate_requests(requests, output, label):
    require(isinstance(requests, list) and len(requests) == len(SEALED), f"Missing requests: {label}")
    cases = set()
    for record in requests:
        require(isinstance(record, dict), f"Invalid request record: {label}")
        case = record.get("case")
        require(case in SEALED and case not in cases, f"Duplicate or unknown request case: {label}")
        cases.add(case)
        require(record.get("length") == output["lengths"][case], f"Request length mismatch: {label}/{case}")
        require(record.get("digest") == output["digests"][case], f"Request digest mismatch: {label}/{case}")
        require(record.get("finish") == output["finishes"][case], f"Request finish mismatch: {label}/{case}")
        require(
            record.get("prompt_length") == len(SEALED_PROMPT[case]), f"Wrong prompt length: {label}/{case}"
        )
    require(cases == set(SEALED), f"Incomplete request cases: {label}")


def validate_parity(row, arm, config):
    from vllm_cdna2.models.mistral5_nano import performance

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
    for record in short["requests"]:
        validate_request(arm, config, record, record["prompt_length"], short, f"{arm}/short/{record['case']}")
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
        for request in record["requests"]:
            validate_request(
                arm, config, request, request["prompt_length"], record, f"{label}/{request['case']}"
            )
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

    route = parity.get("route")
    require(isinstance(route, dict), f"Missing route observer: {arm}")
    check_layer_inventory()
    require(
        isinstance(route.get("cases"), dict) and set(route["cases"]) == set(SEALED),
        f"Missing route cases: {arm}",
    )
    route_digests = {}
    for name in SEALED:
        record = route["cases"][name]
        require(
            isinstance(record, dict) and record.get("case") == name, f"Invalid route record: {arm}/{name}"
        )
        require(hex_digest(record.get("route_digest")), f"Invalid route digest: {arm}/{name}")
        require(hex_digest(record.get("digest")), f"Invalid route output digest: {arm}/{name}")
        require(record.get("finish") in ("length", "stop"), f"Invalid route finish: {arm}/{name}")
        require(
            type(record.get("length")) is int and 0 < record["length"] <= CAP,
            f"Invalid route length: {arm}/{name}",
        )
        require(
            record.get("prompt_length") == len(SEALED_PROMPT[name]),
            f"Wrong route prompt length: {arm}/{name}",
        )
        require(
            record.get("route_calls") == ROUTED_LAYERS * record["length"],
            f"Wrong route call count: {arm}/{name}",
        )
        require(
            record.get("route_rows") == ROUTED_LAYERS * (record["prompt_length"] + record["length"] - 1),
            f"Wrong route row count: {arm}/{name}",
        )
        require(record.get("observer") is True, f"Route observer record missing: {arm}/{name}")
        require(record.get("profiled") is False, f"Profiled route request: {arm}/{name}")
        check_dispatch(arm, config, record, observer=True)
        route_digests[name] = record["route_digest"]
    require(route.get("signature") == digest(route_digests), f"Wrong route signature: {arm}")
    require(route.get("clear_count") == len(SEALED), f"Wrong route clears: {arm}")

    boundary = parity.get("boundary")
    require(isinstance(boundary, dict) and set(boundary) == set(BOUNDARY), f"Missing boundary records: {arm}")
    require(parity.get("boundary_clear_count") == len(BOUNDARY), f"Wrong boundary clears: {arm}")
    for case in BOUNDARY:
        info = WORKLOADS[case]
        record = boundary[case]
        label = f"{arm}/{case}"
        require(isinstance(record, dict) and record.get("case") == case, f"Invalid boundary record: {label}")
        require(record.get("prompt_length") == info["length"], f"Wrong boundary prompt length: {label}")
        require(hex_digest(record.get("prompt_digest")), f"Missing prompt digest: {label}")
        if info["fixture"] != "natural":
            require(
                record["prompt_digest"] == digest(repeated_prompt(info["length"])),
                f"Changed repeated prompt digest: {label}",
            )
        require(
            record.get("cap") == info["cap"] and record.get("ignore_eos") is True,
            f"Wrong boundary cap: {label}",
        )
        require(
            record.get("finish") == "length" and record.get("length") == info["cap"],
            f"Wrong boundary stop: {label}",
        )
        require(hex_digest(record.get("digest")), f"Missing boundary token digest: {label}")
        scores = record.get("scores")
        require(
            isinstance(scores, list)
            and len(scores) == record["length"]
            and all(number(value) for value in scores),
            f"Invalid boundary scores: {label}",
        )
        require(hex_digest(record.get("first_decode")), f"Missing first decode digest: {label}")
        require(record.get("profiled") is False, f"Profiled boundary request: {label}")
        if case == "boundary-4088":
            require(
                record["prompt_digest"] == performance.BOUNDARY_INPUT,
                f"Changed sealed boundary input: {label}",
            )
            require(record["digest"] == performance.BOUNDARY_OUTPUT, f"4K output drift: {label}")
        check_dispatch(arm, config, record)
    return short_max, max(record["max_error"] for record in passes)


def validate_trial(arm, config, trial, case, phase, index=None):
    info = WORKLOADS[case]
    label = f"{arm}/{case}/{phase}" + ("" if index is None else f"/{index}")
    require(isinstance(trial, dict), f"Invalid timing trial: {label}")
    require(trial.get("prompt_length") == info["length"], f"Wrong timing prompt length: {label}")
    require(
        trial.get("length") == info["cap"] and trial.get("finish") == "length", f"Wrong timing stop: {label}"
    )
    require(hex_digest(trial.get("digest")), f"Missing timing digest: {label}")
    require(trial.get("profiled") is False, f"Profiled timing trial: {label}")
    if phase == "first":
        require(trial.get("phase") == "first", f"Wrong timing phase: {label}")
    else:
        require(
            trial.get("phase") == "warm" and trial.get("trial") == index, f"Invalid timing trial: {label}"
        )
    for metric in ("ttft", "prompt_tps", "device_prefill", "elapsed", "decode_tps", "output_tps"):
        require(number(trial.get(metric)) and trial[metric] > 0, f"Invalid timing: {label}/{metric}")
    require(trial["elapsed"] > trial["ttft"], f"Invalid elapsed time: {label}")
    require(trial["device_prefill"] <= trial["elapsed"], f"Invalid device prefill span: {label}")
    require(
        math.isclose(trial["prompt_tps"] * trial["ttft"], info["length"], rel_tol=1e-9),
        f"Prompt rate drift: {label}",
    )
    require(
        math.isclose(trial["output_tps"] * trial["elapsed"], info["cap"], rel_tol=1e-9),
        f"Output rate drift: {label}",
    )
    captures = trial.get("captures")
    require(isinstance(captures, list), f"Missing timing captures: {label}")
    check_dispatch(arm, config, trial)
    if config["graph"]:
        if phase == "first":
            require(len(captures) in (1, 2), f"Missing first-use capture: {label}")
        else:
            require(captures == [], f"Capture during warm timing: {label}")
    else:
        require(captures == [], f"Capture with graph off: {label}")


def validate_timing(row, arm, config):
    timing = row.get("timing")
    require(isinstance(timing, dict), f"Missing timing: {arm}")
    require(timing.get("clear_count") == TIMING_CLEARS, f"Wrong timing clears: {arm}")
    require(set(timing) == {"clear_count", *BOUNDARY}, f"Unexpected timing cases: {arm}")
    for case in BOUNDARY:
        block = timing[case]
        require(
            isinstance(block, dict) and set(block) == {"first", "warm"}, f"Missing timing block: {arm}/{case}"
        )
        validate_trial(arm, config, block["first"], case, "first")
        warm = block["warm"]
        require(isinstance(warm, list) and len(warm) == TRIALS, f"Missing warm trials: {arm}/{case}")
        for index, trial in enumerate(warm):
            validate_trial(arm, config, trial, case, "warm", index)


def collect_requests(row):
    parity = row["parity"]
    sequence = []
    sequence.extend(parity["short"]["requests"])
    for record in parity["long"]:
        sequence.extend(record["requests"])
    sequence.extend(parity["route"]["cases"][name] for name in SEALED)
    sequence.extend(parity["boundary"][case] for case in BOUNDARY)
    for case in BOUNDARY:
        block = row["timing"][case]
        sequence.append(block["first"])
        sequence.extend(block["warm"])
    return sequence


def validate_dispatch_summary(row, arm, config):
    require(isinstance(row.get("capture_seconds"), list), f"Missing capture list: {arm}")
    require(
        all(number(value) and value > 0 for value in row["capture_seconds"]), f"Invalid capture time: {arm}"
    )
    if config["graph"]:
        require(row["capture_seconds"], f"Missing graph captures: {arm}")
    else:
        require(row["capture_seconds"] == [], f"Capture with graph off: {arm}")
    initial = row.get("initial")
    validate_snapshot(initial, arm, config)
    sequence = collect_requests(row)
    previous = initial
    for record in sequence:
        before, after = record["dispatch"]["before"], record["dispatch"]["after"]
        validate_snapshot(before, arm, config)
        validate_snapshot(after, arm, config)
        require(before == previous, f"Discontinuous dispatch snapshot: {arm}")
        previous = after
    dispatch = row.get("dispatch")
    require(isinstance(dispatch, dict), f"Missing dispatch summary: {arm}")
    require(dispatch.get("prefill") is True, f"Wrong dispatch mode: {arm}")
    require(dispatch.get("graph") is bool(config["graph"]), f"Wrong graph mode: {arm}")
    require(dispatch.get("tile") == expected_tile(arm, config), f"Wrong dispatch tile: {arm}")
    require(dispatch.get("index") == expected_index(arm, config), f"Wrong dispatch index: {arm}")
    require(dispatch.get("requests") == len(sequence), f"Wrong dispatch request count: {arm}")
    require(dispatch.get("parity_requests") == PARITY_CLEARS, f"Wrong parity request count: {arm}")
    require(dispatch.get("timing_requests") == TIMING_CLEARS, f"Wrong timing request count: {arm}")
    require(dispatch.get("graph_replays") == previous["graph_replays"], f"Wrong final graph replays: {arm}")
    require(dispatch.get("prefill_count") == previous["prefill_count"], f"Wrong final prefill count: {arm}")
    require(dispatch.get("captures") == len(row["capture_seconds"]), f"Wrong capture count: {arm}")
    require(
        row["capture_seconds"] == [value for record in sequence for value in record.get("captures", [])],
        f"Capture list mismatch: {arm}",
    )
    require(
        dispatch.get("expected_prefill_count")
        == sum(
            expected_prefill_delta(record["prompt_length"])
            for record in sequence
            if not record.get("observer")
        ),
        f"Wrong expected prefill count: {arm}",
    )


def validate_arm(row, arm):
    require(row.get("arm") == arm, f"Wrong arm identity: {arm}")
    require(row.get("stage") == "complete" and row.get("status") == "complete", f"Incomplete arm: {arm}")
    config = check_config(row.get("config"))
    require(row.get("flags") == expected_flags(arm, **config), f"Wrong flags: {arm}")
    want_env = None if not arm.startswith("candidate") else str(config["candidate_tile"])
    require(row.get("tile_env") == want_env, f"Wrong tile environment: {arm}")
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
    validate_parity(row, arm, config)
    validate_timing(row, arm, config)
    validate_dispatch_summary(row, arm, config)
    return config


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
    configs = [validate_arm(by_arm[arm], arm) for arm in ARMS]
    require(all(config == configs[0] for config in configs), "Mismatched comparison config")
    config = configs[0]
    summary_path = outdir / "summary.json"
    if summary_path.is_file():
        summary = read(summary_path)
        require(isinstance(summary, dict) and summary.get("config") == config, "Summary config mismatch")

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
    route_ref = rows[0]["parity"]["route"]["signature"]
    for row in rows:
        require(row["parity"]["route"]["signature"] == route_ref, "Mismatched route signature")
        for name in SEALED:
            require(
                row["parity"]["route"]["cases"][name]["route_digest"]
                == rows[0]["parity"]["route"]["cases"][name]["route_digest"],
                f"Mismatched route hash: {name}",
            )
    for case in BOUNDARY:
        refs = [row["parity"]["boundary"][case] for row in rows]
        require(len({record["prompt_digest"] for record in refs}) == 1, f"Mismatched prompt digest: {case}")
        require(
            len({(record["digest"], record["finish"], record["length"]) for record in refs}) == 1,
            f"Mismatched boundary output: {case}",
        )
        reference_scores = refs[0]["scores"]
        for record in refs:
            require(
                max(abs(a - b) for a, b in zip(record["scores"], reference_scores, strict=True)) <= ATOL,
                f"Boundary score drift: {case}",
            )
        checks = {record["first_decode"] for record in refs}
        require(len(checks) == 1, f"Mismatched first decode state: {case}")
        for row in rows:
            boundary = row["parity"]["boundary"][case]
            for block, records in (
                ("first", [row["timing"][case]["first"]]),
                ("warm", row["timing"][case]["warm"]),
            ):
                for trial in records:
                    require(
                        (trial["digest"], trial["finish"], trial["length"])
                        == (boundary["digest"], boundary["finish"], boundary["length"]),
                        f"Timed output drift: {row['arm']}/{case}/{block}",
                    )
        timed_signatures = {
            (trial["digest"], trial["finish"], trial["length"])
            for row in rows
            for trial in [row["timing"][case]["first"], *row["timing"][case]["warm"]]
        }
        require(len(timed_signatures) == 1, f"Cross-arm timed drift: {case}")

    arm_peak = {arm: by_arm[arm]["peak_bytes"] for arm in ARMS}
    orders = []
    warnings = []
    metrics = ("ttft", "prompt_tps", "device_prefill", "decode_tps", "output_tps", "elapsed")
    for label, pair in zip(("control-first", "candidate-first"), ORDERS, strict=True):
        control_arm = next(arm for arm in pair if arm.startswith("control"))
        candidate_arm = next(arm for arm in pair if arm.startswith("candidate"))
        prompts = {}
        for name in BOUNDARY:
            prompt_stats = {"control": {}, "candidate": {}}
            cold = {"control": {}, "candidate": {}}
            for side, arm in (("control", control_arm), ("candidate", candidate_arm)):
                trials = by_arm[arm]["timing"][name]["warm"]
                first = by_arm[arm]["timing"][name]["first"]
                cold[side] = {
                    "ttft": first["ttft"],
                    "prompt_tps": first["prompt_tps"],
                    "device_prefill": first["device_prefill"],
                    "decode_tps": first["decode_tps"],
                    "output_tps": first["output_tps"],
                    "elapsed": first["elapsed"],
                    "capture_seconds": sum(first["captures"]),
                }
                for metric in metrics:
                    prompt_stats[side][metric] = stats([trial[metric] for trial in trials])
            delta = {}
            ratio = {}
            speedup = {}
            for metric in metrics:
                control_median = prompt_stats["control"][metric]["median"]
                candidate_median = prompt_stats["candidate"][metric]["median"]
                delta[metric] = candidate_median - control_median
                ratio[metric] = candidate_median / control_median
                speedup[metric] = (
                    candidate_median / control_median
                    if metric in ("prompt_tps", "decode_tps", "output_tps")
                    else control_median / candidate_median
                )
            prompts[name] = {
                "control": prompt_stats["control"],
                "candidate": prompt_stats["candidate"],
                "first": cold,
                "delta": delta,
                "ratio": ratio,
                "speedup": speedup,
            }
            if delta["ttft"] > 0:
                warnings.append(
                    {"order": label, "workload": name, "metric": "ttft", "message": "TTFT regressed"}
                )
            if delta["prompt_tps"] < 0:
                warnings.append(
                    {
                        "order": label,
                        "workload": name,
                        "metric": "prompt_tps",
                        "message": "Prompt rate regressed",
                    }
                )
            if delta["elapsed"] > 0:
                warnings.append(
                    {
                        "order": label,
                        "workload": name,
                        "metric": "elapsed",
                        "message": "Elapsed time regressed",
                    }
                )
            if delta["decode_tps"] < 0:
                warnings.append(
                    {
                        "order": label,
                        "workload": name,
                        "metric": "decode_tps",
                        "message": "Decode rate regressed",
                    }
                )
        peak = {
            "control": arm_peak[control_arm],
            "candidate": arm_peak[candidate_arm],
            "delta": arm_peak[candidate_arm] - arm_peak[control_arm],
            "ratio": arm_peak[candidate_arm] / arm_peak[control_arm],
        }
        if peak["delta"] > 0:
            warnings.append(
                {
                    "order": label,
                    "workload": None,
                    "metric": "peak_bytes",
                    "message": "Peak memory regressed",
                }
            )
        orders.append(
            {
                "label": label,
                "order": list(pair),
                "arms": {"control": control_arm, "candidate": candidate_arm},
                "workloads": prompts,
                "peak_bytes": peak,
            }
        )
    improved = all(
        order["workloads"][name]["delta"]["ttft"] < 0 for order in orders for name in DECISION_WORKLOADS
    )
    decode_regressed = any(
        order["workloads"][name]["delta"]["decode_tps"] < 0 for order in orders for name in BOUNDARY
    )
    memory_regressed = any(order["peak_bytes"]["delta"] > 0 for order in orders)
    action = "accept" if improved and not decode_regressed and not memory_regressed else "retain-default"
    boundary_error = 0.0
    for case in BOUNDARY:
        refs = [by_arm[arm]["parity"]["boundary"][case]["scores"] for arm in ARMS]
        for scores in refs[1:]:
            boundary_error = max(
                boundary_error,
                max(abs(a - b) for a, b in zip(scores, refs[0], strict=True)),
            )
    max_error = max(max(by_arm[arm]["parity"]["max_error"] for arm in ARMS), boundary_error)
    summary = {
        "arms": list(ARMS),
        "config": config,
        "manifest": rows[0]["manifest"],
        "identity": rows[0]["identity"],
        "wheel": rows[0]["wheel"],
        "checkpoint": rows[0]["checkpoint"],
        "hardware": hardware,
        "compiler": compiler,
        "arm_peak_bytes": arm_peak,
        "arm_capture_seconds": {arm: by_arm[arm]["capture_seconds"] for arm in ARMS},
        "parity_max_error": max_error,
        "parity_signature": {arm: by_arm[arm]["parity"]["signature"] for arm in ARMS},
        "route_signature": route_ref,
        "boundary_prompt_digests": {
            case: rows[0]["parity"]["boundary"][case]["prompt_digest"] for case in BOUNDARY
        },
        "boundary_outputs": {
            case: {
                "digest": rows[0]["parity"]["boundary"][case]["digest"],
                "finish": rows[0]["parity"]["boundary"][case]["finish"],
                "length": rows[0]["parity"]["boundary"][case]["length"],
            }
            for case in BOUNDARY
        },
        "decision_workloads": list(DECISION_WORKLOADS),
        "ttft_improved_all_orders_boundary": improved,
        "decode_regressed": decode_regressed,
        "memory_regressed": memory_regressed,
        "clears_per_arm": {arm: by_arm[arm]["clear_count"] for arm in ARMS},
        "trials_per_workload": TRIALS,
        "cold_trials_per_workload": COLD_TRIALS,
    }
    return {"action": action, "orders": orders, "warnings": warnings, "summary": summary}


def arm_environment(source, arm, candidate_tile=32, candidate_index="scalar", graph=1):
    from vllm_cdna2.models.mistral5_nano import run_4k

    require(arm in ARMS, f"Unknown arm: {arm}")
    flags = expected_flags(arm, candidate_tile, candidate_index, graph)
    env = {key: value for key, value in source.items() if not key.startswith("VLLM_CDNA2_")}
    env.update({key: value for key, value in run_4k.ENV.items() if key != "ROCR_VISIBLE_DEVICES"})
    env["ROCR_VISIBLE_DEVICES"] = source.get(
        "ROCR_VISIBLE_DEVICES", run_4k.ENV.get("ROCR_VISIBLE_DEVICES", "0")
    )
    env.update(flags)
    if not arm.startswith("candidate"):
        env.pop(TILE_FLAG, None)
    return env


def spawn_arm(model, kit, checksum, out, arm, identity, config, timeout):
    env = arm_environment(
        os.environ,
        arm,
        config["candidate_tile"],
        config["candidate_index"],
        config["graph"],
    )
    code = "from scripts.nano_prefill_compare import child_main; child_main()"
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
        str(config["candidate_tile"]),
        config["candidate_index"],
        str(config["graph"]),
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


def run(
    model,
    kit,
    checksum,
    outdir,
    *,
    launch=None,
    timeout=ARM_TIMEOUT,
    candidate_tile=32,
    candidate_index="scalar",
    graph=1,
):
    from vllm_cdna2.models.mistral5_nano import qualification as q
    from vllm_cdna2.models.mistral5_nano import run_4k
    from vllm_cdna2.models.mistral5_nano.nano_full import require as check

    config = validate_config(candidate_tile, candidate_index, graph)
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
        "config": config,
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
                spawn_arm(model, kit, checksum, out, arm, identity_digest, config, timeout)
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
            require_file(result.get("config") == config, f"Changed config: {arm}")
            require_file(result.get("flags") == expected_flags(arm, **config), f"Wrong flags: {arm}")
            require_file(result.get("wheel") == wheel, f"Changed wheel: {arm}")
            require_file(result.get("checkpoint") == checkpoint, f"Changed checkpoint: {arm}")
            require_file(
                isinstance(result.get("hardware"), dict) and result["hardware"], f"Missing hardware: {arm}"
            )
            require_file(
                isinstance(result.get("compiler"), dict) and result["compiler"], f"Missing compiler: {arm}"
            )
            validate_arm(result, arm)
            if summary["hardware"] is None:
                summary["hardware"] = result["hardware"]
                summary["compiler"] = result["compiler"]
            else:
                require_file(result.get("hardware") == summary["hardware"], f"Changed hardware: {arm}")
                require_file(result.get("compiler") == summary["compiler"], f"Changed compiler: {arm}")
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


@lru_cache(maxsize=1)
def nano_layer_indices():
    """Actual non-expert Nano decoder layer indices from the hybrid pattern."""
    from vllm_cdna2.models.mistral5_nano.layout import layers

    return frozenset(index for index, _, _ in layers())


@lru_cache(maxsize=1)
def routed_layer_indices():
    """Layer indices whose block routes tokens to experts."""
    from vllm_cdna2.models.mistral5_nano.layout import layers

    return frozenset(index for index, _, moe in layers() if moe)


def check_layer_inventory():
    require(len(routed_layer_indices()) == ROUTED_LAYERS, "Wrong routed layer count")
    require(routed_layer_indices() <= nano_layer_indices(), "Routed layer outside decoder inventory")


def route_observer(mask):
    from hashlib import sha256

    valid_layers = nano_layer_indices()
    check_layer_inventory()
    digest_state = sha256()
    state = {"calls": 0, "rows": 0}

    def observe(prefix, kind, streams, routes, cache, meta):
        if routes is None:
            return
        parts = prefix.split(".")
        require(
            len(parts) == 3 and parts[0] == "layers" and parts[2] == "" and parts[1].isdigit(),
            "Unexpected observer prefix",
        )
        layer = int(parts[1])
        require(layer in valid_layers, "Unexpected observer layer")
        digest_state.update(layer.to_bytes(4, "big", signed=True))
        values = routes.detach().contiguous().cpu().to(mask).numpy()
        digest_state.update(str(values.shape).encode())
        digest_state.update(values.tobytes())
        state["calls"] += 1
        state["rows"] += len(routes)

    return observe, digest_state, state


def check_target_attrs(target, arm, config):
    from vllm_cdna2.models.mistral5_nano import candidate, layout, sparse

    require(
        target.candidate
        and target.tp == 1
        and not target.draft
        and isinstance(target.model.ordered, candidate.Ordered)
        and target.model.serial_projections,
        "Missing ordered TP1 target",
    )
    require(target.model.observer is None, "Observer active")
    require(target.prefill is True and target.model.ordered.prefill is True, "Prefill disabled")
    require(candidate.prefill_enabled() is True, "Prefill flag changed")
    require(
        candidate.prefill_tile() == (config["candidate_tile"] if arm.startswith("candidate") else 64),
        "Wrong tile",
    )
    require(sparse.index_mode() == expected_index(arm, config), "Wrong index flag")
    require(layout.petit_tiles(candidate=True, draft=False) == (0, 0), "Expected default Petit layout")
    require(layout.single_widths((0, 0)) is None, "Expected default single layout")
    require(candidate.expert_options() == (16, False), "Expected default expert layout")
    require(candidate.fusion_options() == (False, False), "Fusion flags must be off")
    context = target.cache_layers
    sparse_index = next(i for i, kind, _ in layout.layers() if kind == "*")
    require(
        context[str(sparse_index)].pool().index_mode == expected_index(arm, config), "Wrong sparse index pool"
    )
    if config["graph"]:
        from vllm_cdna2.models.mistral5_nano.decode_graph import DecodeGraph

        require(isinstance(target.decode_graph, DecodeGraph), "Missing decode graph")
    else:
        require(target.decode_graph is None, "Decode graph present with graph flag off")
    draft_layers = [
        layer for layer in target.cache_layers.values() if getattr(layer, "is_draft_layer", False)
    ]
    require(not draft_layers, "Draft cache present")


def run_request(engine, prompt, request_id, params, *, scored, measure_events):
    import torch

    from vllm_cdna2.models.mistral5_nano.nano_full import require as check

    torch.cuda.synchronize()
    if measure_events:
        start_event = torch.cuda.Event(enable_timing=True)
        first_event = torch.cuda.Event(enable_timing=True)
        start_event.record()
    start = time.perf_counter()
    engine.add_request(request_id, {"prompt_token_ids": list(prompt)}, params)
    tokens, scores, times = [], [], []
    finish = None
    first_seen = False
    while engine.has_unfinished_requests():
        rows = engine.step()
        now = time.perf_counter() - start
        for row in rows:
            check(row.request_id == request_id and list(row.prompt_token_ids) == prompt, "Wrong request")
            (out,) = row.outputs
            check(list(out.token_ids[: len(tokens)]) == tokens, "Changed committed prefix")
            for index in range(len(tokens), len(out.token_ids)):
                token = int(out.token_ids[index])
                tokens.append(token)
                if scored:
                    scores.append(float(out.logprobs[index][token].logprob))
                times.append(now)
            if row.finished:
                finish = out.finish_reason
        if measure_events and not first_seen and tokens:
            first_event.record()
            first_seen = True
    if measure_events:
        torch.cuda.synchronize()
        device_prefill = start_event.elapsed_time(first_event) / 1000.0
    else:
        device_prefill = None
    elapsed = time.perf_counter() - start
    check(finish and tokens and len(tokens) <= params.max_tokens, "Incomplete request")
    if measure_events:
        check(len(times) > 1 and times[-1] > times[0], "Invalid timed request")
    return {
        "tokens": tokens,
        "scores": scores,
        "finish": finish,
        "ttft": times[0],
        "elapsed": elapsed,
        "device_prefill": device_prefill,
        "last_token_time": times[-1],
        "length": len(tokens),
    }


def run_arm(model, kit, checksum, outdir, arm, identity_digest, candidate_tile, candidate_index, graph):
    from importlib.metadata import version

    import torch
    from vllm import LLM
    from vllm.plugins import load_general_plugins

    from vllm_cdna2.models.mistral5_nano import nano_full as nf
    from vllm_cdna2.models.mistral5_nano import performance, run_4k
    from vllm_cdna2.models.mistral5_nano import qualification as q
    from vllm_cdna2.models.mistral5_nano import qualification_worker as worker
    from vllm_cdna2.models.mistral5_nano.integration import CDNA2NanoForCausalLM
    from vllm_cdna2.models.mistral5_nano.nano_full import CASES as CASES_BY_NAME
    from vllm_cdna2.models.mistral5_nano.reference_4k import prefix

    config = validate_config(candidate_tile, candidate_index, graph)
    require(arm in ARMS, f"Unknown arm: {arm}")
    flags = expected_flags(arm, **config)
    for key, value in run_4k.ENV.items():
        if key in ("ROCR_VISIBLE_DEVICES", INDEX_FLAG):
            continue
        require(os.getenv(key) == value, f"Wrong base environment: {key}")
    for key, value in flags.items():
        if key == TILE_FLAG and not arm.startswith("candidate"):
            require(os.getenv(key) is None, "Control arm has tile flag set")
        else:
            require(os.getenv(key) == value, f"Wrong arm flag: {key}")
    run_4k.verify(kit, checksum)
    manifest = read(kit / "manifest.json")
    wheel_name = manifest["wheel"]
    wheel = {"name": wheel_name, "sha256": sha(kit / wheel_name)}
    identity = read(outdir / "identity.json")
    require(digest(identity) == identity_digest, "Changed identity file")
    baseline, expected = q.worker_inputs(kit, model, identity)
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
        "config": config,
        "manifest": checksum,
        "identity": identity_digest,
        "flags": flags,
        "tile_env": os.getenv(TILE_FLAG),
        "wheel": wheel,
        "checkpoint": checkpoint,
        "hardware": hardware,
        "compiler": compiler,
        "clears": [],
        "clear_count": 0,
        "peak_bytes": None,
        "capture_seconds": [],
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
        require(
            settings.get("tensor_parallel_size") == 1
            and settings.get("max_model_len") == 4096
            and settings.get("max_num_batched_tokens") == 512
            and settings.get("enable_prefix_caching") is False
            and settings.get("enable_chunked_prefill") is True
            and "speculative_config" not in settings,
            "Wrong frozen serving settings",
        )
        llm = LLM(**settings)
        engine = llm.llm_engine
        (target,) = llm.apply_model(lambda module: module)
        require(isinstance(target, CDNA2NanoForCausalLM), "Missing Nano target")
        check_target_attrs(target, arm, config)
        reset_qualification_state(
            target,
            arm,
            config,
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
        prompts = {}
        prompt_digests = {}
        for case in BOUNDARY:
            prompts[case] = workload_prompt(case, tokenizer)
            prompt_digests[case] = digest(prompts[case])
        report["tokenizer"] = tokenizer_digest
        report["inputs"] = input_digest
        report["settings"] = settings
        report["initial"] = snapshot(target, arm, config)
        progress("ready")

        captures = report["capture_seconds"]

        def reset():
            require(not engine.has_unfinished_requests(), "Reset with active requests")
            count = nf.clear_state(engine, target, draft=None)
            require(count == 72, "Wrong cache count")
            report["clears"].append(count)
            report["clear_count"] = len(report["clears"])

        def params_for(cap, *, scored, ignore_eos):
            return worker.sampling(cap, scored=scored, ignore_eos=ignore_eos)

        def capture_request(prompt, request_id, cap, *, scored, ignore_eos, measure_events):
            start = len(captures)
            with performance.capture_times(torch, captures):
                row = run_request(
                    engine,
                    prompt,
                    request_id,
                    params_for(cap, scored=scored, ignore_eos=ignore_eos),
                    scored=scored,
                    measure_events=measure_events,
                )
            return row, captures[start:]

        def record_request(case, prompt, row, before, after, new_captures, *, observer=False):
            record = {
                "case": case,
                "prompt_length": len(prompt),
                "length": row["length"],
                "digest": digest(row["tokens"]),
                "finish": row["finish"],
                "captures": new_captures,
                "dispatch": {"before": before, "after": after},
                "observer": observer,
                "profiled": False,
            }
            check_dispatch(arm, config, record, observer=observer)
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
            before = snapshot(target, arm, config)
            row, new_captures = capture_request(
                prompt, f"{arm}-short-{name}", CAP, scored=True, ignore_eos=False, measure_events=False
            )
            after = snapshot(target, arm, config)
            record = record_request(name, prompt, row, before, after, new_captures)
            short_requests.append(record)
            short_rows[name] = row
        short_errors = nf.compare(short_rows, baseline, cap=CAP)
        short_max = max(short_errors.values())
        parity["short"] = {
            "cap": CAP,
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
        progress("parity-short")
        for rep in (1, 2):
            rows = {}
            requests = []
            for name, (_, prompt) in CASES_BY_NAME.items():
                reset()
                before = snapshot(target, arm, config)
                row, new_captures = capture_request(
                    prompt,
                    f"{arm}-long-{rep}-{name}",
                    DECISIONS,
                    scored=True,
                    ignore_eos=False,
                    measure_events=False,
                )
                after = snapshot(target, arm, config)
                record = record_request(name, prompt, row, before, after, new_captures)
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

        check_layer_inventory()
        route = {"cases": {}}
        route_digests = {}
        for name, (_, prompt) in CASES_BY_NAME.items():
            reset()
            before = snapshot(target, arm, config)
            observer, digest_state, state = route_observer(torch.int32)
            target.model.observer = observer
            try:
                row, new_captures = capture_request(
                    prompt, f"{arm}-route-{name}", CAP, scored=False, ignore_eos=False, measure_events=False
                )
            finally:
                target.model.observer = None
            after = snapshot(target, arm, config)
            record = record_request(name, prompt, row, before, after, new_captures, observer=True)
            route_digest = digest_state.hexdigest()
            route_digests[name] = route_digest
            route["cases"][name] = {
                **record,
                "route_digest": route_digest,
                "route_calls": state["calls"],
                "route_rows": state["rows"],
            }
            require(state["calls"] == ROUTED_LAYERS * row["length"], "Wrong route observer calls")
            require(
                state["rows"] == ROUTED_LAYERS * (len(prompt) + row["length"] - 1),
                "Wrong route observer rows",
            )
        route["signature"] = digest(route_digests)
        route["clear_count"] = len(CASES_BY_NAME)
        parity["route"] = route
        progress("parity-route")

        boundary = {}
        for case in BOUNDARY:
            info = WORKLOADS[case]
            prompt = prompts[case]
            reset()
            before = snapshot(target, arm, config)
            row, new_captures = capture_request(
                prompt,
                f"{arm}-boundary-{case}",
                info["cap"],
                scored=True,
                ignore_eos=info["ignore_eos"],
                measure_events=False,
            )
            after = snapshot(target, arm, config)
            require(row["finish"] == "length" and row["length"] == info["cap"], "Boundary stop drift")
            record = record_request(case, prompt, row, before, after, new_captures)
            record.update(
                {
                    "prompt_digest": prompt_digests[case],
                    "cap": info["cap"],
                    "ignore_eos": info["ignore_eos"],
                    "scores": row["scores"],
                    "first_decode": digest([row["tokens"][:2], row["scores"][:2]]),
                }
            )
            if case == "boundary-4088":
                require(
                    record["digest"] == performance.BOUNDARY_OUTPUT,
                    "4K sealed boundary output drift",
                )
            boundary[case] = record
        parity["boundary"] = boundary
        parity["boundary_clear_count"] = len(BOUNDARY)
        parity["clear_count"] = len(report["clears"])
        parity["max_error"] = max(short_max, *(record["max_error"] for record in parity["long"]))
        require(len(report["clears"]) == PARITY_CLEARS, "Wrong parity cache clear count")
        progress("parity")

        timing = {"clear_count": 0}
        report["timing"] = timing
        for case in BOUNDARY:
            info = WORKLOADS[case]
            prompt = prompts[case]
            block = {}
            timing[case] = block
            phases = [("first", 0)] + [("warm", index) for index in range(TRIALS)]
            records = {}
            for phase, index in phases:
                reset()
                if phase == "first" and config["graph"]:
                    graph_obj = target.decode_graph
                    graph_obj.invalidate()
                    require(
                        graph_obj.owner is None and graph_obj.failed is False,
                        "Decode graph did not invalidate cleanly",
                    )
                before = snapshot(target, arm, config)
                row, new_captures = capture_request(
                    prompt,
                    f"{arm}-timing-{case}-{phase}-{index}",
                    info["cap"],
                    scored=False,
                    ignore_eos=info["ignore_eos"],
                    measure_events=True,
                )
                after = snapshot(target, arm, config)
                require(row["finish"] == "length" and row["length"] == info["cap"], "Timed stop drift")
                trial = record_request(case, prompt, row, before, after, new_captures)
                trial.update(
                    {
                        "phase": phase,
                        "ttft": row["ttft"],
                        "prompt_tps": len(prompt) / row["ttft"],
                        "device_prefill": row["device_prefill"],
                        "elapsed": row["elapsed"],
                        "decode_tps": (row["length"] - 1) / (row["last_token_time"] - row["ttft"]),
                        "output_tps": row["length"] / row["elapsed"],
                    }
                )
                if phase == "first":
                    require(
                        config["graph"] is False or len(new_captures) in (1, 2), "Missing first-use capture"
                    )
                    block["first"] = trial
                else:
                    trial["trial"] = index
                    require(new_captures == [], "Capture during warm timing")
                    block.setdefault("warm", []).append(trial)
                records[phase, index] = trial
                progress(f"timing-{case}-{phase}-{index}")
        timing["clear_count"] = len(report["clears"]) - PARITY_CLEARS
        require(len(report["clears"]) == CLEARS, "Wrong total cache clear count")
        final = snapshot(target, arm, config)
        sequence = collect_requests(report)
        dispatch = {
            "prefill": True,
            "graph": bool(config["graph"]),
            "tile": expected_tile(arm, config),
            "index": expected_index(arm, config),
            "requests": len(sequence),
            "parity_requests": PARITY_CLEARS,
            "timing_requests": TIMING_CLEARS,
            "graph_replays": final["graph_replays"],
            "prefill_count": final["prefill_count"],
            "captures": len(report["capture_seconds"]),
            "expected_prefill_count": sum(
                expected_prefill_delta(record["prompt_length"])
                for record in sequence
                if not record.get("observer")
            ),
        }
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
    parser.add_argument("candidate_tile", type=int)
    parser.add_argument("candidate_index")
    parser.add_argument("graph", type=int)
    args = parser.parse_args()
    run_arm(
        args.model,
        args.kit,
        args.sha256,
        args.outdir,
        args.arm,
        args.identity,
        args.candidate_tile,
        args.candidate_index,
        args.graph,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("model", type=Path)
    run_parser.add_argument("kit", type=Path)
    run_parser.add_argument("manifest_sha256")
    run_parser.add_argument("outdir", type=Path)
    run_parser.add_argument("--candidate-tile", type=int, default=32)
    run_parser.add_argument("--candidate-index", choices=INDEX_MODES, default="scalar")
    run_parser.add_argument("--graph", type=int, choices=(0, 1), default=1)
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
            candidate_tile=args.candidate_tile,
            candidate_index=args.candidate_index,
            graph=args.graph,
        )
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    else:
        report = review(args.outdir)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
