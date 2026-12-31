"""Bounded MI210 Nano profiling comparison, phase breakdown and offline review.

Control arms run the ordered graph with convolution/SiLU, gated RMS and router
off. Candidate arms enable the qualified convolution/SiLU and gated RMS pair.
Profiling is diagnostic only and separate from uninstrumented timing. Serving
defaults are not changed by this runner.
"""

import argparse
import copy
import hashlib
import json
import math
import os
import re
import signal
import statistics
import subprocess
import sys
import time
from pathlib import Path

from vllm_cdna2.io import digest, read, save, sha
from vllm_cdna2.models.mistral5_nano import performance, prefill_profile, timeline_profile
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano.nano_full import CASES as SEALED_CASES

ARMS = ("control-1", "candidate-1", "candidate-2", "control-2")
ORDERS = (("control-1", "candidate-1"), ("candidate-2", "control-2"))
WORKLOADS = ("short-english", "short-code", "boundary-4088", "natural-3968")
SHORT_CASES = {"short-english": "english", "short-code": "code"}
FIXTURE_INFO = {
    "short-english": {"cap": 64, "ignore_eos": False},
    "short-code": {"cap": 64, "ignore_eos": False},
    "boundary-4088": {"length": 4088, "cap": 8, "ignore_eos": True},
    "natural-3968": {"length": 3968, "cap": 128, "ignore_eos": True},
}
FUSION_FLAGS = ("VLLM_CDNA2_NANO_CONV_SILU", "VLLM_CDNA2_NANO_GATED_RMS")
PREFILL_KERNEL = "VLLM_CDNA2_NANO_PREFILL_KERNEL"
# Canonical digest of the four original arm receipts in ARMS order, before #125.
ARMS_12505 = "067fc62f4d5ae584c9979d90c1e2eefa1bf927be3b9872d33eb70831c87de487"
BASE_FLAGS = {
    PREFILL_KERNEL: "off",
    "VLLM_CDNA2_NANO_4K": "1",
    "VLLM_CDNA2_NANO_GRAPH_4K": "1",
    "VLLM_CDNA2_NANO_PREFILL_4K": "1",
    "VLLM_CDNA2_NANO_INDEX": "scalar",
    "VLLM_CDNA2_NANO_FUSED_ROUTER": "0",
    "VLLM_CDNA2_NANO_MXFP4_STREAM": "0",
    "VLLM_CDNA2_NANO_VOCAB_HEAD": "off",
    "VLLM_CDNA2_NANO_FINALIST": "off",
}
REMOVED_FLAGS = ("VLLM_CDNA2_NANO_PREFILL_TILE",)
ATOL = 0.10
TRIALS = 3
DECISIONS = 64
PARITY_CLEARS = 3 * len(SEALED_CASES) + len(WORKLOADS)
TIMING_CLEARS = (TRIALS + 1) * len(WORKLOADS)
CLEARS = PARITY_CLEARS + TIMING_CLEARS
ARM_TIMEOUT = 3600
HEX = re.compile(r"[0-9a-f]{64}")
NATURAL_TEXT_SHA256 = hashlib.sha256(
    (
        "The river runs past the old stone bridge before turning through the valley. "
        "Farmers watch the weather in the morning and bring the carts home at dusk. "
        "This fixed passage is repeated for a deterministic long-text token fixture."
    ).encode()
).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def expected_flags(arm):
    require(arm in ARMS, f"Unknown arm: {arm}")
    candidate = arm.startswith("candidate")
    flags = dict(BASE_FLAGS)
    flags[FUSION_FLAGS[0]] = "1" if candidate else "0"
    flags[FUSION_FLAGS[1]] = "1" if candidate else "0"
    return flags


def arm_config(arm):
    require(arm in ARMS, f"Unknown arm: {arm}")
    candidate = arm.startswith("candidate")
    return {"conv": candidate, "rms": candidate, "router": False}


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def hex_digest(value):
    return isinstance(value, str) and HEX.fullmatch(value) is not None


def positive_int(value):
    return type(value) is int and value > 0


def stats(values):
    require(len(values) == TRIALS and all(number(v) and v > 0 for v in values), "Invalid trial values")
    return {"median": statistics.median(values), "minimum": min(values), "maximum": max(values)}


def repeated_prompt(length):
    body = []
    for name in ("english", "code", "french"):
        body.extend(SEALED_CASES[name][1][1:])
    repeated = (body * ((length - 1 + len(body) - 1) // len(body)))[: length - 1]
    return [1, *repeated]


def natural_prompt(tokenizer, length=3968):
    from scripts.nano_prefill_compare import NATURAL_TEXT

    ids = tokenizer.encode(NATURAL_TEXT)
    require(
        isinstance(ids, list) and len(ids) > 1 and ids[0] == 1 and all(type(i) is int for i in ids),
        "Unexpected natural-text tokenization",
    )
    body = ids[1:]
    repeated = (body * ((length - 1 + len(body) - 1) // len(body)))[: length - 1]
    prompt = [ids[0], *repeated]
    require(len(prompt) == length, "Wrong natural prompt length")
    return prompt, NATURAL_TEXT


def workload_prompt(case, tokenizer=None):
    require(case in WORKLOADS, f"Unknown workload: {case}")
    info = FIXTURE_INFO[case]
    if case in SHORT_CASES:
        prompt = list(SEALED_CASES[SHORT_CASES[case]][1])
        extra = {}
    elif case == "boundary-4088":
        prompt = q.boundaries()
        require(
            len(prompt) == 4088 and digest(prompt) == performance.BOUNDARY_INPUT,
            "Changed sealed 4088 fixture",
        )
        extra = {}
    else:
        require(tokenizer is not None, "Natural prompt requires the locked tokenizer")
        prompt, text = natural_prompt(tokenizer, 3968)
        extra = {"text_sha256": hashlib.sha256(text.encode()).hexdigest()}
    require(len(prompt) == info.get("length", len(prompt)), f"Wrong prompt length: {case}")
    return prompt, {"prompt_length": len(prompt), "prompt_digest": digest(prompt), **info, **extra}


def expected_prefill_delta(prompt_length):
    return prefill_profile.expected(prompt_length)["prefill_dispatches"]


def single_row_prefill_chunks(prompt_length):
    return sum(size == 1 for size in prefill_profile.chunks(prompt_length))


def expected_graph_replay_delta(prompt_length, length, captures):
    total = (length - 1) + single_row_prefill_chunks(prompt_length)
    return total - 1 if captures else total


FUSION_RECEIPT_KEYS = {
    "conv",
    "rms",
    "expected",
    "warmups",
    "captures",
    "replays",
    "calls",
    "active",
    "failed",
}


def _validate_fusion_startup_receipt(receipt, *, conv=None, rms=None):
    """Accept a fresh or coherently engine-warmed idle FusionDispatch receipt."""
    require(isinstance(receipt, dict) and set(receipt) == FUSION_RECEIPT_KEYS, "Invalid fusion receipt")
    require(
        type(receipt["conv"]) is bool
        and type(receipt["rms"]) is bool
        and (receipt["conv"] or receipt["rms"]),
        "Invalid fusion flags",
    )
    if conv is not None:
        require(receipt["conv"] is conv, "Wrong fusion flags")
    if rms is not None:
        require(receipt["rms"] is rms, "Wrong fusion flags")
    expected = {
        "conv": 32 if receipt["conv"] else 0,
        "rms": 32 if receipt["rms"] else 0,
    }
    require(receipt["expected"] == expected, "Wrong fusion expected counts")
    require(receipt["active"] is False, "Fusion dispatch not idle")
    require(receipt["failed"] is False, "Fusion dispatch failed")
    for key in ("warmups", "captures", "replays"):
        require(type(receipt[key]) is int and receipt[key] >= 0, f"Invalid fusion {key}")
    calls = receipt["calls"]
    require(
        isinstance(calls, dict)
        and set(calls) == {"conv", "rms"}
        and all(type(value) is int and 0 <= value <= 32 for value in calls.values()),
        "Invalid fusion calls",
    )
    require(receipt["captures"] <= receipt["warmups"], "Inconsistent fusion warmup/capture counts")
    if receipt["warmups"] == 0:
        require(receipt["replays"] == 0, "Inconsistent fusion receipt counters: replays")
        require(calls == {"conv": 0, "rms": 0}, "Inconsistent fusion receipt counters: calls")
    else:
        require(calls == expected, "Incomplete fusion call counts")
        if receipt["captures"] == 0:
            require(receipt["replays"] == 0, "Inconsistent fusion receipt counters: replays")
    return receipt


def reset_dispatch_state(target):
    """Invalidate decode state and normalize start-of-arm graph, prefill and fusion baselines."""
    graph = target.decode_graph
    require(graph is not None and not graph.failed, "Missing or failed decode graph")
    replays = getattr(graph, "replay_count", None)
    require(type(replays) is int and replays >= 0, "Invalid graph replay counter")
    ordered = target.model.ordered
    require(getattr(ordered, "experiments", None) is None, "Experiment dispatch present")
    fusion = getattr(ordered, "fusion", None)
    receipt_before = None
    if fusion is None:
        require(
            not hasattr(ordered, "conv_count") and not hasattr(ordered, "rms_count"),
            "Control arm has fusion counters",
        )
    else:
        require(callable(getattr(fusion, "receipt", None)), "Invalid fusion dispatch")
        receipt_before = fusion.receipt()
        _validate_fusion_startup_receipt(receipt_before)
    graph.invalidate()
    graph.replay_count = 0
    require(
        graph.failed is False and graph.owner is None and graph.replay_count == 0,
        "Decode graph did not reset cleanly",
    )
    prefill_count = getattr(ordered, "prefill_count", None)
    require(type(prefill_count) is int and prefill_count >= 0, "Invalid prefill counter")
    ordered.prefill_count = 0
    require(ordered.prefill_count == 0, "Prefill counter did not reset cleanly")
    if fusion is not None:
        require(fusion.receipt() == receipt_before, "Fusion dispatch changed during reset")
        resetter = getattr(fusion, "reset", None)
        if callable(resetter):
            resetter()
            fresh = fusion.receipt()
        else:
            dispatch_type = type(fusion)
            try:
                fresh_dispatch = dispatch_type(conv=receipt_before["conv"], rms=receipt_before["rms"])
            except Exception:
                from vllm_cdna2.models.mistral5_nano import candidate

                fresh_dispatch = candidate.FusionDispatch(
                    conv=receipt_before["conv"], rms=receipt_before["rms"]
                )
            ordered.fusion = fresh_dispatch
            fusion = fresh_dispatch
            fresh = fusion.receipt()
        _validate_fusion_startup_receipt(fresh)
        require(
            fresh["conv"] is receipt_before["conv"]
            and fresh["rms"] is receipt_before["rms"]
            and fresh["expected"] == receipt_before["expected"],
            "Fusion flags changed during reset",
        )
        require(
            fresh["warmups"] == 0
            and fresh["captures"] == 0
            and fresh["replays"] == 0
            and fresh["calls"] == {"conv": 0, "rms": 0}
            and fresh["active"] is False
            and fresh["failed"] is False,
            "Fusion dispatch not fresh",
        )
    return graph


def invalidate_decode_graph(target):
    """Invalidate the decode graph for a first-use capture without resetting counters."""
    graph = target.decode_graph
    require(graph is not None and not graph.failed, "Missing or failed decode graph")
    ordered = target.model.ordered
    require(getattr(ordered, "experiments", None) is None, "Experiment dispatch present")
    fusion = getattr(ordered, "fusion", None)
    receipt = getattr(fusion, "receipt", None) if fusion is not None else None
    receipt_before = copy.deepcopy(receipt()) if callable(receipt) else None
    replays = getattr(graph, "replay_count", None)
    require(type(replays) is int and replays >= 0, "Invalid graph replay counter")
    graph.invalidate()
    require(
        graph.failed is False and graph.owner is None and graph.replay_count == replays,
        "Decode graph did not invalidate cleanly",
    )
    if callable(receipt):
        require(receipt() == receipt_before, "Fusion dispatch changed during graph invalidation")
    return graph


def snapshot(target):
    graph = target.decode_graph
    require(graph is not None and not graph.failed, "Missing or failed decode graph")
    replays = graph.replay_count
    require(type(replays) is int and replays >= 0, "Invalid graph replay counter")
    ordered = target.model.ordered
    fusion = getattr(ordered, "fusion", None)
    prefill_count = getattr(ordered, "prefill_count", None)
    require(type(prefill_count) is int and prefill_count >= 0, "Invalid prefill counter")
    require(getattr(ordered, "experiments", None) is None, "Experiment dispatch present")
    index = os.environ.get("VLLM_CDNA2_NANO_INDEX", "scalar")
    require(index == "scalar", "Wrong index mode")
    return {
        "graph_replays": replays,
        "graph_failed": False,
        "prefill_count": prefill_count,
        "fusion": None if fusion is None else fusion.receipt(),
        "index": index,
        "experiments": None,
    }


def _validate_fusion_receipt(receipt, graph_replays, *, candidate, label):
    require(isinstance(receipt, dict), f"Missing fusion receipt: {label}")
    keys = {"conv", "rms", "expected", "warmups", "captures", "replays", "calls", "active", "failed"}
    require(set(receipt) == keys, f"Unexpected fusion receipt fields: {label}")
    require(receipt["conv"] is candidate and receipt["rms"] is candidate, f"Wrong fusion flags: {label}")
    expected = {"conv": 32 if candidate else 0, "rms": 32 if candidate else 0}
    require(receipt["expected"] == expected, f"Wrong expected fusion calls: {label}")
    require(receipt["active"] is False and receipt["failed"] is False, f"Fusion dispatch not idle: {label}")
    for key in ("warmups", "captures", "replays"):
        require(type(receipt[key]) is int and receipt[key] >= 0, f"Invalid fusion {key}: {label}")
    calls = receipt["calls"]
    require(isinstance(calls, dict) and set(calls) == {"conv", "rms"}, f"Invalid fusion calls: {label}")
    require(
        all(type(calls[k]) is int and 0 <= calls[k] <= 32 for k in calls),
        f"Invalid fusion call count: {label}",
    )
    require(receipt["replays"] == graph_replays, f"Fusion replays mismatch: {label}")
    require(receipt["warmups"] == receipt["captures"], f"Fusion warmup/capture mismatch: {label}")
    if receipt["warmups"] == 0:
        require(
            calls == {"conv": 0, "rms": 0} and receipt["replays"] == 0, f"Fusion ran before warmup: {label}"
        )
        require(graph_replays == 0, f"Graph replay without fusion warmup: {label}")
    else:
        require(calls == expected, f"Wrong fusion call counts: {label}")
        require(receipt["captures"] > 0, f"Missing fusion capture: {label}")
    if not candidate:
        require(receipt["warmups"] == 0 and receipt["captures"] == 0, f"Disabled fusion ran: {label}")


def validate_snapshot(state, arm, label):
    require(isinstance(state, dict), f"Missing dispatch snapshot: {label}")
    require(
        set(state) == {"graph_replays", "graph_failed", "prefill_count", "fusion", "index", "experiments"},
        f"Invalid dispatch snapshot fields: {label}",
    )
    require(
        type(state["graph_replays"]) is int
        and state["graph_replays"] >= 0
        and state["graph_failed"] is False
        and type(state["prefill_count"]) is int
        and state["prefill_count"] >= 0
        and state["index"] == "scalar"
        and state["experiments"] is None,
        f"Invalid dispatch snapshot: {label}",
    )
    candidate = arm.startswith("candidate")
    if candidate:
        _validate_fusion_receipt(state["fusion"], state["graph_replays"], candidate=True, label=label)
    else:
        require(state["fusion"] is None, f"Control arm has fusion dispatch: {label}")


def check_dispatch_record(arm, record, label):
    require(isinstance(record, dict), f"Invalid request record: {label}")
    prompt_length = record.get("prompt_length")
    length = record.get("length")
    require(type(prompt_length) is int and prompt_length > 0, f"Invalid prompt length: {label}")
    require(type(length) is int and length > 0, f"Invalid generated length: {label}")
    captures = record.get("captures")
    require(isinstance(captures, list), f"Missing captures: {label}")
    require(all(number(value) and value > 0 for value in captures), f"Invalid capture time: {label}")
    dispatch = record.get("dispatch")
    require(isinstance(dispatch, dict) and set(dispatch) == {"before", "after"}, f"Missing dispatch: {label}")
    before, after = dispatch["before"], dispatch["after"]
    validate_snapshot(before, arm, label + "/before")
    validate_snapshot(after, arm, label + "/after")
    require(after["prefill_count"] >= before["prefill_count"], f"Prefill counter regressed: {label}")
    require(after["graph_replays"] >= before["graph_replays"], f"Graph replay counter regressed: {label}")
    prefill_delta = after["prefill_count"] - before["prefill_count"]
    want_prefill = expected_prefill_delta(prompt_length)
    require(prefill_delta == want_prefill, f"Wrong prefill delta {prefill_delta} != {want_prefill}: {label}")
    graph_delta = after["graph_replays"] - before["graph_replays"]
    want_graph = expected_graph_replay_delta(prompt_length, length, captures)
    require(graph_delta == want_graph, f"Wrong graph replay delta {graph_delta} != {want_graph}: {label}")


def request_record(case, prompt, prompt_digest, row, before, after, captures, *, phase, **extra):
    record = {
        "case": case,
        "phase": phase,
        "prompt_length": len(prompt),
        "prompt_digest": prompt_digest,
        "length": len(row["tokens"]),
        "finish": row["finish"],
        "digest": digest(row["tokens"]),
        "captures": list(captures),
        "dispatch": {"before": before, "after": after},
        "profiled": False,
    }
    record.update(extra)
    return record


def validate_errors(errors, label):
    require(isinstance(errors, dict) and set(errors) == set(SEALED_CASES), f"Missing parity cases: {label}")
    for name, value in errors.items():
        require(number(value) and 0 <= value <= ATOL, f"Parity error outside bound: {label}/{name}")
    return max(errors.values())


def validate_sealed_outputs(record, cap, label):
    require(isinstance(record, dict), f"Missing output record: {label}")
    for key in ("digests", "finishes", "lengths"):
        require(
            isinstance(record.get(key), dict) and set(record[key]) == set(SEALED_CASES),
            f"Missing case outputs: {label}",
        )
    for name in SEALED_CASES:
        require(hex_digest(record["digests"][name]), f"Invalid token digest: {label}/{name}")
        require(record["finishes"][name] in ("length", "stop"), f"Invalid finish: {label}/{name}")
        require(
            type(record["lengths"][name]) is int and 0 < record["lengths"][name] <= cap,
            f"Invalid length: {label}/{name}",
        )


def validate_requests(requests, output, label):
    require(isinstance(requests, list) and len(requests) == len(SEALED_CASES), f"Missing requests: {label}")
    cases = set()
    for record in requests:
        require(isinstance(record, dict), f"Invalid request record: {label}")
        case = record.get("case")
        require(case in SEALED_CASES and case not in cases, f"Duplicate or unknown request case: {label}")
        cases.add(case)
        require(record.get("length") == output["lengths"][case], f"Request length mismatch: {label}/{case}")
        require(record.get("digest") == output["digests"][case], f"Request digest mismatch: {label}/{case}")
        require(record.get("finish") == output["finishes"][case], f"Request finish mismatch: {label}/{case}")
        require(
            record.get("prompt_length") == len(SEALED_CASES[case][1]),
            f"Wrong prompt length: {label}/{case}",
        )
    require(cases == set(SEALED_CASES), f"Incomplete request cases: {label}")


def validate_fixture_record(case, record, fixture, label):
    require(isinstance(record, dict), f"Invalid fixture record: {label}")
    info = FIXTURE_INFO[case]
    require(record.get("case") == case, f"Wrong fixture case: {label}")
    require(record.get("prompt_length") == fixture["prompt_length"], f"Wrong fixture prompt length: {label}")
    require(record.get("prompt_digest") == fixture["prompt_digest"], f"Wrong fixture prompt digest: {label}")
    require(record.get("cap") == info["cap"], f"Wrong fixture cap: {label}")
    require(record.get("ignore_eos") is info["ignore_eos"], f"Wrong fixture stop mode: {label}")
    length = record.get("length")
    require(type(length) is int and 0 < length <= info["cap"], f"Invalid fixture length: {label}")
    require(record.get("finish") in ("length", "stop"), f"Invalid fixture finish: {label}")
    digest_value = record.get("digest")
    require(hex_digest(digest_value), f"Invalid fixture digest: {label}")
    scores = record.get("scores")
    require(
        isinstance(scores, list) and len(scores) == length and all(number(value) for value in scores),
        f"Invalid fixture scores: {label}",
    )
    prefix = record.get("prefix_tokens")
    require(isinstance(prefix, list) and len(prefix) == min(2, length), f"Missing fixture prefix: {label}")
    require(
        all(type(token) is int and 0 <= token < 262144 for token in prefix),
        f"Invalid fixture prefix ids: {label}",
    )
    require(
        record.get("first_decode") == digest([prefix, scores[:2]]),
        f"Wrong fixture first-decode digest: {label}",
    )
    require(record.get("profiled") is False, f"Profiled fixture request: {label}")
    check_dispatch_record(arm_from_label(label), record, label)
    if case == "boundary-4088":
        require(len(record.get("prefix_tokens", [])) == 2, f"Missing boundary prefix: {label}")
        require(digest_value == performance.BOUNDARY_OUTPUT, f"4K sealed boundary output drift: {label}")
        require(length == 8 and record["finish"] == "length", f"Wrong sealed boundary stop: {label}")
    elif case == "natural-3968":
        require(length == 128 and record["finish"] == "length", f"Unexpected natural output length: {label}")


def arm_from_label(label):
    for arm in ARMS:
        if label.startswith(arm + "/") or label == arm:
            return arm
    # Labels in validate_fixture_record are prefixed with "arm/".
    first = label.split("/", 1)[0]
    if first in ARMS:
        return first
    raise ValueError(f"Missing arm in label: {label}")


def validate_parity(row, arm, fixtures):
    parity = row.get("parity")
    require(isinstance(parity, dict), f"Missing parity: {arm}")
    for key in ("tokenizer", "inputs", "reference"):
        require(isinstance(parity.get(key), str) and parity[key], f"Missing parity identity: {arm}/{key}")
    require(
        hex_digest(parity["tokenizer"]) and hex_digest(parity["inputs"]) and hex_digest(parity["reference"]),
        f"Invalid parity identity: {arm}",
    )
    require(
        parity["inputs"] == digest({name: ids for name, (_, ids) in SEALED_CASES.items()}),
        f"Changed Nano prompt digest: {arm}",
    )
    short = parity.get("short")
    require(isinstance(short, dict) and short.get("cap") == 8, f"Missing short parity: {arm}")
    short_max = validate_errors(short.get("errors"), f"{arm}/short")
    require(short.get("max_error") == short_max, f"Wrong short max error: {arm}")
    require(hex_digest(short.get("signature")), f"Missing short signature: {arm}")
    validate_sealed_outputs(short, 8, f"{arm}/short")
    validate_requests(short.get("requests"), short, f"{arm}/short")
    for record in short["requests"]:
        validate_fixture_like_sealed(record, arm, "short")
        check_dispatch_record(arm, record, f"{arm}/short/{record['case']}")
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
        validate_sealed_outputs(record, DECISIONS, label)
        validate_requests(record.get("requests"), record, label)
        for request in record["requests"]:
            validate_fixture_like_sealed(request, arm, "long")
            check_dispatch_record(arm, request, f"{label}/{request['case']}")
    require(passes[0]["signature"] == passes[1]["signature"], f"Non-repeatable passes: {arm}")
    require(
        parity.get("repeatable") is True and parity.get("signature") == passes[0]["signature"],
        f"Bad passes: {arm}",
    )
    for key in ("digests", "finishes", "lengths"):
        require(passes[0][key] == passes[1][key], f"Non-repeatable {key}: {arm}")
    require(parity.get("clear_count") == PARITY_CLEARS, f"Wrong parity clear count: {arm}")
    overall = max(short_max, *(record["max_error"] for record in passes))
    require(parity.get("max_error") == overall and overall <= ATOL, f"Wrong parity max error: {arm}")

    fixture_records = parity.get("fixtures")
    require(
        isinstance(fixture_records, dict) and set(fixture_records) == set(WORKLOADS),
        f"Missing fixture parity: {arm}",
    )
    for case in WORKLOADS:
        validate_fixture_record(case, fixture_records[case], fixtures[case], f"{arm}/{case}")
    for case, sealed_case in SHORT_CASES.items():
        record = fixture_records[case]
        reference = passes[0]
        require(
            (record["digest"], record["finish"], record["length"])
            == (
                reference["digests"][sealed_case],
                reference["finishes"][sealed_case],
                reference["lengths"][sealed_case],
            )
            and record["length"] == DECISIONS,
            f"Fixture parity drift: {arm}/{case}",
        )
    return short_max, max(record["max_error"] for record in passes)


def validate_fixture_like_sealed(record, arm, kind):
    require(isinstance(record, dict) and record.get("profiled") is False, f"Profiled parity request: {arm}")
    require(
        record.get("phase") in ("parity-short", "parity-long") if kind in ("short", "long") else True,
        f"Wrong parity phase: {arm}",
    )
    require(hex_digest(record.get("prompt_digest")), f"Missing parity prompt digest: {arm}/{kind}")


def validate_timing_warmup(row, arm, fixtures, case, record):
    label = f"{arm}/{case}/timing-warmup"
    require(isinstance(record, dict), f"Missing timing warmup: {label}")
    require(record.get("case") == case, f"Wrong timing warmup case: {label}")
    require(record.get("phase") == "timing-warmup", f"Wrong timing warmup phase: {label}")
    require(record.get("profiled") is False, f"Profiled timing warmup: {label}")
    require(
        record.get("prompt_length") == fixtures[case]["prompt_length"],
        f"Wrong timing warmup prompt length: {label}",
    )
    require(
        record.get("prompt_digest") == fixtures[case]["prompt_digest"],
        f"Wrong timing warmup prompt digest: {label}",
    )
    info = FIXTURE_INFO[case]
    require(record.get("cap") == info["cap"], f"Wrong timing warmup cap: {label}")
    require(record.get("ignore_eos") is info["ignore_eos"], f"Wrong timing warmup stop mode: {label}")
    require(
        record.get("length") == info["cap"] and record.get("finish") == "length",
        f"Wrong timing warmup stop: {label}",
    )
    reference = row["parity"]["fixtures"][case]
    require(hex_digest(record.get("digest")), f"Missing timing warmup digest: {label}")
    require(record.get("digest") == reference["digest"], f"Timing warmup output drift: {label}")
    require(
        record.get("finish") == reference["finish"] and record.get("length") == reference["length"],
        f"Timing warmup stop drift: {label}",
    )
    captures = record.get("captures")
    require(
        isinstance(captures, list)
        and 1 <= len(captures) <= 2
        and all(number(value) and value > 0 for value in captures),
        f"Invalid timing warmup captures: {label}",
    )
    scores = record.get("scores")
    require(
        isinstance(scores, list)
        and len(scores) == record["length"]
        and all(number(value) for value in scores),
        f"Invalid timing warmup scores: {label}",
    )
    prefix = record.get("prefix_tokens")
    require(
        isinstance(prefix, list)
        and len(prefix) == min(2, record["length"])
        and all(type(token) is int and 0 <= token < 262144 for token in prefix),
        f"Invalid timing warmup prefix: {label}",
    )
    require(
        record.get("first_decode") == digest([prefix, scores[:2]]),
        f"Wrong timing warmup first-decode digest: {label}",
    )
    check_dispatch_record(arm, record, label)


def validate_timing(row, arm, fixtures):
    timing = row.get("timing")
    require(isinstance(timing, dict), f"Missing timing: {arm}")
    require(timing.get("clear_count") == TIMING_CLEARS, f"Wrong timing clears: {arm}")
    require(set(timing) == {"clear_count", "warmups", "cases"}, f"Unexpected timing fields: {arm}")
    warmups = timing.get("warmups")
    require(
        isinstance(warmups, dict) and set(warmups) == set(WORKLOADS),
        f"Missing timing warmups: {arm}",
    )
    cases = timing["cases"]
    require(isinstance(cases, dict) and set(cases) == set(WORKLOADS), f"Missing timing cases: {arm}")
    for case in WORKLOADS:
        validate_timing_warmup(row, arm, fixtures, case, warmups[case])
        trials = cases[case]
        require(isinstance(trials, list) and len(trials) == TRIALS, f"Missing timed trials: {arm}/{case}")
        info = FIXTURE_INFO[case]
        for index, trial in enumerate(trials):
            label = f"{arm}/{case}/{index}"
            require(isinstance(trial, dict) and trial.get("trial") == index, f"Invalid timed trial: {label}")
            require(
                trial.get("phase") == "timing" and trial.get("profiled") is False,
                f"Invalid timing phase: {label}",
            )
            require(
                trial.get("prompt_length") == fixtures[case]["prompt_length"], f"Wrong timing prompt: {label}"
            )
            require(
                trial.get("length") == info["cap"] and trial.get("finish") == "length",
                f"Wrong timing stop: {label}",
            )
            require(hex_digest(trial.get("digest")), f"Missing timing digest: {label}")
            for metric in ("ttft", "prompt_tps", "decode_tps", "elapsed", "output_tps", "last_token_time"):
                require(number(trial.get(metric)) and trial[metric] > 0, f"Invalid timing: {label}/{metric}")
            require(trial["elapsed"] > trial["ttft"], f"Invalid elapsed time: {label}")
            require(trial["last_token_time"] >= trial["ttft"], f"Invalid last token time: {label}")
            require(
                math.isclose(
                    trial["prompt_tps"] * trial["ttft"], fixtures[case]["prompt_length"], rel_tol=1e-6
                ),
                f"Prompt rate drift: {label}",
            )
            require(
                math.isclose(
                    trial["decode_tps"] * (trial["last_token_time"] - trial["ttft"]),
                    info["cap"] - 1,
                    rel_tol=1e-6,
                ),
                f"Decode rate drift: {label}",
            )
            require(
                math.isclose(trial["output_tps"] * trial["elapsed"], info["cap"], rel_tol=1e-6),
                f"Output rate drift: {label}",
            )
            require(positive_int(trial.get("peak_bytes")), f"Invalid trial peak memory: {label}")
            require(trial.get("captures") == [], f"Capture during warm timing: {label}")
            check_dispatch_record(arm, trial, label)
    return timing


def collect_requests(row, arm):
    sequence = []
    parity = row["parity"]
    sequence.extend(parity["short"]["requests"])
    for record in parity["long"]:
        sequence.extend(record["requests"])
    sequence.extend(parity["fixtures"][case] for case in WORKLOADS)
    for case in WORKLOADS:
        sequence.append(row["timing"]["warmups"][case])
        sequence.extend(row["timing"]["cases"][case])
    return sequence


def validate_dispatch_summary(row, arm):
    require(isinstance(row.get("initial"), dict), f"Missing initial snapshot: {arm}")
    validate_snapshot(row["initial"], arm, f"{arm}/initial")
    sequence = collect_requests(row, arm)
    previous = row["initial"]
    for record in sequence:
        label = f"{arm}/{record.get('case')}/{record.get('phase')}"
        before, after = record["dispatch"]["before"], record["dispatch"]["after"]
        validate_snapshot(before, arm, label + "/before")
        validate_snapshot(after, arm, label + "/after")
        require(before == previous, f"Discontinuous dispatch snapshot: {label}")
        previous = after
    dispatch = row.get("dispatch")
    require(isinstance(dispatch, dict), f"Missing dispatch summary: {arm}")
    require(
        dispatch.get("requests") == len(sequence)
        and dispatch.get("parity_requests") == PARITY_CLEARS
        and dispatch.get("timing_requests") == TIMING_CLEARS,
        f"Wrong dispatch request counts: {arm}",
    )
    require(dispatch.get("graph_replays") == previous["graph_replays"], f"Wrong final graph replays: {arm}")
    require(dispatch.get("prefill_count") == previous["prefill_count"], f"Wrong final prefill count: {arm}")
    require(dispatch.get("fusion") is arm.startswith("candidate"), f"Wrong fusion summary: {arm}")
    require(dispatch.get("receipt") == previous["fusion"], f"Wrong final receipt: {arm}")
    captures = [value for record in sequence for value in record.get("captures", [])]
    require(row.get("capture_seconds") == captures, f"Capture list mismatch: {arm}")
    require(
        dispatch.get("captures") == len(captures)
        and dispatch.get("expected_prefill_count")
        == sum(expected_prefill_delta(record["prompt_length"]) for record in sequence),
        f"Wrong dispatch counters: {arm}",
    )


def validate_profile_summary(summary, *, mode, label, length=None):
    if isinstance(summary, dict) and summary.get("available") is False:
        raise ValueError(f"Profile unavailable: {label}: {summary.get('reason')}")
    try:
        timeline_profile.validate_summary(summary, mode=mode, require_mapping=mode in ("decode", "capture"))
    except ValueError as exc:
        raise ValueError(f"Invalid profile {label}: {exc}") from exc
    if mode == "prefill":
        require(summary.get("prompt_length") == length, f"Wrong prefill profile length: {label}")
        expected = prefill_profile.expected(length)
        require(summary.get("budget") == prefill_profile.BUDGET, f"Wrong prefill profile budget: {label}")
        require(summary.get("expected") == expected, f"Wrong prefill profile geometry: {label}")
        require(
            summary.get("chunk_count") == expected["chunk_count"],
            f"Wrong prefill profile chunks: {label}",
        )
        require(
            [chunk.get("rows") for chunk in summary.get("chunks", [])] == expected["chunks"],
            f"Wrong prefill profile chunk rows: {label}",
        )


def validate_profiles(row, arm, fixtures):
    profiles = row.get("profiles")
    require(isinstance(profiles, dict) and set(profiles) == set(WORKLOADS), f"Missing profiles: {arm}")
    for case in WORKLOADS:
        label = f"{arm}/{case}"
        block = profiles[case]
        require(
            isinstance(block, dict) and set(block) == {"prefill", "decode", "traffic_estimates"},
            f"Invalid profile block: {label}",
        )
        length = fixtures[case]["prompt_length"]
        validate_profile_summary(block["prefill"], mode="prefill", label=label + "/prefill", length=length)
        decode = block["decode"]
        if isinstance(decode, dict) and decode.get("available") is False:
            raise ValueError(f"Profile unavailable: {label}/decode: {decode.get('reason')}")
        require(isinstance(decode, dict), f"Missing decode profile: {label}")
        require(
            decode.get("available") is True
            and decode.get("diagnostic_only") is True
            and decode.get("excluded_from_timing") is True
            and decode.get("verified_decode_step") is True,
            f"Unverified decode profile: {label}",
        )
        for key in ("first_decode", "steady_state"):
            value = decode.get(key)
            if isinstance(value, dict) and value.get("available") is False:
                raise ValueError(f"Profile unavailable: {label}/{key}: {value.get('reason')}")
            validate_profile_summary(
                value, mode="capture" if key == "first_decode" else "decode", label=f"{label}/{key}"
            )
        require(
            isinstance(decode["first_decode"].get("kernel_sequence"), list),
            f"Missing ordered capture kernel sequence: {label}",
        )
        sequence = decode["first_decode"]["kernel_sequence"]
        expected_digest = timeline_profile.compute_sequence_digest(name for name, _ in sequence)
        for phase in ("first_decode", "steady_state"):
            value = decode[phase]
            require(
                value.get("compute_sequence_sha256") == expected_digest
                and value["kernel_count"] == len(sequence),
                f"Compute sequence mismatch: {label}/{phase}",
            )
            positions = value.get("buffer_positions")
            require(isinstance(positions, dict), f"Missing buffer positions: {label}/{phase}")
            if phase == "first_decode":
                for op in timeline_profile.ROCM_BUFFER_OPS:
                    require(
                        len(positions[op]) == sum(name == op for name, _ in sequence),
                        f"Buffer operation count mismatch: {label}/{phase}/{op}",
                    )
            else:
                timeline_profile.validate_buffer_counts(sequence, positions)
        require(
            decode["steady_state"].get("sequence_aligned") is True,
            f"Unaligned steady-state kernel sequence: {label}",
        )
        require(
            decode["steady_state"].get("mapping_source") == "capture-sequence",
            f"Wrong steady-state mapping source: {label}",
        )
        require(
            decode["steady_state"]["kernel_mapping"] == decode["first_decode"]["kernel_mapping"],
            f"Steady-state kernel mapping mismatch: {label}",
        )
        require(
            decode["first_decode"]["trace_sha256"] != decode["steady_state"]["trace_sha256"],
            f"Reused decode trace hash: {label}",
        )
        settings = decode.get("profile_settings")
        require(
            isinstance(settings, dict)
            and set(settings)
            == {
                "prompt_length",
                "context_limit",
                "context_remaining",
                "requested_max_tokens",
                "max_tokens",
                "budget",
                "ignore_eos",
                "scored",
                "stop_token_ids",
            },
            f"Missing decode profile sampling settings: {label}",
        )
        remaining = timeline_profile.MAX_CONTEXT - length
        expected_budget = min(16, remaining)
        require(
            settings["prompt_length"] == length
            and settings["context_limit"] == timeline_profile.MAX_CONTEXT
            and settings["context_remaining"] == remaining
            and settings["requested_max_tokens"] == 16
            and settings["max_tokens"] == expected_budget
            and settings["budget"] == expected_budget
            and expected_budget >= timeline_profile.MIN_DECODE_BUDGET
            and settings["ignore_eos"] is True
            and settings["scored"] is False
            and settings["stop_token_ids"] == [],
            f"Invalid decode profile sampling settings: {label}",
        )
        progress = decode.get("progress")
        require(
            isinstance(progress, dict)
            and set(progress)
            == {
                "prefill_chunks",
                "prefill_tokens",
                "tokens_generated",
                "decode_tokens",
                "steps",
                "first_decode_step",
                "steady_state_step",
                "followup_step",
            },
            f"Missing decode profile progress: {label}",
        )
        require(
            progress["prefill_chunks"] == len(prefill_profile.chunks(length))
            and type(progress["prefill_tokens"]) is int
            and progress["prefill_tokens"] >= 0
            and type(progress["tokens_generated"]) is int
            and type(progress["decode_tokens"]) is int
            and progress["decode_tokens"] >= 3
            and progress["tokens_generated"] == progress["prefill_tokens"] + progress["decode_tokens"]
            and progress["tokens_generated"] <= expected_budget
            and type(progress["steps"]) is int
            and type(progress["first_decode_step"]) is int
            and type(progress["steady_state_step"]) is int
            and type(progress["followup_step"]) is int
            and 0
            <= progress["first_decode_step"]
            < progress["steady_state_step"]
            < progress["followup_step"]
            < progress["steps"],
            f"Invalid decode profile progress: {label}",
        )
        outcome = decode.get("outcome")
        require(
            isinstance(outcome, dict)
            and set(outcome)
            == {"finished", "finish_reason", "aborted", "abort_steps", "active_after_cleanup"},
            f"Missing decode profile outcome: {label}",
        )
        require(
            isinstance(outcome["finished"], bool)
            and isinstance(outcome["aborted"], bool)
            and type(outcome["abort_steps"]) is int
            and outcome["abort_steps"] >= 0
            and outcome["active_after_cleanup"] is False
            and outcome["finished"] != outcome["aborted"],
            f"Invalid decode profile outcome: {label}",
        )
        if outcome["finished"]:
            require(
                outcome["finish_reason"] in ("length", "stop") and outcome["abort_steps"] == 0,
                f"Invalid finished decode profile outcome: {label}",
            )
        else:
            require(
                outcome["finish_reason"] is None and outcome["aborted"] is True,
                f"Invalid aborted decode profile outcome: {label}",
            )
        capture = decode.get("graph_capture")
        require(isinstance(capture, dict), f"Missing graph capture evidence: {label}")
        try:
            timeline_profile.validate_graph_capture(capture)
        except ValueError as exc:
            raise ValueError(f"Invalid graph capture evidence: {label}: {exc}") from exc
        require(decode.get("verified_followup") is True, f"Missing verified decode follow-up: {label}")
        require(
            decode.get("hardware_counters") == timeline_profile.HARDWARE_COUNTERS,
            f"Wrong decode counters: {label}",
        )
        traffic = decode.get("traffic_estimates")
        if isinstance(traffic, dict) and traffic.get("available") is False:
            raise ValueError(f"Profile unavailable: {label}/traffic: {traffic.get('reason')}")
        try:
            timeline_profile.validate_traffic_estimates(traffic, f"{label}/decode")
        except ValueError as exc:
            raise ValueError(f"Invalid decode traffic estimates: {label}: {exc}") from exc
        traffic = block["traffic_estimates"]
        require(
            isinstance(traffic, dict) and set(traffic) == {"prefix", "decode"},
            f"Missing traffic estimates: {label}",
        )
        for key, stage in (("prefix", "prefill"), ("decode", "decode")):
            item = traffic[key]
            require(
                isinstance(item, dict)
                and item.get("method") == "shape-dtype-estimate"
                and item.get("measured_hardware_counters") is False
                and item.get("stage") == stage
                and item.get("prompt_length") == length,
                f"Invalid traffic estimate: {label}/{key}",
            )
            components = item.get("components")
            require(
                isinstance(components, dict) and set(components) == set(timeline_profile.COMPONENTS),
                f"Incomplete traffic estimate: {label}/{key}",
            )
            require(
                all(positive_int(value) or value == 0 for value in components.values()),
                f"Invalid traffic bytes: {label}/{key}",
            )
            require(
                item.get("limits") == timeline_profile.TRAFFIC_LIMITS,
                f"Invalid traffic estimate limits: {label}/{key}",
            )


def validate_arm(row, arm, fixtures, *, original_12505=False):
    require(row.get("arm") == arm, f"Wrong arm identity: {arm}")
    require(row.get("stage") == "complete" and row.get("status") == "complete", f"Incomplete arm: {arm}")
    require(row.get("config") == arm_config(arm), f"Wrong arm config: {arm}")
    flags = expected_flags(arm)
    if original_12505:
        del flags[PREFILL_KERNEL]
    require(row.get("flags") == flags, f"Wrong flags: {arm}")
    require(row.get("settings") == settings_for_validation(row), f"Wrong frozen settings: {arm}")
    require(isinstance(row.get("manifest"), str) and hex_digest(row["manifest"]), f"Missing manifest: {arm}")
    require(isinstance(row.get("identity"), str) and hex_digest(row["identity"]), f"Missing identity: {arm}")
    require(positive_int(row.get("peak_bytes")), f"Invalid peak memory: {arm}")
    for key in ("hardware", "compiler", "wheel", "checkpoint"):
        require(isinstance(row.get(key), dict) and row[key], f"Missing {key}: {arm}")
    hardware = row["hardware"]
    require(
        isinstance(hardware.get("device"), str)
        and "MI210" in hardware["device"]
        and isinstance(hardware.get("arch"), str)
        and hardware["arch"].split(":")[0] == "gfx90a"
        and hardware.get("count") == 1,
        f"Expected one MI210 gfx90a device: {arm}",
    )
    require(
        isinstance(hardware.get("torch"), str)
        and isinstance(hardware.get("hip"), str)
        and isinstance(hardware.get("vllm"), str),
        f"Missing runtime identity: {arm}",
    )
    compiler = row["compiler"]
    require(
        isinstance(compiler.get("triton"), str) and isinstance(compiler.get("triton_distribution"), str),
        f"Missing compiler identity: {arm}",
    )
    wheel = row["wheel"]
    require(
        isinstance(wheel.get("name"), str)
        and wheel["name"].endswith(".whl")
        and hex_digest(wheel.get("sha256")),
        f"Invalid wheel identity: {arm}",
    )
    checkpoint = row["checkpoint"]
    require(isinstance(checkpoint.get("revision"), str), f"Missing checkpoint revision: {arm}")
    require(hex_digest(checkpoint.get("reference")), f"Missing checkpoint reference: {arm}")
    require(
        hex_digest(checkpoint.get("plan"))
        and hex_digest(checkpoint.get("prompts"))
        and hex_digest(checkpoint.get("files")),
        f"Invalid checkpoint identity: {arm}",
    )
    require(checkpoint.get("reference") == performance.REFERENCE_SHA256, f"Changed reference digest: {arm}")
    require(
        isinstance(row.get("clears"), list)
        and len(row["clears"]) == CLEARS
        and all(type(value) is int and value == 72 for value in row["clears"])
        and row.get("clear_count") == CLEARS,
        f"Wrong cache clears: {arm}",
    )
    require(
        row["parity"]["reference"] == checkpoint.get("reference"),
        f"Parity reference mismatch: {arm}",
    )
    require(
        isinstance(row.get("profile_clears"), list)
        and len(row["profile_clears"]) == 2 * len(WORKLOADS)
        and all(type(value) is int and value == 72 for value in row["profile_clears"]),
        f"Wrong profile cache clears: {arm}",
    )
    require_fixture_defs(row.get("fixtures"), arm)
    require(row["fixtures"] == fixtures, f"Mismatched fixture definitions: {arm}")
    validate_parity(row, arm, fixtures)
    validate_timing(row, arm, fixtures)
    validate_dispatch_summary(row, arm)
    validate_profiles(row, arm, fixtures)
    trial_peaks = [trial["peak_bytes"] for case in WORKLOADS for trial in row["timing"]["cases"][case]]
    require(row["peak_bytes"] == max(trial_peaks), f"Peak memory mismatch: {arm}")


def settings_for_validation(row):
    settings = row.get("settings")
    require(isinstance(settings, dict), "Missing settings")
    expected = q.settings("/model", 0)
    expected = {key: value for key, value in expected.items() if key != "model"}
    actual = {key: value for key, value in settings.items() if key != "model"}
    require(actual == expected, "Wrong frozen settings")
    return settings


def require_fixture_defs(fixtures, label):
    require(
        isinstance(fixtures, dict) and set(fixtures) == set(WORKLOADS),
        f"Missing fixture definitions: {label}",
    )
    for case in WORKLOADS:
        value = fixtures[case]
        require(isinstance(value, dict), f"Malformed fixture definition: {label}/{case}")
        info = FIXTURE_INFO[case]
        for key, wanted in info.items():
            require(value.get(key) == wanted, f"Wrong fixture {key}: {label}/{case}")
        require(hex_digest(value.get("prompt_digest")), f"Invalid fixture digest: {label}/{case}")
        if case in SHORT_CASES:
            prompt = SEALED_CASES[SHORT_CASES[case]][1]
            require(
                value["prompt_length"] == len(prompt) and value["prompt_digest"] == digest(prompt),
                f"Wrong short fixture: {label}/{case}",
            )
        elif case == "boundary-4088":
            require(
                value["prompt_length"] == 4088 and value["prompt_digest"] == performance.BOUNDARY_INPUT,
                f"Wrong boundary fixture: {label}/{case}",
            )
        else:
            require(
                value["prompt_length"] == 3968 and value.get("text_sha256") == NATURAL_TEXT_SHA256,
                f"Wrong natural fixture: {label}/{case}",
            )


def review(outdir):
    outdir = Path(outdir)
    require(outdir.is_dir(), "Missing evidence directory")
    summary_path = outdir / "summary.json"
    require(summary_path.is_file(), "Missing summary.json")
    summary_row = read(summary_path)
    require(isinstance(summary_row, dict), "Malformed summary")
    require(summary_row.get("status") == "complete", "Incomplete campaign summary")
    require(summary_row.get("arms") == list(ARMS), "Summary arms mismatch")
    require(summary_row.get("order") == list(ARMS), "Summary execution order mismatch")
    identity_path = outdir / "identity.json"
    require(identity_path.is_file(), "Missing identity.json")
    identity = read(identity_path)
    identity_digest = digest(identity)
    require(summary_row.get("identity") == identity_digest, "Summary identity mismatch")

    by_arm = {}
    for path in sorted(outdir.glob("*.json")):
        if path.name in ("summary.json", "identity.json"):
            continue
        try:
            row = read(path)
        except Exception as exc:
            raise ValueError(f"Malformed evidence file: {path.name}") from exc
        if not isinstance(row, dict) or "arm" not in row:
            continue
        arm = row["arm"]
        require(arm in ARMS, f"Unknown arm: {arm}")
        require(arm not in by_arm, f"Duplicate arm: {arm}")
        require(path.name == f"{arm}.json", f"Wrong arm file name: {path.name}")
        by_arm[arm] = row
    require(set(by_arm) == set(ARMS), "Missing arm evidence")
    rows = [by_arm[arm] for arm in ARMS]
    fixtures = rows[0].get("fixtures")
    require_fixture_defs(fixtures, "fixtures")
    # Only the intact offline archive may omit the selector. New launches
    # and their controller always require the explicit prefill setting.
    original_12505 = digest(rows) == ARMS_12505
    for arm in ARMS:
        validate_arm(by_arm[arm], arm, fixtures, original_12505=original_12505)
        row = by_arm[arm]
        require(row["identity"] == identity_digest, f"Arm identity mismatch: {arm}")
        checkpoint = row["checkpoint"]
        require(
            checkpoint.get("revision") == identity.get("revision")
            and checkpoint.get("plan") == identity.get("plan")
            and checkpoint.get("reference") == identity.get("reference")
            and checkpoint.get("prompts") == identity.get("prompts")
            and checkpoint.get("files") == digest(identity["files"]),
            f"Checkpoint identity mismatch: {arm}",
        )
    for key in ("manifest", "hardware", "compiler", "wheel", "checkpoint", "settings", "fixtures"):
        require(all(row[key] == rows[0][key] for row in rows), f"Mismatched {key}")
    for key in ("identity", "manifest", "wheel", "checkpoint", "hardware", "compiler"):
        require(summary_row.get(key) == rows[0][key], f"Summary {key} mismatch")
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
    for case in WORKLOADS:
        refs = [row["parity"]["fixtures"][case] for row in rows]
        require(
            len({record["prompt_digest"] for record in refs}) == 1,
            f"Mismatched fixture prompt digest: {case}",
        )
        require(
            len({(record["digest"], record["finish"], record["length"]) for record in refs}) == 1,
            f"Mismatched fixture output: {case}",
        )
        scores = refs[0]["scores"]
        for record in refs[1:]:
            require(
                max((abs(a - b) for a, b in zip(record["scores"], scores, strict=True)), default=0.0) <= ATOL,
                f"Fixture score drift: {case}",
            )
        prefixes = {tuple(record["prefix_tokens"]) for record in refs}
        require(len(prefixes) == 1, f"Mismatched fixture first tokens: {case}")
        reference_prefix_scores = refs[0]["scores"][:2]
        for record in refs[1:]:
            require(
                max(
                    (abs(a - b) for a, b in zip(record["scores"][:2], reference_prefix_scores, strict=True)),
                    default=0.0,
                )
                <= ATOL,
                f"Fixture first-decode score drift: {case}",
            )
        for row in rows:
            parity_record = row["parity"]["fixtures"][case]
            for trial in row["timing"]["cases"][case]:
                require(
                    (trial["digest"], trial["finish"], trial["length"])
                    == (parity_record["digest"], parity_record["finish"], parity_record["length"]),
                    f"Timed output drift: {row['arm']}/{case}",
                )
        signatures = {
            (trial["digest"], trial["finish"], trial["length"])
            for row in rows
            for trial in row["timing"]["cases"][case]
        }
        require(len(signatures) == 1, f"Cross-arm timed drift: {case}")

    arm_peak = {arm: by_arm[arm]["peak_bytes"] for arm in ARMS}
    metrics = ("ttft", "prompt_tps", "decode_tps", "elapsed", "output_tps", "peak_bytes")
    orders = []
    warnings = []
    for label, pair in zip(("control-first", "candidate-first"), ORDERS, strict=True):
        control_arm = next(arm for arm in pair if arm.startswith("control"))
        candidate_arm = next(arm for arm in pair if arm.startswith("candidate"))
        workloads = {}
        for case in WORKLOADS:
            side_stats = {}
            for side, arm in (("control", control_arm), ("candidate", candidate_arm)):
                side_stats[side] = {
                    metric: stats([trial[metric] for trial in by_arm[arm]["timing"]["cases"][case]])
                    for metric in metrics
                }
            delta = {}
            ratio = {}
            for metric in metrics:
                base = side_stats["control"][metric]["median"]
                value = side_stats["candidate"][metric]["median"]
                delta[metric] = value - base
                ratio[metric] = value / base
            workloads[case] = {
                "control": side_stats["control"],
                "candidate": side_stats["candidate"],
                "delta": delta,
                "ratio": ratio,
            }
            if delta["ttft"] > 0:
                warnings.append(
                    {"order": label, "workload": case, "metric": "ttft", "message": "TTFT regressed"}
                )
            if delta["prompt_tps"] < 0:
                warnings.append(
                    {
                        "order": label,
                        "workload": case,
                        "metric": "prompt_tps",
                        "message": "Prompt rate regressed",
                    }
                )
            if delta["decode_tps"] < 0:
                warnings.append(
                    {
                        "order": label,
                        "workload": case,
                        "metric": "decode_tps",
                        "message": "Decode rate regressed",
                    }
                )
            if delta["elapsed"] > 0:
                warnings.append(
                    {
                        "order": label,
                        "workload": case,
                        "metric": "elapsed",
                        "message": "Elapsed time regressed",
                    }
                )
            if delta["peak_bytes"] > 0:
                warnings.append(
                    {
                        "order": label,
                        "workload": case,
                        "metric": "peak_bytes",
                        "message": "Peak memory regressed",
                    }
                )
        peak = {
            "control": arm_peak[control_arm],
            "candidate": arm_peak[candidate_arm],
            "delta": arm_peak[candidate_arm] - arm_peak[control_arm],
            "ratio": arm_peak[candidate_arm] / arm_peak[control_arm],
        }
        orders.append(
            {
                "label": label,
                "order": list(pair),
                "arms": {"control": control_arm, "candidate": candidate_arm},
                "workloads": workloads,
                "peak_bytes": peak,
            }
        )
    profiles_out = {}
    rankings = {}
    max_error = max(by_arm[arm]["parity"]["max_error"] for arm in ARMS)
    for arm in ARMS:
        profiles_out[arm] = {}
        rankings[arm] = {}
        for case in WORKLOADS:
            block = by_arm[arm]["profiles"][case]
            prefill = block["prefill"]
            decode = block["decode"]
            profiles_out[arm][case] = {
                "prefill_trace": prefill["trace_sha256"],
                "prefill_host_us": prefill["host_step_us"],
                "prefill_busy_us": prefill["busy_us"],
                "first_decode_trace": decode["first_decode"]["trace_sha256"],
                "steady_trace": decode["steady_state"]["trace_sha256"],
                "capture_ms": decode["graph_capture"]["total_ms"],
                "capture_count": decode["graph_capture"]["captures"],
                "traffic_method": block["traffic_estimates"]["decode"]["method"],
            }
            rankings[arm][case] = {
                "prefill": timeline_profile.rank_components(prefill),
                "first_decode": timeline_profile.rank_components(decode["first_decode"]),
                "steady_state": timeline_profile.rank_components(decode["steady_state"]),
            }
    summary = {
        "arms": list(ARMS),
        "manifest": rows[0]["manifest"],
        "identity": rows[0]["identity"],
        "wheel": rows[0]["wheel"],
        "checkpoint": rows[0]["checkpoint"],
        "hardware": rows[0]["hardware"],
        "compiler": rows[0]["compiler"],
        "fixtures": fixtures,
        "arm_peak_bytes": arm_peak,
        "parity_max_error": max_error,
        "parity_signature": {arm: by_arm[arm]["parity"]["signature"] for arm in ARMS},
        "clears_per_arm": {arm: by_arm[arm]["clear_count"] for arm in ARMS},
        "profiles": profiles_out,
        "rankings": rankings,
        "serving_default_changed": False,
        "c4": {
            "status": "pending",
            "reason": "Four-request coverage is gated on #69 isolation and verified four-slot controls",
            "handoff": "issue #69 four-slot control comment/job 12350 (10a8f76/329e6358, short four-request controls)",
        },
    }
    return {"action": "report-only", "orders": orders, "warnings": warnings, "summary": summary}


def arm_environment(source, arm):
    from vllm_cdna2.models.mistral5_nano import run_4k

    require(arm in ARMS, f"Unknown arm: {arm}")
    for flag in REMOVED_FLAGS:
        require(flag not in source, f"Removed Nano flag in environment: {flag}")
    env = {key: value for key, value in source.items() if not key.startswith("VLLM_CDNA2_")}
    env.update({key: value for key, value in run_4k.ENV.items() if key != "ROCR_VISIBLE_DEVICES"})
    env["ROCR_VISIBLE_DEVICES"] = source.get(
        "ROCR_VISIBLE_DEVICES", run_4k.ENV.get("ROCR_VISIBLE_DEVICES", "0")
    )
    env.update(expected_flags(arm))
    for flag in REMOVED_FLAGS:
        env.pop(flag, None)
    return env


def spawn_arm(model, kit, checksum, out, arm, identity, timeout):
    env = arm_environment(os.environ, arm)
    code = "from scripts.nano_profiling import child_main; child_main()"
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


def run(model, kit, checksum, outdir, *, launch=None, timeout=ARM_TIMEOUT):
    from vllm_cdna2.models.mistral5_nano import run_4k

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
        "arms": list(ARMS),
        "planned_order": list(ARMS),
        "attempted_order": [],
        "order": [],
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
            require(result_path.is_file(), f"Missing result for {arm}")
            result = read(result_path)
            require(result.get("arm") == arm, f"Wrong arm file: {arm}")
            require(
                result.get("stage") == "complete" and result.get("status") == "complete",
                f"Incomplete arm: {arm}",
            )
            require(result.get("identity") == identity_digest, f"Changed identity: {arm}")
            require(result.get("manifest") == checksum, f"Changed manifest: {arm}")
            require(result.get("flags") == expected_flags(arm), f"Wrong flags: {arm}")
            require(result.get("wheel") == wheel, f"Changed wheel: {arm}")
            require(result.get("checkpoint") == checkpoint, f"Changed checkpoint: {arm}")
            require(
                isinstance(result.get("hardware"), dict) and result["hardware"], f"Missing hardware: {arm}"
            )
            require(
                isinstance(result.get("compiler"), dict) and result["compiler"], f"Missing compiler: {arm}"
            )
            if summary["hardware"] is None:
                summary["hardware"] = result["hardware"]
                summary["compiler"] = result["compiler"]
            else:
                require(result.get("hardware") == summary["hardware"], f"Changed hardware: {arm}")
                require(result.get("compiler") == summary["compiler"], f"Changed compiler: {arm}")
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


def _request(engine, prompt, request_id, params, *, scored, measure_events):
    import torch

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
    empty_steps = 0
    steps = 0
    max_empty = max(32, 2 * prefill_profile.expected(len(prompt))["chunk_count"] + 16)
    while engine.has_unfinished_requests():
        steps += 1
        require(steps <= max_empty + 8192, "Request step budget exhausted")
        rows = engine.step()
        now = time.perf_counter() - start
        require(isinstance(rows, list), "Missing engine output")
        if not rows:
            empty_steps += 1
            require(empty_steps <= max_empty, "Too many empty engine steps")
            continue
        for row in rows:
            require(
                row.request_id == request_id and list(row.prompt_token_ids) == list(prompt),
                "Wrong request output",
            )
            require(len(row.outputs) == 1, "Missing request output")
            out = row.outputs[0]
            current = list(out.token_ids)
            require(current[: len(tokens)] == tokens, "Changed committed prefix")
            for index in range(len(tokens), len(current)):
                token = current[index]
                require(type(token) is int and 0 <= token < 262144, "Invalid token id")
                tokens.append(token)
                if scored:
                    logprob = out.logprobs[index][token].logprob
                    require(number(logprob), "Invalid token log probability")
                    scores.append(float(logprob))
                times.append(now)
            if row.finished:
                require(finish is None, "Duplicate finish")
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
    require(finish is not None and tokens and len(tokens) <= params.max_tokens, "Incomplete request")
    if measure_events:
        require(len(times) > 1 and times[-1] > times[0], "Invalid timed request")
    return {
        "tokens": tokens,
        "scores": scores,
        "finish": finish,
        "ttft": times[0],
        "elapsed": elapsed,
        "device_prefill": device_prefill,
        "last_token_time": times[-1],
        "length": len(tokens),
        "empty_steps": empty_steps,
    }


def _check_target(target, arm, config):
    from vllm_cdna2.models.mistral5_nano import candidate, layout
    from vllm_cdna2.models.mistral5_nano.decode_graph import DecodeGraph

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
    require(layout.petit_tiles(candidate=True, draft=False) == (0, 0), "Expected default Petit layout")
    require(layout.single_widths((0, 0)) is None, "Expected default single layout")
    require(candidate.expert_options() == (16, False), "Expected default expert layout")
    require(candidate.fusion_options() == (config["conv"], config["rms"]), "Wrong fusion options")
    require(candidate.experiment_options() == (False,), "Router experiment must be off")
    require(candidate.mxfp4_options() is False, "MXFP4 stream must be off")
    require(isinstance(target.decode_graph, DecodeGraph), "Missing decode graph")
    require(target.vocab_head_mode == "off", "Vocabulary head selector must be off")
    require(getattr(target, "finalist_plan", None) is None, "Finalist plan must be off")
    ordered = target.model.ordered
    require(
        candidate.prefill_kernel(True, (0, 0), None, 16, False)
        == target.model.prefill_kernel
        == ordered.prefill_kernel
        == "off"
        and ordered.mv_tile == 1,
        f"Expected untiled ordered prefill in {arm}",
    )
    require(getattr(ordered, "finalist", None) is None, "Finalist dispatch must be off")
    fusion = getattr(ordered, "fusion", None)
    if config["conv"] or config["rms"]:
        require(isinstance(fusion, candidate.FusionDispatch), "Missing fusion dispatch")
        _validate_fusion_startup_receipt(fusion.receipt(), conv=config["conv"], rms=config["rms"])
    else:
        require(fusion is None, "Control arm has fusion dispatch")
        require(
            not hasattr(ordered, "conv_count") and not hasattr(ordered, "rms_count"),
            "Control has fusion counters",
        )
    require(getattr(ordered, "experiments", None) is None, "Experiment dispatch present")
    require(not hasattr(ordered, "prefill_tile"), "Removed prefill tile attribute present")


def run_arm(model, kit, checksum, outdir, arm, identity_digest):
    from importlib.metadata import version

    import torch
    from vllm import LLM
    from vllm.plugins import load_general_plugins

    from vllm_cdna2.models.mistral5_nano import nano_full as nf
    from vllm_cdna2.models.mistral5_nano import qualification_worker as worker
    from vllm_cdna2.models.mistral5_nano import run_4k
    from vllm_cdna2.models.mistral5_nano.integration import CDNA2NanoForCausalLM
    from vllm_cdna2.models.mistral5_nano.reference_4k import prefix

    config = arm_config(arm)
    flags = expected_flags(arm)
    for flag in REMOVED_FLAGS:
        require(flag not in os.environ, f"Removed Nano flag set: {flag}")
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
    settings = q.settings(model, 0)
    require(
        settings.get("tensor_parallel_size") == 1
        and settings.get("max_model_len") == 4096
        and settings.get("max_num_batched_tokens") == 512
        and settings.get("enable_prefix_caching") is False
        and settings.get("enable_chunked_prefill") is True
        and "speculative_config" not in settings
        and settings.get("enforce_eager") is True,
        "Wrong frozen serving settings",
    )
    report = {
        "arm": arm,
        "config": config,
        "stage": "load",
        "status": "running",
        "manifest": checksum,
        "identity": identity_digest,
        "flags": flags,
        "wheel": wheel,
        "checkpoint": checkpoint,
        "hardware": hardware,
        "compiler": compiler,
        "settings": settings,
        "clears": [],
        "clear_count": 0,
        "profile_clears": [],
        "capture_seconds": [],
        "peak_bytes": None,
    }
    result_path = outdir / f"{arm}.json"

    def progress(stage):
        torch.cuda.synchronize()
        report["stage"] = stage
        save(result_path, report)
        print(arm, stage, flush=True)

    try:
        torch.cuda.reset_peak_memory_stats()
        load_general_plugins()
        llm = LLM(**settings)
        engine = llm.llm_engine
        (target,) = llm.apply_model(lambda module: module)
        require(isinstance(target, CDNA2NanoForCausalLM), "Missing Nano target")
        _check_target(target, arm, config)
        reset_dispatch_state(target)
        require(
            not [layer for layer in target.cache_layers.values() if getattr(layer, "is_draft_layer", False)],
            "Draft cache present",
        )
        tokenizer = llm.get_tokenizer()
        template = q.check_tokenizer(tokenizer)
        fixtures = {}
        prompts = {}
        for case in WORKLOADS:
            prompts[case], fixtures[case] = workload_prompt(case, tokenizer)
        tokenizer_info = {
            "template": template,
            "vocab_size": tokenizer.vocab_size,
            "bos_token_id": tokenizer.bos_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        report["tokenizer"] = digest(tokenizer_info)
        report["inputs"] = digest({name: ids for name, (_, ids) in SEALED_CASES.items()})
        report["reference"] = identity.get("reference")
        report["fixtures"] = fixtures
        report["initial"] = snapshot(target)
        progress("ready")

        def clear_state():
            require(not engine.has_unfinished_requests(), "Reset with active requests")
            count = nf.clear_state(engine, target, draft=None)
            require(count == 72, "Wrong cache count")
            return count

        def reset():
            count = clear_state()
            report["clears"].append(count)
            report["clear_count"] = len(report["clears"])

        def profile_reset():
            count = clear_state()
            report["profile_clears"].append(count)

        def params_for(cap, *, scored, ignore_eos):
            return worker.sampling(cap, scored=scored, ignore_eos=ignore_eos)

        def execute(prompt, request_id, cap, *, scored, ignore_eos, measure_events):
            start = len(report["capture_seconds"])
            with performance.capture_times(torch, report["capture_seconds"]):
                row = _request(
                    engine,
                    prompt,
                    request_id,
                    params_for(cap, scored=scored, ignore_eos=ignore_eos),
                    scored=scored,
                    measure_events=measure_events,
                )
            return row, report["capture_seconds"][start:]

        parity = {
            "tokenizer": report["tokenizer"],
            "inputs": report["inputs"],
            "reference": report["reference"],
        }
        short_rows = {}
        short_requests = []
        for name, (_, prompt) in SEALED_CASES.items():
            reset()
            before = snapshot(target)
            row, captures = execute(
                prompt, f"{arm}-short-{name}", 8, scored=True, ignore_eos=False, measure_events=False
            )
            after = snapshot(target)
            record = request_record(
                name, prompt, digest(prompt), row, before, after, captures, phase="parity-short"
            )
            check_dispatch_record(arm, record, f"{arm}/short/{name}")
            short_requests.append(record)
            short_rows[name] = row
        short_errors = nf.compare(short_rows, baseline, cap=8)
        short_max = max(short_errors.values())
        parity["short"] = {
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
        progress("parity-short")
        parity["long"] = []
        for rep in (1, 2):
            rows = {}
            requests = []
            for name, (_, prompt) in SEALED_CASES.items():
                reset()
                before = snapshot(target)
                row, captures = execute(
                    prompt,
                    f"{arm}-long-{rep}-{name}",
                    DECISIONS,
                    scored=True,
                    ignore_eos=False,
                    measure_events=False,
                )
                after = snapshot(target)
                record = request_record(
                    name, prompt, digest(prompt), row, before, after, captures, phase="parity-long"
                )
                check_dispatch_record(arm, record, f"{arm}/long-{rep}/{name}")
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
        parity["fixtures"] = {}
        for case in WORKLOADS:
            prompt = prompts[case]
            info = FIXTURE_INFO[case]
            reset()
            before = snapshot(target)
            row, captures = execute(
                prompt,
                f"{arm}-fixture-{case}",
                info["cap"],
                scored=True,
                ignore_eos=info["ignore_eos"],
                measure_events=False,
            )
            after = snapshot(target)
            require(row["length"] == info["cap"] and row["finish"] == "length", f"Wrong fixture stop: {case}")
            if case in SHORT_CASES:
                q.check_pair(row, expected[SHORT_CASES[case]])
            if case == "boundary-4088":
                require(
                    digest(row["tokens"]) == performance.BOUNDARY_OUTPUT, "4K sealed boundary output drift"
                )
            record = request_record(
                case,
                prompt,
                fixtures[case]["prompt_digest"],
                row,
                before,
                after,
                captures,
                phase="parity-fixture",
                cap=info["cap"],
                ignore_eos=info["ignore_eos"],
                scores=row["scores"],
                prefix_tokens=row["tokens"][:2],
                first_decode=digest([row["tokens"][:2], row["scores"][:2]]),
            )
            check_dispatch_record(arm, record, f"{arm}/fixture/{case}")
            parity["fixtures"][case] = record
        parity["clear_count"] = len(report["clears"])
        parity["max_error"] = max(short_max, *(record["max_error"] for record in parity["long"]))
        require(len(report["clears"]) == PARITY_CLEARS, "Wrong parity cache clear count")
        report["parity"] = parity
        progress("parity")

        timing = {"clear_count": 0, "warmups": {}, "cases": {}}
        report["timing"] = timing
        for case in WORKLOADS:
            prompt = prompts[case]
            info = FIXTURE_INFO[case]
            reference = parity["fixtures"][case]
            reset()
            invalidate_decode_graph(target)
            before = snapshot(target)
            row, captures = execute(
                prompt,
                f"{arm}-timing-warmup-{case}",
                info["cap"],
                scored=True,
                ignore_eos=info["ignore_eos"],
                measure_events=False,
            )
            after = snapshot(target)
            require(1 <= len(captures) <= 2, "Missing first-use timing capture")
            require(row["finish"] == "length" and row["length"] == info["cap"], "Timing warmup stop drift")
            require(
                (digest(row["tokens"]), row["finish"], row["length"])
                == (reference["digest"], reference["finish"], reference["length"]),
                "Timing warmup output drift",
            )
            warmup = request_record(
                case,
                prompt,
                fixtures[case]["prompt_digest"],
                row,
                before,
                after,
                captures,
                phase="timing-warmup",
                cap=info["cap"],
                ignore_eos=info["ignore_eos"],
                scores=row["scores"],
                prefix_tokens=row["tokens"][:2],
                first_decode=digest([row["tokens"][:2], row["scores"][:2]]),
            )
            check_dispatch_record(arm, warmup, f"{arm}/timing-warmup/{case}")
            timing["warmups"][case] = warmup
            progress(f"timing-warmup-{case}")
            trials = []
            for index in range(TRIALS):
                reset()
                before = snapshot(target)
                torch.cuda.reset_peak_memory_stats()
                row, captures = execute(
                    prompt,
                    f"{arm}-timing-{case}-{index}",
                    info["cap"],
                    scored=False,
                    ignore_eos=info["ignore_eos"],
                    measure_events=True,
                )
                after = snapshot(target)
                require(captures == [], "Graph capture during warm timing")
                require(row["finish"] == "length" and row["length"] == info["cap"], "Timed stop drift")
                require(
                    (digest(row["tokens"]), row["finish"], row["length"])
                    == (reference["digest"], reference["finish"], reference["length"]),
                    "Timed output drift",
                )
                peak = int(torch.cuda.max_memory_allocated())
                require(peak > 0, "Missing peak memory")
                trial = request_record(
                    case,
                    prompt,
                    fixtures[case]["prompt_digest"],
                    row,
                    before,
                    after,
                    captures,
                    phase="timing",
                    trial=index,
                    ttft=row["ttft"],
                    prompt_tps=len(prompt) / row["ttft"],
                    decode_tps=(row["length"] - 1) / (row["last_token_time"] - row["ttft"]),
                    elapsed=row["elapsed"],
                    output_tps=row["length"] / row["elapsed"],
                    last_token_time=row["last_token_time"],
                    peak_bytes=peak,
                )
                check_dispatch_record(arm, trial, f"{arm}/timing/{case}/{index}")
                trials.append(trial)
                progress(f"timing-{case}-{index}")
            timing["cases"][case] = trials
        timing["clear_count"] = len(report["clears"]) - PARITY_CLEARS
        require(len(report["clears"]) == CLEARS, "Wrong total cache clear count")
        final = snapshot(target)
        report["peak_bytes"] = max(
            trial["peak_bytes"] for trials in timing["cases"].values() for trial in trials
        )
        sequence = collect_requests(report, arm)
        report["dispatch"] = {
            "requests": len(sequence),
            "parity_requests": PARITY_CLEARS,
            "timing_requests": TIMING_CLEARS,
            "graph_replays": final["graph_replays"],
            "prefill_count": final["prefill_count"],
            "fusion": bool(config["conv"] or config["rms"]),
            "receipt": final["fusion"],
            "captures": len(report["capture_seconds"]),
            "expected_prefill_count": sum(
                expected_prefill_delta(record["prompt_length"]) for record in sequence
            ),
        }
        progress("timing")

        profiles = {}
        for case in WORKLOADS:
            prompt = prompts[case]
            prefill = timeline_profile.profile_prefill(
                engine, profile_reset, f"{arm}-profile-prefill-{case}", prompt
            )
            decode = timeline_profile.profile_decode(
                engine,
                target,
                profile_reset,
                f"{arm}-profile-decode-{case}",
                prompt,
                max_tokens=16,
                ignore_eos=True,
            )
            profiles[case] = {
                "prefill": prefill,
                "decode": decode,
                "traffic_estimates": {
                    "prefix": timeline_profile.estimate_traffic(
                        stage="prefill", prompt_length=len(prompt), emitted_tokens=1
                    ),
                    "decode": timeline_profile.estimate_traffic(
                        stage="decode",
                        prompt_length=len(prompt),
                        emitted_tokens=1,
                        context_length=len(prompt) + 1,
                    ),
                },
            }
            report["profiles"] = profiles
            progress(f"profile-{case}")
        report["profiles"] = profiles
        require(len(report["profile_clears"]) == 2 * len(WORKLOADS), "Wrong profile clear count")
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
        )
        print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    else:
        report = review(args.outdir)
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
