"""Fail-closed MI210 TP2 paired greedy-vs-probabilistic qualification gate.

This module is import-light: ``--help`` and offline review never import torch,
vLLM or transformers. Device qualification and any owner waiver remain #329;
greedy performance/context qualification remains #330; deployment config and
docs remain #331. No serving default or ``configs/`` file is changed.

CLI:
  python -m scripts.mini_mi210_tp2_probabilistic run --profile 4k|256k-shared \
      --order ab|ba|both --model /model --output /evidence \
      [--applications FILE]
  python -m scripts.mini_mi210_tp2_probabilistic review \
      --profile 4k|256k-shared --attempt ATTEMPT [--attempt ATTEMPT ...] \
      [--owner-waiver FILE] [--output review.json]
  python -m scripts.mini_mi210_tp2 run-paired ...   # delegating integration
  python -m scripts.mini_mi210_tp2 review-paired ... # delegating integration

The paired protocol records, per launch order and arm (greedy, probabilistic):
per-rank engine/worker/joint receipts, draft rejection/rollback evidence,
seeded frozen-prefix before/after replay around a shrinking-batch drain probe,
separate fixed-length and natural-stop workloads with deterministic planted
retrieval/quality answers, arm-blind automatic grading receipts, graph replay,
memory/capacity telemetry, timings and compact tokenless JSON/JSONL only.

The dedicated batch wrapper is ``scripts/mini-mi210-tp2-probabilistic.sh``:
  bash scripts/mini-mi210-tp2-probabilistic.sh <profile> <order>
"""

import argparse
import concurrent.futures
import functools
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from scripts import mini_mi210_tp2 as core
from scripts import mini_mi210_tp2_long as long_gate
from vllm_cdna2 import serve
from vllm_cdna2.io import append, digest, read, rows, save, save_rows, sha
from vllm_cdna2.models.inkling2_mini import draft_evidence, mini_long, mini_profiles
from vllm_cdna2.models.inkling2_mini import dspark_observe as obs

SCHEMA_VERSION = core.SCHEMA_VERSION
GATE = "mi210-tp2-probabilistic-paired"
KIND = "paired-probabilistic"
QUALITY_GATE = "mi210-tp2-paired-quality-review"
TP = 2
PROFILES = ("4k", "256k-shared")
ARMS = ("greedy", "probabilistic")
ORDERS = {"ab": ("greedy", "probabilistic"), "ba": ("probabilistic", "greedy")}
ORDER_SEEDS = {"ab": 181211, "ba": 181212}
PARTITION = core.PARTITION
FIRST_TOKEN_RATIO_LIMIT = 1.05
REQUEST_TIMEOUT_SECONDS = 1800.0
STARTUP_TIMEOUT_SECONDS = 900.0
GRAPH_DRAIN_SECONDS = 12.0
PROCESS_TERM_TIMEOUT_SECONDS = 30.0
PROCESS_KILL_TIMEOUT_SECONDS = 10.0
FROZEN_PROMPT_LENGTH = 1024
FIXED_PROMPT_LENGTH = 1024
FIXED_CAP = 32
NATURAL_CAP = 64
PRODUCER_SEED = 20261226
REPLAY_BOUNDARY = 262144
READER_SUFFIX_TOKENS = 32
EXPECTED_CACHED_READER = 262144
QUALITY_GRADER = "mi210-tp2-planted-code-regex-v1"
QUALITY_GRADER_VERSION = 1
HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
DATE_RE = re.compile(r"^[0-9]{4}-[0-9]{2}-[0-9]{2}$")
CODE_RE = re.compile(r"MINI-[A-Z0-9]+(?:-[A-Z0-9]+)*")

REQUEST_ROW_KEYS = frozenset(
    {
        "case",
        "workload",
        "phase",
        "load",
        "slot",
        "recipe",
        "prompt_tokens",
        "prompt_sha256",
        "prompt_token_sha256",
        "cap",
        "temperature",
        "seed",
        "ignore_eos",
        "stream",
        "completion_tokens",
        "finish_reason",
        "status",
        "error",
        "http_status",
        "output_sha256",
        "first_event_tokens",
        "token_events",
        "timings",
        "cached_tokens",
        "answer_text",
        "answer_sha256",
        "blind_id",
        "extracted_code",
        "expected_code",
        "foreign_codes_found",
        "passed",
    }
)
TIMING_KEYS = frozenset({"start", "first", "last", "end", "ttft_s", "decode_s", "elapsed_s", "decode_tps"})
QUALITY_CASE_KEYS = frozenset(
    {
        "blind_id",
        "answer_sha256",
        "expected_code",
        "extracted_code",
        "foreign_codes_found",
        "passed",
    }
)
QUALITY_REVIEW_KEYS = frozenset(
    {
        "schema_version",
        "gate",
        "blind",
        "grader",
        "grader_version",
        "grader_sha256",
        "date",
        "status",
        "pending",
        "cases",
        "receipt_sha256",
    }
)
NON_RESULTS = [
    "Offline review checks recorded evidence only; no device performance, capacity or quality "
    "result beyond this attempt is implied.",
    "Device qualification and any owner waiver outcome remain #329; greedy performance/context "
    "qualification remains #330; production config/docs remain #331.",
    "No serving default or configs/ change is established by this qualification attempt; "
    "TP4, TP8, 512K, 1M, DP2, MI250 and other out-of-scope profiles are excluded.",
]
REQUEST_VALIDATION = "request-validation.json"
EVENTS = "events.jsonl"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_profile(profile_name):
    if profile_name not in PROFILES:
        raise ValueError(f"Unsupported paired profile: {profile_name!r}")
    profile = mini_profiles.profile(profile_name)
    if profile_name == "4k":
        if (
            profile.name != "4k"
            or profile.max_model_len != 4096
            or profile.input_tokens != 4096
            or profile.suffix_tokens != 0
            or profile.reply_tokens != 0
            or profile.in_flight_tokens != 0
            or profile.slots_for(TP) != 4
            or profile.batch_tokens != 512
            or profile.prefix_caching is not False
            or profile.replay_boundary is not None
        ):
            raise ValueError("4K TP2 profile geometry differs from the pinned contract")
    else:
        long_gate.validate_selection(profile_name, "greedy", TP)
        profile = mini_profiles.profile(profile_name)
    return profile


def profile_loads(profile_name):
    validate_profile(profile_name)
    return (1, 4) if profile_name == "4k" else (1, 2)


def profile_slots(profile_name):
    return validate_profile(profile_name).slots_for(TP)


def natural_code(profile_name, load, slot):
    tag = "4K" if profile_name == "4k" else "256K"
    suffix = f"-{slot}" if load > 1 else ""
    return f"MINI-PAIR-{tag}-C{load}{suffix}"


def natural_prompt(code):
    return f"Access code: {code}. Reply with only the access code and nothing else."


def _text_recipe(code):
    return {
        "kind": "text",
        "template": "planted-code-v1",
        "expected_code": code,
        "text_sha256": sha256_text(natural_prompt(code)),
    }


@dataclass(frozen=True)
class PlanEntry:
    case: str
    workload: str
    phase: str
    load: int
    slot: int
    cap: int
    ignore_eos: bool
    recipe: object = None
    expected_code: str = None
    expected_cached_tokens: int = None

    @property
    def is_text(self):
        return isinstance(self.recipe, dict)

    @property
    def recipe_public(self):
        if self.is_text:
            return dict(self.recipe)
        return mini_long.recipe_summary(self.recipe)

    @property
    def prompt_public(self):
        if self.is_text:
            return {"prompt_tokens": None, "prompt_sha256": None}
        return {
            "prompt_tokens": self.recipe.length,
            "prompt_sha256": mini_long.recipe_digest(self.recipe),
        }

    def prompt_text(self):
        if not self.is_text:
            raise ValueError("Not a text recipe")
        return natural_prompt(self.expected_code)


def _frozen_entries(profile_name, stages):
    entries = []
    if profile_name == "4k":
        for stage in stages:
            for index in range(4):
                entries.append(
                    PlanEntry(
                        case=f"{stage}-{index}",
                        workload=stage,
                        phase=stage,
                        load=4,
                        slot=index,
                        cap=32,
                        ignore_eos=True,
                        recipe=mini_long.PromptRecipe(seed=352100 + index, length=FROZEN_PROMPT_LENGTH),
                    )
                )
        return entries
    for stage in stages:
        for index in range(2):
            entries.append(
                PlanEntry(
                    case=f"{stage}-{index}",
                    workload=stage,
                    phase=stage,
                    load=2,
                    slot=index,
                    cap=32,
                    ignore_eos=True,
                    recipe=mini_long.PromptRecipe(
                        seed=PRODUCER_SEED,
                        length=REPLAY_BOUNDARY + READER_SUFFIX_TOKENS,
                        markers=((REPLAY_BOUNDARY, index),),
                    ),
                    expected_cached_tokens=EXPECTED_CACHED_READER,
                )
            )
    return entries


def _producer_entries(profile_name):
    if profile_name != "256k-shared":
        return []
    profile = mini_profiles.profile(profile_name)
    return [
        PlanEntry(
            case="cold-producer",
            workload="producer",
            phase="cold-producer",
            load=1,
            slot=0,
            cap=32,
            ignore_eos=True,
            recipe=mini_long.PromptRecipe(
                seed=PRODUCER_SEED, length=profile.input_tokens + profile.suffix_tokens
            ),
            expected_cached_tokens=0,
        )
    ]


def _probe_entries(profile_name):
    if profile_name == "4k":
        caps = (32, 24, 16, 8)
        return [
            PlanEntry(
                case=f"shrink-probe-{index}",
                workload="probe",
                phase="shrink-probe",
                load=4,
                slot=index,
                cap=caps[index],
                ignore_eos=True,
                recipe=mini_long.PromptRecipe(seed=352200 + index, length=FROZEN_PROMPT_LENGTH),
            )
            for index in range(4)
        ]
    caps = (24, 8)
    return [
        PlanEntry(
            case=f"shrink-probe-{index}",
            workload="probe",
            phase="shrink-probe",
            load=2,
            slot=index,
            cap=caps[index],
            ignore_eos=True,
            recipe=mini_long.PromptRecipe(
                seed=PRODUCER_SEED,
                length=REPLAY_BOUNDARY + READER_SUFFIX_TOKENS,
                markers=((REPLAY_BOUNDARY, 2 + index),),
            ),
            expected_cached_tokens=EXPECTED_CACHED_READER,
        )
        for index in range(2)
    ]


def _workload_entries(profile_name, workload):
    entries = []
    for load in profile_loads(profile_name):
        phase = f"{workload}-c{load}"
        for slot in range(load):
            if workload == "fixed":
                seeds = (352300 if profile_name == "4k" else 352400) + load * 10 + slot
                entries.append(
                    PlanEntry(
                        case=f"{phase}-{slot}",
                        workload="fixed",
                        phase=phase,
                        load=load,
                        slot=slot,
                        cap=FIXED_CAP,
                        ignore_eos=True,
                        recipe=mini_long.PromptRecipe(seed=seeds, length=FIXED_PROMPT_LENGTH),
                    )
                )
            else:
                code = natural_code(profile_name, load, slot)
                entries.append(
                    PlanEntry(
                        case=f"{phase}-{slot}",
                        workload="natural",
                        phase=phase,
                        load=load,
                        slot=slot,
                        cap=NATURAL_CAP,
                        ignore_eos=False,
                        recipe=_text_recipe(code),
                        expected_code=code,
                    )
                )
    return entries


def plan_entries(profile_name):
    validate_profile(profile_name)
    entries = []
    entries.extend(_producer_entries(profile_name))
    entries.extend(_frozen_entries(profile_name, ("replay-before",)))
    entries.extend(_probe_entries(profile_name))
    entries.extend(_frozen_entries(profile_name, ("replay-after",)))
    entries.extend(_workload_entries(profile_name, "fixed"))
    entries.extend(_workload_entries(profile_name, "natural"))
    phases = []
    seen = set()
    for entry in entries:
        if entry.phase not in seen:
            seen.add(entry.phase)
            phases.append(entry.phase)
    for phase in phases:
        group = [entry for entry in entries if entry.phase == phase]
        load = group[0].load
        if len(group) != load or any(entry.load != load for entry in group):
            raise ValueError("Plan phase concurrency mismatch")
    return entries


def plan_groups(entries):
    groups = {}
    for entry in entries:
        groups.setdefault(entry.phase, []).append(entry)
    return groups


def plan_public(profile_name):
    public = []
    for entry in plan_entries(profile_name):
        item = {
            "case": entry.case,
            "workload": entry.workload,
            "phase": entry.phase,
            "load": entry.load,
            "slot": entry.slot,
            "cap": entry.cap,
            "ignore_eos": entry.ignore_eos,
            "recipe": entry.recipe_public,
            "expected_cached_tokens": entry.expected_cached_tokens,
            "expected_code": entry.expected_code,
        }
        item.update(entry.prompt_public)
        public.append(item)
    return public


def build_protocol_record(profile_name, model, applications_sha256=None):
    validate_profile(profile_name)
    record = {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE,
        "kind": KIND,
        "profile": profile_name,
        "tp": TP,
        "model": model,
        "loads": list(profile_loads(profile_name)),
        "slots": profile_slots(profile_name),
        "order_seeds": dict(ORDER_SEEDS),
        "first_token_ratio_limit": FIRST_TOKEN_RATIO_LIMIT,
        "quality_grader": QUALITY_GRADER,
        "quality_grader_version": QUALITY_GRADER_VERSION,
        "plan": plan_public(profile_name),
        "applications_sha256": applications_sha256,
    }
    return record


def validate_protocol_record(record, profile_name, model):
    if not isinstance(record, dict):
        raise ValueError("Missing protocol.json")
    apps = record.get("applications_sha256")
    if apps is not None and (not isinstance(apps, str) or HEX64.fullmatch(apps) is None):
        raise ValueError("Invalid applications digest in protocol")
    expected = build_protocol_record(profile_name, model, apps)
    if record != expected:
        raise ValueError("Protocol contract mismatch")
    return record


# ---------------------------------------------------------------------------
# Request execution and compact tokenless request evidence.


def _entry_by_case(profile_name):
    return {entry.case: entry for entry in plan_entries(profile_name)}


def _parse_quality_answer(answer_text, expected_code):
    if not isinstance(answer_text, str) or len(answer_text) > 512:
        raise ValueError("Malformed natural answer text")
    codes = sorted(set(CODE_RE.findall(answer_text)))
    extracted = codes[0] if len(codes) == 1 else None
    foreign = sorted(code for code in codes if code != expected_code)
    passed = extracted == expected_code and not foreign and expected_code in answer_text
    return extracted, foreign, passed


def _timing_summary(start, first, last, end, completion_tokens, finish_reason, status):
    for name, value in (("start", start), ("first", first), ("last", last), ("end", end)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {name} timing")
    if not start <= first <= last <= end:
        raise ValueError("Invalid request timings")
    decode_seconds = last - first
    return {
        "start": start,
        "first": first,
        "last": last,
        "end": end,
        "ttft_s": first - start,
        "decode_s": decode_seconds,
        "elapsed_s": end - start,
        "decode_tps": (
            (completion_tokens - 1) / decode_seconds if completion_tokens > 1 and decode_seconds > 0 else None
        ),
    }


def _completion_request(base, entry, sampler, order_seed, prompt_tokens, timeout=REQUEST_TIMEOUT_SECONDS):
    body = {
        "model": serve.MODEL,
        "prompt": prompt_tokens,
        "max_tokens": entry.cap,
        "seed": order_seed,
        "ignore_eos": entry.ignore_eos,
        "stream": True,
        "add_special_tokens": False,
        "skip_special_tokens": False,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    if sampler == "greedy":
        body["temperature"] = 0
    else:
        body["temperature"] = 1.0
        body["top_p"] = 1.0
        body["top_k"] = -1
    start = time.perf_counter()
    first = last = None
    ids = []
    token_events = 0
    finish = usage = None
    done = False
    error = http_status = None
    prompt_matches = False
    text_parts = []
    try:
        request = urllib.request.Request(
            base + "/v1/completions",
            json.dumps(body).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            http_status = getattr(response, "status", 200)
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done = True
                    break
                chunk = json.loads(payload)
                if chunk.get("error"):
                    raise ValueError(str(chunk["error"]))
                for choice in chunk.get("choices", []):
                    if choice.get("index") != 0 or finish is not None or usage is not None:
                        raise ValueError("Unexpected completion stream choice")
                    echo = choice.get("prompt_token_ids")
                    if echo is not None:
                        if echo != prompt_tokens:
                            raise ValueError("Completion prompt token sequence changed")
                        prompt_matches = True
                    part = choice.get("token_ids") or []
                    if part:
                        now = time.perf_counter()
                        if any(
                            type(token) is not int or not 0 <= token < mini_long.VOCAB_SIZE for token in part
                        ):
                            raise ValueError("Invalid completion token ID")
                        token_events += 1
                        first = now if first is None else first
                        last = now
                        ids.extend(part)
                    text = choice.get("text")
                    if isinstance(text, str) and text:
                        text_parts.append(text)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                if chunk.get("usage"):
                    if not finish or usage is not None:
                        raise ValueError("Premature or repeated completion usage")
                    usage = chunk["usage"]
        if not done:
            raise ValueError("Missing completion stream terminator")
    except urllib.error.HTTPError as exc:
        http_status = exc.code
        error = f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    end = time.perf_counter()
    first_time = first if first is not None else start
    last_time = last if last is not None else first_time
    token_count = min(len(ids), entry.cap)
    cached = long_gate.extract_cached_tokens(usage)
    complete = (
        error is None
        and done
        and prompt_matches
        and isinstance(usage, dict)
        and usage.get("prompt_tokens") == len(prompt_tokens)
        and usage.get("completion_tokens") == len(ids)
        and token_events > 0
    )
    if complete:
        if entry.ignore_eos:
            complete = finish == "length" and len(ids) == entry.cap
        else:
            complete = finish in ("stop", "length") and (
                (finish == "length" and len(ids) == entry.cap)
                or (finish == "stop" and 0 <= len(ids) <= entry.cap)
            )
    if not complete and error is None:
        error = "Incomplete completion response"
    return {
        "prompt_tokens": len(prompt_tokens),
        "prompt_sha256": digest(prompt_tokens),
        "output_token_ids": ids[: entry.cap],
        "completion_tokens": token_count,
        "finish_reason": finish,
        "done": done,
        "status": "complete" if complete else "failed",
        "error": error,
        "http_status": http_status,
        "cached_tokens": cached,
        "start": start,
        "first": first_time,
        "last": last_time,
        "end": end,
        "seed": order_seed,
        "answer_text": "".join(text_parts),
        "token_events": token_events,
    }


def _tokenize_prompt(base, text, timeout=120.0):
    body = {"model": serve.MODEL, "prompt": text, "add_special_tokens": False}
    request = urllib.request.Request(
        base + "/tokenize",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read())
    tokens = payload.get("tokens") if isinstance(payload, dict) else None
    if not isinstance(tokens, list) or not tokens or any(type(token) is not int for token in tokens):
        raise ValueError("Tokenization returned no token IDs")
    return tokens


@functools.lru_cache(maxsize=256)
def _recipe_prompt_token_digest(recipe):
    """Digest the exact live prompt token stream written by dspark_observe."""
    return digest(mini_long.recipe_tokens(recipe))


def build_paired_request_row(entry, raw, sampler, order_seed):
    if sampler not in ARMS:
        raise ValueError(f"Unknown sampler: {sampler!r}")
    if type(order_seed) is not int:
        raise ValueError("Invalid order seed")
    temperature = 0.0 if sampler == "greedy" else 1.0
    prompt_token_sha256 = raw["prompt_sha256"]
    if entry.is_text:
        answer_text = raw.get("answer_text", "")
        if not isinstance(answer_text, str) or len(answer_text) > 512:
            raise ValueError("Invalid natural answer text")
        answer_sha = sha256_text(answer_text)
        extracted, foreign, passed = _parse_quality_answer(answer_text, entry.expected_code)
        blind_id = digest(["paired-natural", entry.case, answer_sha])
        prompt_sha256 = prompt_token_sha256
    else:
        answer_text = answer_sha = blind_id = extracted = foreign = None
        passed = None
        if raw.get("prompt_tokens") != entry.recipe.length:
            raise ValueError(f"Paired prompt length mismatch for {entry.case}")
        prompt_sha256 = mini_long.recipe_digest(entry.recipe)
    timings = _timing_summary(
        raw["start"],
        raw["first"],
        raw["last"],
        raw["end"],
        raw["completion_tokens"],
        raw.get("finish_reason"),
        raw["status"],
    )
    row = {
        "case": entry.case,
        "workload": entry.workload,
        "phase": entry.phase,
        "load": entry.load,
        "slot": entry.slot,
        "recipe": entry.recipe_public,
        "prompt_tokens": raw["prompt_tokens"],
        "prompt_sha256": prompt_sha256,
        "prompt_token_sha256": prompt_token_sha256,
        "cap": entry.cap,
        "temperature": temperature,
        "seed": raw.get("seed", order_seed),
        "ignore_eos": entry.ignore_eos,
        "stream": True,
        "completion_tokens": raw["completion_tokens"],
        "finish_reason": raw.get("finish_reason"),
        "status": raw["status"],
        "error": raw.get("error"),
        "http_status": raw.get("http_status"),
        "output_sha256": digest(raw.get("output_token_ids", [])),
        "first_event_tokens": 1 if raw.get("token_events", 0) else 0,
        "token_events": raw.get("token_events", 0),
        "timings": timings,
        "cached_tokens": raw.get("cached_tokens"),
        "answer_text": answer_text,
        "answer_sha256": answer_sha,
        "blind_id": blind_id,
        "extracted_code": extracted,
        "expected_code": entry.expected_code,
        "foreign_codes_found": foreign,
        "passed": passed,
    }
    core.assert_clean_evidence_value(row, f"request:{entry.case}")
    return row


def validate_paired_request_row(row, entry, profile_name, sampler, order_seed):
    if not isinstance(row, dict):
        raise ValueError("Malformed paired request record")
    core.assert_clean_evidence_value(row, f"request:{entry.case}")
    if set(row) != REQUEST_ROW_KEYS:
        missing = sorted(REQUEST_ROW_KEYS - set(row))
        extra = sorted(set(row) - REQUEST_ROW_KEYS)
        raise ValueError(f"Paired request schema mismatch: missing={missing}, extra={extra}")
    temperature = 0.0 if sampler == "greedy" else 1.0
    if (
        row.get("case") != entry.case
        or row.get("workload") != entry.workload
        or row.get("phase") != entry.phase
        or row.get("load") != entry.load
        or row.get("slot") != entry.slot
        or row.get("recipe") != entry.recipe_public
        or row.get("cap") != entry.cap
        or type(row.get("temperature")) is bool
        or row.get("temperature") != temperature
        or type(row.get("seed")) is not int
        or row.get("seed") != order_seed
        or row.get("ignore_eos") is not entry.ignore_eos
        or row.get("stream") is not True
    ):
        raise ValueError(f"Paired request identity or sampling mismatch for {entry.case}")
    prompt_tokens = row.get("prompt_tokens")
    if (
        type(prompt_tokens) is not int
        or prompt_tokens < 1
        or prompt_tokens > validate_profile(profile_name).max_model_len
    ):
        raise ValueError(f"Invalid prompt length for {entry.case}")
    if not isinstance(row.get("prompt_sha256"), str) or HEX64.fullmatch(row["prompt_sha256"]) is None:
        raise ValueError(f"Invalid prompt digest for {entry.case}")
    if (
        not isinstance(row.get("prompt_token_sha256"), str)
        or HEX64.fullmatch(row["prompt_token_sha256"]) is None
    ):
        raise ValueError(f"Invalid prompt token digest for {entry.case}")
    if entry.is_text:
        if row["prompt_token_sha256"] != row["prompt_sha256"]:
            raise ValueError(f"Paired natural prompt digest mismatch for {entry.case}")
    else:
        if prompt_tokens != entry.recipe.length or row["prompt_sha256"] != mini_long.recipe_digest(
            entry.recipe
        ):
            raise ValueError(f"Paired prompt recipe digest mismatch for {entry.case}")
        if row["prompt_token_sha256"] != _recipe_prompt_token_digest(entry.recipe):
            raise ValueError(f"Paired prompt token digest mismatch for {entry.case}")
    if (
        row.get("status") != "complete"
        or row.get("error") is not None
        or row.get("http_status") != 200
        or type(row.get("completion_tokens")) is not int
        or not 0 <= row["completion_tokens"] <= entry.cap
    ):
        raise ValueError(f"Incomplete paired request evidence for {entry.case}")
    finish = row.get("finish_reason")
    if entry.ignore_eos:
        if finish != "length" or row["completion_tokens"] != entry.cap:
            raise ValueError(f"Fixed-cap paired request did not complete honestly for {entry.case}")
    elif finish == "length":
        if row["completion_tokens"] != entry.cap:
            raise ValueError(f"Natural length finish does not match cap for {entry.case}")
    elif finish == "stop":
        if not 0 <= row["completion_tokens"] <= entry.cap:
            raise ValueError(f"Natural stop exceeds cap for {entry.case}")
    else:
        raise ValueError(f"Natural request has invalid finish reason for {entry.case}")
    if not isinstance(row.get("output_sha256"), str) or HEX64.fullmatch(row["output_sha256"]) is None:
        raise ValueError(f"Invalid output digest for {entry.case}")
    if type(row.get("token_events")) is not int or row["token_events"] < 0:
        raise ValueError(f"Invalid token events for {entry.case}")
    if row["completion_tokens"] > 0 and row.get("first_event_tokens") != 1:
        raise ValueError(f"Invalid first-event token accounting for {entry.case}")
    timings = row.get("timings")
    if not isinstance(timings, dict) or set(timings) != TIMING_KEYS:
        raise ValueError(f"Malformed paired request timings for {entry.case}")
    expected_timings = _timing_summary(
        timings.get("start"),
        timings.get("first"),
        timings.get("last"),
        timings.get("end"),
        row["completion_tokens"],
        finish,
        row["status"],
    )
    if timings != expected_timings:
        raise ValueError(f"Inconsistent paired request timing summary for {entry.case}")
    if row["completion_tokens"] > 1 and timings["decode_s"] <= 0:
        raise ValueError(f"Paired request decode did not span time for {entry.case}")
    cached = row.get("cached_tokens")
    if cached is not None:
        if type(cached) is not int or not 0 <= cached <= prompt_tokens:
            raise ValueError(f"Invalid cached token count for {entry.case}")
    if entry.expected_cached_tokens is not None and cached != entry.expected_cached_tokens:
        raise ValueError(f"Unexpected cached_tokens for {entry.case}: {cached!r}")
    if entry.is_text:
        answer_text = row.get("answer_text")
        if not isinstance(answer_text, str) or len(answer_text) > 512:
            raise ValueError(f"Malformed natural answer text for {entry.case}")
        answer_sha = sha256_text(answer_text)
        extracted, foreign, passed = _parse_quality_answer(answer_text, entry.expected_code)
        if (
            row.get("answer_sha256") != answer_sha
            or row.get("blind_id") != digest(["paired-natural", entry.case, answer_sha])
            or row.get("expected_code") != entry.expected_code
            or row.get("extracted_code") != extracted
            or row.get("foreign_codes_found") != foreign
            or row.get("passed") is not passed
        ):
            raise ValueError(f"Natural answer grading mismatch for {entry.case}")
    else:
        for key in (
            "answer_text",
            "answer_sha256",
            "blind_id",
            "extracted_code",
            "expected_code",
            "foreign_codes_found",
            "passed",
        ):
            if row.get(key) is not None:
                raise ValueError(f"Unexpected natural grading field {key} for {entry.case}")
    return row


def validate_request_records(profile_name, sampler, order_seed, records):
    entries = plan_entries(profile_name)
    if not isinstance(records, list) or len(records) != len(entries):
        raise ValueError("Incomplete paired request records")
    if [row.get("case") if isinstance(row, dict) else None for row in records] != [
        entry.case for entry in entries
    ]:
        raise ValueError("Paired request order mismatch")
    for entry, row in zip(entries, records, strict=True):
        validate_paired_request_row(row, entry, profile_name, sampler, order_seed)
    return records


def _cell_summary(rows):
    if not rows:
        raise ValueError("Missing paired timing cell")
    ttfts = [row["timings"]["ttft_s"] for row in rows]
    starts = [row["timings"]["start"] for row in rows]
    ends = [row["timings"]["end"] for row in rows]
    total_tokens = sum(row["completion_tokens"] for row in rows)
    span = max(ends) - min(starts)
    if span <= 0:
        raise ValueError("Invalid paired cell elapsed time")
    decode = [
        row["timings"]["decode_tps"]
        for row in rows
        if type(row["timings"]["decode_tps"]) in (int, float)
        and math.isfinite(row["timings"]["decode_tps"])
        and row["timings"]["decode_tps"] > 0
    ]
    stops = {"stop": 0, "length": 0}
    for row in rows:
        reason = row.get("finish_reason")
        if reason in stops:
            stops[reason] += 1
        else:
            raise ValueError("Missing honest finish reason in paired cell")
    lost = sum(
        1
        for row in rows
        if row.get("status") != "complete" or row.get("error") is not None or row.get("http_status") != 200
    )
    return {
        "requests": len(rows),
        "load": rows[0]["load"],
        "ttft_s": {
            "median": statistics.median(ttfts),
            "min": min(ttfts),
            "max": max(ttfts),
        },
        "joint_elapsed_s": span,
        "median_elapsed_s": statistics.median(row["timings"]["elapsed_s"] for row in rows),
        "aggregate_tps": total_tokens / span,
        "decode_tps": (
            {
                "median": statistics.median(decode),
                "min": min(decode),
                "max": max(decode),
            }
            if decode
            else None
        ),
        "tokens": total_tokens,
        "stops": stops,
        "natural_stops": stops["stop"],
        "length_capped": stops["length"],
        "lost_completions": lost,
    }


def build_timing_summary(profile_name, sampler, records):
    cells = {}
    for workload in ("fixed", "natural"):
        cells[workload] = {}
        for load in profile_loads(profile_name):
            group = [row for row in records if row.get("workload") == workload and row.get("load") == load]
            if len(group) != load:
                raise ValueError(f"Missing paired {workload} c{load} cell")
            cells[workload][f"c{load}"] = _cell_summary(group)
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile_name,
        "tp": TP,
        "sampler": sampler,
        "cells": cells,
    }


def validate_timing_summary(summary, profile_name, sampler, records):
    expected = build_timing_summary(profile_name, sampler, records)
    if summary != expected:
        raise ValueError("Paired timing summary mismatch")
    return expected


def build_replay_summary(profile_name, records):
    before = [row for row in records if row.get("workload") == "replay-before"]
    after = [row for row in records if row.get("workload") == "replay-after"]
    expected_count = 4 if profile_name == "4k" else 2
    if len(before) != expected_count or len(after) != expected_count:
        raise ValueError("Incomplete seeded frozen-prefix replay evidence")
    pairs = []
    for left, right in zip(before, after, strict=True):
        if (
            left["recipe"] != right["recipe"]
            or left.get("prompt_tokens") != right.get("prompt_tokens")
            or left.get("prompt_sha256") != right.get("prompt_sha256")
            or left.get("prompt_token_sha256") != right.get("prompt_token_sha256")
            or left["cap"] != right["cap"]
            or left["seed"] != right["seed"]
            or left["ignore_eos"] != right["ignore_eos"]
        ):
            raise ValueError("Frozen-prefix replay input mismatch")
        matched = (
            left["output_sha256"] == right["output_sha256"]
            and left["finish_reason"] == right["finish_reason"]
            and left["completion_tokens"] == right["completion_tokens"]
        )
        if profile_name == "256k-shared":
            matched = matched and left["cached_tokens"] == right["cached_tokens"]
        pairs.append(
            {
                "before": left["case"],
                "after": right["case"],
                "output_sha256": right["output_sha256"],
                "finish_reason": right["finish_reason"],
                "completion_tokens": right["completion_tokens"],
                "matched": matched,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile_name,
        "pairs": pairs,
        "matched": all(item["matched"] for item in pairs),
        "status": "pass" if all(item["matched"] for item in pairs) else "fail",
    }


def validate_replay_summary(summary, profile_name, records):
    expected = build_replay_summary(profile_name, records)
    if summary != expected:
        raise ValueError("Seeded frozen-prefix replay summary mismatch")
    if expected["status"] != "pass" or expected["matched"] is not True:
        raise ValueError("Seeded frozen-prefix before/after replay diverged")
    return expected


def build_probe_summary(profile_name, records):
    rows_probe = [row for row in records if row.get("workload") == "probe"]
    slots = profile_slots(profile_name)
    if len(rows_probe) != slots:
        raise ValueError("Incomplete shrinking-batch/drain probe evidence")
    caps = [row["cap"] for row in rows_probe]
    if len(set(caps)) != len(caps) or max(caps) <= min(caps):
        raise ValueError("Shrinking probe does not shrink batch cap")
    starts = [row["timings"]["start"] for row in rows_probe]
    ends = [row["timings"]["end"] for row in rows_probe]
    overlap = max(starts) < min(ends)
    complete = all(
        row["status"] == "complete"
        and row["error"] is None
        and row["http_status"] == 200
        and row["finish_reason"] == "length"
        and row["completion_tokens"] == row["cap"]
        for row in rows_probe
    )
    cases = [
        {
            "case": row["case"],
            "cap": row["cap"],
            "completion_tokens": row["completion_tokens"],
            "finish_reason": row["finish_reason"],
            "output_sha256": row["output_sha256"],
            "ttft_s": row["timings"]["ttft_s"],
            "elapsed_s": row["timings"]["elapsed_s"],
        }
        for row in rows_probe
    ]
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile_name,
        "concurrency": slots,
        "cases": cases,
        "distinct_caps": True,
        "overlap": overlap,
        "all_complete": complete,
        "status": "pass" if complete and overlap else "fail",
    }


def validate_probe_summary(summary, profile_name, records):
    expected = build_probe_summary(profile_name, records)
    if summary != expected:
        raise ValueError("Shrinking-batch/drain probe summary mismatch")
    if expected["status"] != "pass" or expected["all_complete"] is not True:
        raise ValueError("Shrinking-batch/drain probe failed or did not overlap")
    return expected


# ---------------------------------------------------------------------------
# Arm-blind automatic retrieval/quality grading receipts.


def quality_grader_digest():
    return digest(
        {
            "name": QUALITY_GRADER,
            "version": QUALITY_GRADER_VERSION,
            "pattern": CODE_RE.pattern,
            "rule": "exactly-one-planted-code-and-no-foreign-code",
            "executes_generated_code": False,
        }
    )


def build_quality_review(natural_rows, review_date):
    if not isinstance(review_date, str) or DATE_RE.fullmatch(review_date) is None:
        raise ValueError("Invalid quality review date")
    date.fromisoformat(review_date)
    if not natural_rows:
        raise ValueError("Missing natural answers for blind quality review")
    unique = {}
    for row in natural_rows:
        if row.get("workload") != "natural":
            raise ValueError("Non-natural row in blind quality review")
        blind_id = row["blind_id"]
        case = {
            "blind_id": blind_id,
            "answer_sha256": row["answer_sha256"],
            "expected_code": row["expected_code"],
            "extracted_code": row["extracted_code"],
            "foreign_codes_found": list(row["foreign_codes_found"]),
            "passed": bool(row["passed"]),
        }
        if blind_id in unique and unique[blind_id] != case:
            raise ValueError("Conflicting blind grading entries for identical blind ID")
        unique[blind_id] = case
    cases = [unique[key] for key in sorted(unique)]
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "gate": QUALITY_GATE,
        "blind": True,
        "grader": QUALITY_GRADER,
        "grader_version": QUALITY_GRADER_VERSION,
        "grader_sha256": quality_grader_digest(),
        "date": review_date,
        "status": "complete",
        "pending": False,
        "cases": cases,
    }
    receipt["receipt_sha256"] = digest(receipt)
    return receipt


def validate_quality_review(receipt, natural_rows):
    if not isinstance(receipt, dict):
        raise ValueError("Missing quality-review.json")
    core.assert_clean_evidence_value(receipt, "quality-review.json")
    if set(receipt) != QUALITY_REVIEW_KEYS:
        raise ValueError("Quality review schema mismatch")
    if (
        receipt.get("schema_version") != SCHEMA_VERSION
        or receipt.get("gate") != QUALITY_GATE
        or receipt.get("blind") is not True
        or receipt.get("grader") != QUALITY_GRADER
        or receipt.get("grader_version") != QUALITY_GRADER_VERSION
        or receipt.get("grader_sha256") != quality_grader_digest()
        or receipt.get("status") != "complete"
        or receipt.get("pending") is not False
    ):
        raise ValueError("Incomplete or pending blind quality review")
    review_date = receipt.get("date")
    if not isinstance(review_date, str) or DATE_RE.fullmatch(review_date) is None:
        raise ValueError("Invalid blind quality review date")
    try:
        date.fromisoformat(review_date)
    except ValueError as exc:
        raise ValueError("Invalid blind quality review date") from exc
    content = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    if receipt.get("receipt_sha256") != digest(content):
        raise ValueError("Blind quality review digest mismatch")
    cases = receipt.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Missing blind quality cases")
    by_id = {}
    previous = None
    for case in cases:
        if not isinstance(case, dict) or set(case) != QUALITY_CASE_KEYS:
            raise ValueError("Malformed blind quality case")
        blind_id = case.get("blind_id")
        if not isinstance(blind_id, str) or HEX64.fullmatch(blind_id) is None or blind_id in by_id:
            raise ValueError("Invalid or duplicate blind quality ID")
        if previous is not None and blind_id < previous:
            raise ValueError("Blind quality cases are not deterministic-ordered")
        previous = blind_id
        if (
            not isinstance(case.get("answer_sha256"), str)
            or HEX64.fullmatch(case["answer_sha256"]) is None
            or not isinstance(case.get("expected_code"), str)
            or not isinstance(case.get("foreign_codes_found"), list)
            or any(not isinstance(code, str) for code in case["foreign_codes_found"])
            or type(case.get("passed")) is not bool
        ):
            raise ValueError("Malformed blind quality grade")
        if case["passed"] is not True:
            raise ValueError(f"Blind natural quality case {blind_id} failed")
        if case.get("extracted_code") != case["expected_code"] or case["foreign_codes_found"]:
            raise ValueError("Blind natural quality case has wrong or foreign code")
        by_id[blind_id] = case

    def _forbidden_labels(value, path="quality-review.json"):
        if isinstance(value, dict):
            for key, item in value.items():
                if str(key) in ("arm", "sampler", "label", "arm_label"):
                    raise ValueError(f"Arm label in blind quality review: {path}.{key}")
                _forbidden_labels(item, f"{path}.{key}")
        elif isinstance(value, list):
            for index, item in enumerate(value):
                _forbidden_labels(item, f"{path}[{index}]")
        elif isinstance(value, str):
            if value.strip().lower() in ("greedy", "probabilistic"):
                raise ValueError(f"Arm label in blind quality review: {path}")

    _forbidden_labels(receipt)
    observed = set()
    if not natural_rows:
        raise ValueError("Missing natural rows for blind quality review")
    for row in natural_rows:
        if row.get("workload") != "natural":
            raise ValueError("Non-natural row in blind quality validation")
        blind_id = row.get("blind_id")
        case = by_id.get(blind_id)
        if case is None:
            raise ValueError(f"Missing blind quality grade for {blind_id}")
        answer_text = row.get("answer_text")
        extracted, foreign, passed = _parse_quality_answer(answer_text, row["expected_code"])
        if (
            row.get("answer_sha256") != sha256_text(answer_text)
            or row.get("extracted_code") != extracted
            or row.get("foreign_codes_found") != foreign
            or row.get("passed") is not passed
            or passed is not True
            or case["answer_sha256"] != row["answer_sha256"]
            or case["expected_code"] != row["expected_code"]
            or case["extracted_code"] != extracted
            or case["foreign_codes_found"] != foreign
            or case["passed"] is not True
        ):
            raise ValueError(f"Blind quality grade mismatch for {row['case']}")
        observed.add(blind_id)
    if observed != set(by_id):
        raise ValueError("Blind quality review contains unobserved or missing cases")
    return {
        "status": "pass",
        "blind": True,
        "cases": len(by_id),
        "grader": QUALITY_GRADER,
        "date": review_date,
        "receipt_sha256": receipt["receipt_sha256"],
    }


# ---------------------------------------------------------------------------
# Per-rank worker/joint receipts and generic profile-aware draft evidence.


def validate_arm_worker_evidence(arm_dir, profile_name, sampler, identity_summary):
    summary = core.validate_worker_evidence(
        arm_dir, "dspark", sampler, identity_summary, profile=profile_name
    )
    receipts = summary.get("receipts")
    if not isinstance(receipts, list) or len(receipts) != TP:
        raise ValueError("Missing per-rank joint receipts")
    expected_shape = [profile_slots(profile_name), 7, 200058] if sampler == "probabilistic" else None
    for rank, receipt in enumerate(receipts):
        raw_receipt = read(Path(arm_dir) / f"rank-{rank}" / "joint.json")
        if (
            receipt.get("rank") != rank
            or receipt.get("tp") != TP
            or receipt.get("sampler") != sampler
            or raw_receipt.get("logits_shape") != expected_shape
            or receipt.get("bound") != core.KV_COUNTS
            or receipt.get("layout", {}).get("full") != ["bfloat16", [4, 32, 256]]
            or receipt.get("layout", {}).get("conv") != ["bfloat16", [4, 4, 2048]]
            or receipt.get("page_bytes") != core.PAGE_BYTES
        ):
            raise ValueError(f"Unexpected rank-{rank} TP2 joint receipt geometry")
    return summary


def _check_schedule_slot_geometry(slot, profile, label):
    core._require_hex(slot.get("owner_sha256"), label)
    for key in ("prompt_tokens", "max_tokens", "output_tokens", "computed", "width", "incoming"):
        if type(slot.get(key)) is not int or slot[key] < 0:
            raise ValueError(f"Invalid scheduled slot {key}")
    for key in ("placeholders", "pending_steps", "minimum"):
        if type(slot.get(key)) is not int or slot[key] < 0:
            raise ValueError(f"Invalid scheduled slot {key}")
    for key in ("admitted", "unused", "intermediate", "cap_guaranteed"):
        if type(slot.get(key)) is not bool:
            raise ValueError(f"Invalid scheduled slot {key}")
    if (
        slot["width"] <= 0
        or slot["width"] > profile.batch_tokens
        or slot["incoming"] > 7
        or slot["prompt_tokens"] <= 0
        or slot["prompt_tokens"] > profile.max_model_len
        or slot["computed"] > profile.max_model_len
        or slot["max_tokens"] <= 0
        or slot["max_tokens"] > profile.max_model_len
    ):
        raise ValueError("Invalid paired scheduled slot geometry")
    if "prompt_sha256" in slot and slot["prompt_sha256"] is not None:
        core._require_hex(slot.get("prompt_sha256"), "scheduled prompt digest")


def _check_no_eviction(record, label):
    if not isinstance(record, dict):
        return
    for key in ("evicted", "eviction"):
        value = record.get(key)
        if value is not None and value is not False:
            raise ValueError(f"Unexpected {label} eviction flag")
    for slot in record.get("slots", []):
        if isinstance(slot, dict):
            for key in ("evicted", "eviction"):
                value = slot.get(key)
                if value is not None and value is not False:
                    raise ValueError("Unexpected scheduled slot eviction flag")


def analyze_paired_draft_evidence(evidence_dir, profile, entries, sampler, request_rows):
    evidence_dir = Path(evidence_dir)
    if not isinstance(profile, mini_profiles.MiniDSparkProfile):
        profile = mini_profiles.profile(profile)
    if profile.name not in PROFILES:
        raise ValueError("Unsupported paired profile")
    if sampler not in ARMS:
        raise ValueError(f"Unknown sampler: {sampler!r}")
    if not isinstance(request_rows, list) or len(request_rows) != len(entries):
        raise ValueError("Missing paired request rows for draft validation")
    row_by_case = {row.get("case"): row for row in request_rows if isinstance(row, dict)}
    groups = plan_groups(entries)
    expected_phases = list(groups)

    def row_prompt_digest(entry):
        row = row_by_case.get(entry.case)
        if not isinstance(row, dict):
            raise ValueError(f"Missing paired request row for {entry.case}")
        value = row.get("prompt_token_sha256")
        if not isinstance(value, str) or HEX64.fullmatch(value) is None:
            raise ValueError(f"Invalid paired prompt token digest for {entry.case}")
        return value

    expected_by_phase = {
        phase: sorted(
            (
                row_by_case[entry.case]["prompt_tokens"],
                entry.cap,
                row_prompt_digest(entry),
            )
            for entry in phase_entries
        )
        for phase, phase_entries in groups.items()
    }
    phase_index = {phase: index for index, phase in enumerate(expected_phases)}
    marker_path = evidence_dir / obs.MARKER
    phase_path = evidence_dir / "draft-phase.json"
    schedule_path = evidence_dir / obs.SCHEDULE
    for path in (marker_path, phase_path, schedule_path):
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing DSpark observation evidence")
    marker = read(marker_path)
    core.assert_clean_evidence_value(marker, obs.MARKER)
    if (
        not isinstance(marker, dict)
        or marker.get("version") != 3
        or marker.get("smoke") is not False
        or not isinstance(marker.get("start_id"), str)
        or not marker["start_id"]
    ):
        raise ValueError("Invalid DSpark native marker")
    start_id = marker["start_id"]
    phase_marker = read(phase_path)
    core.assert_clean_evidence_value(phase_marker, "draft-phase.json")
    if (
        not isinstance(phase_marker, dict)
        or phase_marker.get("start_id") != start_id
        or phase_marker.get("phase") != expected_phases[-1]
        or phase_marker.get("observe_requested_steps") is not True
    ):
        raise ValueError("Stale or unexpected DSpark phase marker")
    schedule = rows(schedule_path)
    if not schedule:
        raise ValueError("Empty DSpark scheduler evidence")
    issued, returned = [], []
    for event in schedule:
        if not isinstance(event, dict) or type(event.get("returned")) is not bool:
            raise ValueError("Malformed DSpark scheduler event")
        core.assert_clean_evidence_value(event, obs.SCHEDULE)
        _check_no_eviction(event, "DSpark scheduler")
        if "preempted" in event and event.get("preempted") is not False:
            raise ValueError("Unexpected DSpark scheduler preemption")
        slots = event.get("slots")
        if not isinstance(slots, list) or not slots:
            raise ValueError("Missing DSpark scheduler slots")
        for slot in slots:
            if isinstance(slot, dict):
                _check_no_eviction(slot, "DSpark scheduler slot")
        (returned if event["returned"] else issued).append(event)
    if not issued or len(issued) != len(returned):
        raise ValueError("Incomplete DSpark scheduler events")
    for stream in (issued, returned):
        if [event.get("seq") for event in stream] != list(range(len(stream))):
            raise ValueError("Missing or reordered DSpark scheduler events")
    start_sha = digest(start_id)
    for event in schedule:
        if event.get("start_sha256") != start_sha:
            raise ValueError("Stale DSpark scheduler start")
        if not isinstance(event.get("phase"), str) or not event["phase"]:
            raise ValueError("Missing DSpark scheduler phase")
    phases_seen = []
    for event in issued:
        if event.get("preempted") is not False:
            raise ValueError("Unexpected DSpark scheduler preemption")
        if event.get("configured_steps") != 7:
            raise ValueError("Unexpected DSpark scheduler depth")
        if type(event.get("skip_drafts")) is not bool:
            raise ValueError("Missing DSpark skip-drafts evidence")
        phase = event["phase"]
        if not phases_seen or phases_seen[-1] != phase:
            if phase in phases_seen:
                raise ValueError("Interleaved DSpark scheduler phases")
            phases_seen.append(phase)
    while phases_seen and phases_seen[0] == "startup":
        phases_seen = phases_seen[1:]
    if phases_seen != expected_phases:
        raise ValueError(f"Unexpected DSpark scheduler phases: {phases_seen!r}")

    admitted_by_phase = {}
    owners_by_phase = {}
    max_active_slots = 0
    duplicate_admission = False
    admitted_owners = set()
    for event in issued:
        phase = event["phase"]
        if phase == "startup":
            continue
        if phase not in groups:
            raise ValueError("Admitted slot in unexpected DSpark phase")
        max_active_slots = max(max_active_slots, len(event["slots"]))
        if len(event["slots"]) > profile.slots_for(TP):
            raise ValueError("DSpark scheduler exceeded profile slot count")
        for slot in event["slots"]:
            if not isinstance(slot, dict):
                raise ValueError("Malformed scheduled slot")
            _check_schedule_slot_geometry(slot, profile, "scheduled owner")
            owners_by_phase.setdefault(phase, set()).add(slot["owner_sha256"])
            if slot["admitted"]:
                owner = slot["owner_sha256"]
                if owner in admitted_owners:
                    duplicate_admission = True
                admitted_owners.add(owner)
                admitted_by_phase.setdefault(phase, []).append(
                    (
                        slot["prompt_tokens"],
                        slot["max_tokens"],
                        slot.get("prompt_sha256"),
                        owner,
                    )
                )
    if duplicate_admission:
        raise ValueError("Duplicate DSpark slot admission observed")
    for phase, expected in expected_by_phase.items():
        admitted = admitted_by_phase.get(phase, [])
        if len(admitted) != len(expected):
            raise ValueError(f"Unexpected admitted paired request count in {phase}")
        observed_geometry = sorted((item[0], item[1]) for item in admitted)
        expected_geometry = sorted((item[0], item[1]) for item in expected)
        if observed_geometry != expected_geometry:
            raise ValueError(f"Unexpected admitted paired request geometry in {phase}")
        observed_full = sorted((item[0], item[1], item[2]) for item in admitted)
        expected_full = sorted((item[0], item[1], item[2]) for item in expected)
        if observed_full != expected_full:
            raise ValueError(f"Scheduled prompt digest mismatch in {phase}")
    if max_active_slots != profile.slots_for(TP):
        raise ValueError("Draft evidence lacks a full-slot phase")

    returned_by_seq = {event["seq"]: event for event in returned}
    rejected_count = 0
    proposed_total = verified_total = accepted_total = 0
    verification_calls = 0
    rollback_positions = rollback_events = 0
    rollback_phase_index = None
    stale_owner = False
    for event in returned:
        if not isinstance(event, dict) or event.get("seq") not in returned_by_seq:
            raise ValueError("DSpark scheduler return identity mismatch")
        if event.get("start_sha256") != start_sha:
            raise ValueError("DSpark scheduler return identity mismatch")
    for issue in issued:
        ret = returned_by_seq.get(issue["seq"])
        if ret is None:
            raise ValueError("Missing DSpark scheduler return")
        if ret.get("phase") != issue["phase"]:
            raise ValueError("DSpark scheduler return identity mismatch")
        issue_slots = issue["slots"]
        ret_slots = ret.get("slots")
        if not isinstance(ret_slots, list) or len(ret_slots) != len(issue_slots):
            raise ValueError("DSpark return slots differ from issue")
        issue_owners = [slot["owner_sha256"] for slot in issue_slots]
        ret_owners = []
        issue_by_owner = {slot["owner_sha256"]: slot for slot in issue_slots}
        if len(issue_by_owner) != len(issue_slots):
            raise ValueError("Duplicate owner in DSpark issue event")
        seen_ret = set()
        for slot in ret_slots:
            if not isinstance(slot, dict):
                raise ValueError("Malformed returned slot")
            _check_no_eviction(slot, "returned slot")
            core._require_hex(slot.get("owner_sha256"), "returned owner")
            owner = slot["owner_sha256"]
            if owner not in issue_by_owner:
                stale_owner = True
                raise ValueError("Stale DSpark return owner")
            if owner in seen_ret:
                raise ValueError("Duplicate DSpark return owner")
            seen_ret.add(owner)
            ret_owners.append(owner)
            if (
                type(slot.get("retired")) is not bool
                or type(slot.get("sampled")) is not int
                or not 0 <= slot["sampled"] <= 8
            ):
                raise ValueError("Invalid returned slot")
            for key in ("proposed", "verified"):
                value = slot.get(key)
                if value is not None and (type(value) is not int or not 0 <= value <= 7):
                    raise ValueError(f"Invalid returned slot {key}")
            computed = slot.get("computed")
            if computed is not None:
                if type(computed) is not int or not 0 <= computed <= profile.max_model_len:
                    raise ValueError("Invalid returned computed position")
                issued_slot = issue_by_owner[owner]
                delta = issued_slot["computed"] + issued_slot["width"] - computed
                if delta < 0:
                    raise ValueError("DSpark computed position advanced past scheduled width")
                if delta > 0:
                    rollback_positions += delta
                    rollback_events += 1
                    phase_id = phase_index.get(issue["phase"])
                    if phase_id is not None and (
                        rollback_phase_index is None or phase_id < rollback_phase_index
                    ):
                        rollback_phase_index = phase_id
            slot_proposed = slot.get("proposed")
            slot_verified = slot.get("verified")
            if slot_proposed is not None and slot_verified is not None:
                if slot_verified > slot_proposed:
                    raise ValueError("Verified DSpark drafts exceed proposals")
            if (
                slot_proposed is not None
                and slot_verified is not None
                and slot_proposed == slot_verified
                and slot_proposed > 0
            ):
                sampled = slot["sampled"]
                slot_accepted = max(0, min(slot_proposed, sampled - 1))
                slot_rejected = slot_proposed - slot_accepted
                proposed_total += slot_proposed
                verified_total += slot_verified
                accepted_total += slot_accepted
                rejected_count += slot_rejected
                verification_calls += 1
        if len(set(issue_owners)) != len(issue_owners) or set(issue_owners) != set(ret_owners):
            raise ValueError("DSpark return owners differ from issue")
    if verification_calls < 1 or verified_total < 1:
        raise ValueError("Missing DSpark verification evidence")
    rejection_observed = rejected_count >= 1
    rollback_observed = rollback_positions >= 1 and rollback_events >= 1
    recovery_observed = False
    if rollback_phase_index is not None:
        for event in returned:
            idx = phase_index.get(event.get("phase"))
            if idx is None or idx <= rollback_phase_index:
                continue
            for slot in event.get("slots", []):
                if isinstance(slot, dict) and slot.get("finish") in ("length", "stop"):
                    recovery_observed = True
    if sampler == "probabilistic":
        if not rejection_observed:
            raise ValueError("No DSpark draft rejection evidence observed")
        if not rollback_observed:
            raise ValueError("No DSpark rollback evidence observed")
        if not recovery_observed:
            raise ValueError("No post-rollback recovery evidence observed")

    directories = draft_evidence.worker_directories(evidence_dir, TP)
    issue_by_seq = {event["seq"]: event for event in issued}
    rank_summaries = []
    first_signatures = None
    for rank, rank_dir in enumerate(directories):
        calls_path = rank_dir / "draft-calls.jsonl"
        workers_path = rank_dir / obs.WORKER
        execution_path = rank_dir / "draft-execution.json"
        for path in (calls_path, workers_path, execution_path):
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Missing rank-{rank} DSpark worker evidence")
        calls = rows(calls_path)
        workers = rows(workers_path)
        if not calls or len(calls) != len(workers):
            raise ValueError(f"Incomplete rank-{rank} DSpark worker calls")
        if [row.get("seq") for row in calls] != list(range(len(calls))):
            raise ValueError(f"Missing or reordered rank-{rank} DSpark calls")
        if [row.get("seq") for row in workers] != list(range(len(workers))):
            raise ValueError(f"Missing or reordered rank-{rank} DSpark workers")
        execution = read(execution_path)
        core.assert_clean_evidence_value(execution, f"rank-{rank}/draft-execution.json")
        if (
            not isinstance(execution, dict)
            or execution.get("speculator") != "MiniDSparkSpeculator"
            or execution.get("width") != 8
            or not isinstance(execution.get("modes"), list)
            or not execution["modes"]
            or execution["modes"] != sorted(set(execution["modes"]))
            or any(mode not in ("eager", "decode-graph") for mode in execution["modes"])
            or "decode-graph" not in execution["modes"]
        ):
            raise ValueError(f"Invalid rank-{rank} DSpark lifetime execution")
        call_signatures, worker_signatures = [], []
        graph_calls = 0
        for seq, (call, worker) in enumerate(zip(calls, workers, strict=True)):
            if not isinstance(call, dict) or not isinstance(worker, dict):
                raise ValueError(f"Malformed rank-{rank} DSpark call")
            core.assert_clean_evidence_value(call, f"rank-{rank}/draft-calls.jsonl")
            core.assert_clean_evidence_value(worker, f"rank-{rank}/draft-worker.jsonl")
            if (
                call.get("start_id") != start_id
                or call.get("seq") != seq
                or not isinstance(call.get("phase"), str)
                or call["phase"] not in ("startup", *expected_phases)
                or call.get("speculator") != "MiniDSparkSpeculator"
                or call.get("query_width") != 8
                or type(call.get("requested_steps")) is not int
                or call["requested_steps"] not in (0, 7)
                or call.get("skip_drafts") not in (None, True, False)
            ):
                raise ValueError(f"Invalid rank-{rank} DSpark call identity")
            num_reqs = call.get("num_reqs")
            scheduled = call.get("scheduled")
            prefilling = call.get("is_prefilling")
            if (
                type(num_reqs) is not int
                or num_reqs < 1
                or not isinstance(scheduled, list)
                or len(scheduled) != num_reqs
                or any(type(value) is not int or value <= 0 for value in scheduled)
                or type(call.get("width")) is not int
                or call["width"] != sum(scheduled)
                or type(call.get("padded")) is not int
                or not call["width"] <= call["padded"] <= profile.batch_tokens
                or type(call.get("draft_tokens")) is not int
                or not 0 <= call["draft_tokens"] <= 7 * num_reqs
                or not isinstance(prefilling, list)
                or len(prefilling) != num_reqs
                or any(type(flag) is not bool for flag in prefilling)
                or call.get("has_prefill") is not any(prefilling)
                or type(call.get("decode_graph_eligible")) is not bool
                or call.get("execution") not in (None, "eager", "decode-graph")
            ):
                raise ValueError(f"Malformed rank-{rank} DSpark call geometry")
            if call["phase"] != "startup":
                if call["requested_steps"] > 0:
                    if call["execution"] not in ("eager", "decode-graph"):
                        raise ValueError(f"Missing rank-{rank} DSpark execution")
                    if (
                        not (
                            all(prefilling)
                            and call["draft_tokens"] == 0
                            and not call["decode_graph_eligible"]
                        )
                        and call["execution"] != "decode-graph"
                    ):
                        raise ValueError(f"Rank-{rank} DSpark fell back to eager decode")
                    draft_evidence.classify(call, "decode-graph", 8)
                elif call["execution"] is not None:
                    raise ValueError(f"Unexpected rank-{rank} context-only execution")
            if (
                worker.get("start_sha256") != start_sha
                or worker.get("seq") != seq
                or worker.get("phase") != call["phase"]
                or worker.get("execution") != call["execution"]
                or worker.get("requested_steps") != call["requested_steps"]
                or type(worker.get("replays")) is not int
                or worker["replays"] < 0
                or type(worker.get("graph_reqs")) is not int
                or worker["graph_reqs"] < 0
                or type(worker.get("generations")) is not int
                or worker["generations"] < 0
                or not isinstance(worker.get("storage"), list)
                or any(
                    not isinstance(span, list)
                    or len(span) != 2
                    or any(type(value) is not int or value < 0 for value in span)
                    for span in worker["storage"]
                )
            ):
                raise ValueError(f"Invalid rank-{rank} DSpark worker record")
            slots = worker.get("slots")
            if not isinstance(slots, list) or len(slots) != num_reqs:
                raise ValueError(f"Missing rank-{rank} DSpark worker slots")
            for slot in slots:
                if not isinstance(slot, dict):
                    raise ValueError(f"Malformed rank-{rank} DSpark worker slot")
                core._require_hex(slot.get("owner_sha256"), "worker owner")
                if "prompt_sha256" in slot and slot["prompt_sha256"] is not None:
                    core._require_hex(slot.get("prompt_sha256"), "worker prompt digest")
                    if call["phase"] != "startup":
                        issued_slot = next(
                            (
                                item
                                for item in issue_by_seq[seq]["slots"]
                                if item.get("owner_sha256") == slot["owner_sha256"]
                            ),
                            None,
                        )
                        if issued_slot is None or issued_slot.get("prompt_sha256") != slot["prompt_sha256"]:
                            raise ValueError(f"Rank-{rank} DSpark worker prompt digest mismatch")
                if call["phase"] != "startup" and slot["owner_sha256"] not in owners_by_phase.get(
                    call["phase"], set()
                ):
                    raise ValueError(f"Rank-{rank} DSpark worker owner differs from scheduler")
                for key, low, high in (
                    ("slot", 0, profile.slots_for(TP) - 1),
                    ("width", 1, profile.batch_tokens),
                    ("incoming", 0, 7),
                    ("computed", 0, profile.max_model_len),
                    ("prompt_tokens", 1, profile.max_model_len),
                ):
                    value = slot.get(key)
                    if type(value) is not int or not low <= value <= high:
                        raise ValueError(f"Invalid rank-{rank} DSpark worker slot {key}")
            if (
                [slot["width"] for slot in slots] != scheduled
                or sum(slot["incoming"] for slot in slots) != call["draft_tokens"]
                or len({slot["owner_sha256"] for slot in slots}) != num_reqs
            ):
                raise ValueError(f"Rank-{rank} DSpark worker geometry differs from call")
            if call["phase"] != "startup":
                issue = issue_by_seq[seq]
                if sorted(slot["owner_sha256"] for slot in slots) != sorted(
                    slot["owner_sha256"] for slot in issue["slots"]
                ):
                    raise ValueError(f"Rank-{rank} DSpark worker owners diverge from scheduler")
            if (
                call["phase"] != "startup"
                and call["requested_steps"] > 0
                and call["execution"] == "decode-graph"
            ):
                if worker["replays"] != 1 or worker["graph_reqs"] != num_reqs or worker["generations"] != 0:
                    raise ValueError(f"Rank-{rank} DSpark graph replay evidence mismatch")
                graph_calls += 1
            call_signatures.append(
                (
                    call.get("phase"),
                    call["execution"],
                    call["requested_steps"],
                    num_reqs,
                    tuple(scheduled),
                    tuple(prefilling),
                    call["has_prefill"],
                    call["draft_tokens"],
                    call["width"],
                    call["padded"],
                    call["decode_graph_eligible"],
                )
            )
            worker_signatures.append(
                (
                    worker["phase"],
                    worker["execution"],
                    worker["requested_steps"],
                    worker["replays"],
                    worker["graph_reqs"],
                    worker["generations"],
                    tuple(tuple(span) for span in worker["storage"]),
                    tuple(
                        (
                            slot["owner_sha256"],
                            slot["slot"],
                            slot["width"],
                            slot["incoming"],
                            slot["computed"],
                            slot["prompt_tokens"],
                            slot.get("prompt_sha256"),
                        )
                        for slot in slots
                    ),
                )
            )
        if first_signatures is None:
            first_signatures = (call_signatures, worker_signatures)
        elif (call_signatures, worker_signatures) != first_signatures:
            raise ValueError("Inconsistent per-rank DSpark worker streams")
        phase_sequence = [row["phase"] for row in calls if row["phase"] != "startup"]
        compressed = []
        for phase in phase_sequence:
            if not compressed or compressed[-1] != phase:
                compressed.append(phase)
        if compressed != expected_phases:
            raise ValueError(f"Rank-{rank} DSpark phases differ from protocol")
        if graph_calls < 1:
            raise ValueError(f"Rank-{rank} lacks live DSpark decode-graph evidence")
        rank_summaries.append(
            {
                "rank": rank,
                "calls": len(calls),
                "workers": len(workers),
                "graph_calls": graph_calls,
                "calls_sha256": sha(calls_path),
                "workers_sha256": sha(workers_path),
                "execution": execution,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile.name,
        "tp": TP,
        "start_id": start_id,
        "phases": expected_phases,
        "preemption_observed": False,
        "eviction_observed": False,
        "duplicate_admission_observed": False,
        "stale_owner_observed": stale_owner,
        "max_active_slots": max_active_slots,
        "ranks": rank_summaries,
        "scheduler": {
            "schedule_sha256": sha(schedule_path),
            "issues": len(issued),
            "returns": len(returned),
            "verification_calls": verification_calls,
            "proposed": proposed_total,
            "verified": verified_total,
            "accepted": accepted_total,
            "rejected": rejected_count,
            "rollback_positions": rollback_positions,
            "rollback_events": rollback_events,
            "preemptions": 0,
            "evictions": 0,
        },
        "rejection_observed": rejection_observed,
        "rollback_observed": rollback_observed,
        "recovery_observed": recovery_observed,
    }


# ---------------------------------------------------------------------------
# Identity, server contracts, graphs, memory, capacity and rollback.


def validate_paired_server(arm_dir, profile_name, sampler, model):
    arm_dir = Path(arm_dir)
    if profile_name == "4k":
        expected = core.validate_server_evidence(arm_dir, "dspark", sampler, model=model)
        return {
            "config": expected,
            "port": expected["port"],
            "profile": "4k",
            "sampler": sampler,
            "startup_seconds": read(arm_dir / "startup.json")["seconds"],
            "profile_geometry": {
                "slots": 4,
                "batch_tokens": 512,
                "decode_cudagraph_capture_request_sizes": [1, 2, 3, 4],
                "gpu_memory_utilization": None,
                "kv_cache_dtype": "bfloat16",
            },
        }
    profile = validate_profile(profile_name)
    return long_gate.validate_long_server_evidence(arm_dir, profile, sampler, model)


def validate_paired_identity(record, profile_name=PROFILES[0]):
    if profile_name not in PROFILES:
        raise ValueError(f"Unsupported paired profile: {profile_name!r}")
    if not isinstance(record, dict):
        raise ValueError("Missing identity.json")
    core.assert_clean_evidence_value(record, "identity.json")
    if (
        record.get("schema_version") != SCHEMA_VERSION
        or record.get("gate") != GATE
        or record.get("kind") != KIND
    ):
        raise ValueError("Invalid paired identity schema")
    if record.get("profile") != profile_name:
        raise ValueError("Paired identity profile mismatch")
    if type(record.get("tp")) is not int or record.get("tp") != TP:
        raise ValueError("Paired identity TP mismatch")
    if record.get("status") != "complete":
        raise ValueError(f"Paired attempt status is {record.get('status')!r}")
    if record.get("failure") is not None:
        raise ValueError("Complete paired attempt records a failure")
    model = record.get("model")
    if not isinstance(model, str) or not model or model.strip() != model:
        raise ValueError("Invalid paired identity model path")
    allocation = record.get("allocation")
    if not isinstance(allocation, dict) or not isinstance(allocation.get("env"), dict):
        raise ValueError("Missing paired allocation record")
    host = allocation.get("hostname")
    if core.allocation_error(allocation["env"], host) is not None:
        raise ValueError("Invalid paired allocation record")
    expected_allocation = core.validate_allocation(allocation["env"], host)
    for key in (
        "job_id",
        "partition",
        "hostname",
        "tp",
        "gpu_count",
        "gpu_mask",
        "gpu_ids",
        "placement",
        "env",
    ):
        if allocation.get(key) != expected_allocation.get(key):
            raise ValueError(f"Paired allocation {key} mismatch")
    if allocation.get("partition") != PARTITION:
        raise ValueError("Paired allocation partition mismatch")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Missing paired provenance pins")
    for field, (_, pattern) in core.PROVENANCE_KEYS.items():
        value = provenance.get(field)
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise ValueError(f"Invalid paired provenance {field}")
    memory = core.validate_memory_entitlement(record.get("memory_entitlement"))
    runtime_summary = core.validate_runtime(record.get("runtime"))
    if runtime_summary["hostname"] != host:
        raise ValueError("Paired runtime hostname differs from allocation hostname")
    checkpoint = core.validate_checkpoint(record.get("checkpoint"))
    if record["checkpoint"].get("path") != model:
        raise ValueError("Paired checkpoint path differs from identity model path")
    devices = core.validate_devices(record.get("devices"))
    placements = core.validate_device_placements(
        record.get("device_placements"), expected_allocation, devices
    )
    return {
        "job_id": allocation["job_id"],
        "partition": allocation["partition"],
        "hostname": host,
        "tp": TP,
        "profile": profile_name,
        "model": model,
        "head_sha": provenance["head_sha"],
        "source_sha256": provenance["source_sha256"],
        "sif_sha256": provenance["sif_sha256"],
        "wheel_sha256": provenance["wheel_sha256"],
        "checkpoint": checkpoint,
        "runtime": runtime_summary,
        "site_hash": runtime_summary["site_hash"],
        "devices": devices,
        "placements": placements,
        "memory_entitlement": memory,
        "allocation": expected_allocation,
        "provenance": dict(provenance),
    }


def build_paired_graph_summary(arm_dir, profile_name, entries, draft_summary):
    arm_dir = Path(arm_dir)
    profile = validate_profile(profile_name)
    log_path = arm_dir / "logs" / "server.log"
    if not log_path.is_file() or log_path.is_symlink():
        raise ValueError("Missing server log for graph replay evidence")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    counts = core.parse_log_graph_counts(text)
    needed = {}
    groups = plan_groups(entries)
    for phase, group in groups.items():
        width = len(group)
        if width > profile.slots_for(TP):
            raise ValueError("Graph plan exceeds profile slots")
        for entry in group:
            if entry.workload in ("replay-before", "replay-after", "probe", "fixed") and entry.cap > 1:
                key = str(width)
                needed[key] = needed.get(key, 0) + (entry.cap - 1)
    if not needed:
        raise ValueError("Missing paired graph replay requirements")
    server_observed = all(counts.get(width, 0) >= count for width, count in needed.items())
    draft_calls = {str(item["rank"]): item["graph_calls"] for item in draft_summary["ranks"]}
    draft_observed = all(call >= 1 for call in draft_calls.values()) and len(draft_calls) == TP
    capture = [1, 2, 3, 4] if profile_name == "4k" else mini_long.capture_request_sizes(profile, TP)
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile_name,
        "tp": TP,
        "decode_cudagraph_capture_request_sizes": capture,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "full_counts": counts,
        "needed": needed,
        "server_observed": server_observed,
        "draft_graph_calls": draft_calls,
        "draft_observed": draft_observed,
        "observed": bool(server_observed and draft_observed),
    }


def validate_paired_graphs(arm_dir, profile_name, entries, draft_summary, saved=None):
    expected = build_paired_graph_summary(arm_dir, profile_name, entries, draft_summary)
    if saved is not None and saved != expected:
        raise ValueError("Graph replay evidence mismatch")
    if expected["server_observed"] is not True:
        raise ValueError("Missing target FULL replay counts")
    if expected["draft_observed"] is not True:
        raise ValueError("Missing per-rank draft FULL replay evidence")
    if expected["observed"] is not True:
        raise ValueError("Missing FULL replay evidence")
    return expected


def _observed_hbm_record(memory_summary):
    if memory_summary.get("available") is True:
        return {
            "available": True,
            "ranks": [
                {
                    "rank": entry["rank"],
                    "bdf": entry["bdf"],
                    "samples": entry["samples"],
                    "sampled_peak_bytes": entry["sampled_peak_bytes"],
                }
                for entry in memory_summary["ranks"]
            ],
            "unmapped_buses": list(memory_summary.get("unmapped_buses", [])),
        }
    return {
        "available": False,
        "reason": memory_summary.get("reason"),
        "ranks": [],
        "unmapped_buses": [],
    }


def build_paired_capacity_record(profile_name, identity_summary, memory_summary, draft_summary):
    profile = validate_profile(profile_name)
    if profile_name == "256k-shared":
        return long_gate.build_capacity_record(identity_summary, memory_summary, draft_summary, profile)
    device_bytes = [item["bytes"] for item in identity_summary["devices"]]
    if len(device_bytes) != TP or any(type(value) is not int or value <= 0 for value in device_bytes):
        raise ValueError("Missing per-rank device memory")
    slots = profile.slots_for(TP)
    max_active = draft_summary["max_active_slots"]
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": "4k",
        "tp": TP,
        "slots": slots,
        "max_model_len": profile.max_model_len,
        "visible_bytes": min(device_bytes),
        "slots_fit": max_active == slots,
        "max_active_slots": max_active,
        "zero_preemption": draft_summary["preemption_observed"] is False,
        "zero_eviction": draft_summary["eviction_observed"] is False,
        "observed_hbm": _observed_hbm_record(memory_summary),
        "device_claim": "Capacity observation contract only; no measured throughput or serving claim.",
    }


def validate_paired_capacity(evidence_dir, profile_name, identity_summary, memory_summary, draft_summary):
    path = Path(evidence_dir) / "capacity.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing capacity.json")
    recorded = read(path)
    if not isinstance(recorded, dict):
        raise ValueError("Malformed capacity.json")
    core.assert_clean_evidence_value(recorded, "capacity.json")
    if profile_name == "256k-shared":
        expected = validate_profile(profile_name)
        return long_gate.validate_long_capacity(
            evidence_dir, identity_summary, memory_summary, draft_summary, expected
        )
    expected = build_paired_capacity_record(profile_name, identity_summary, memory_summary, draft_summary)
    if recorded != expected:
        raise ValueError("Capacity or observed memory retention evidence mismatch")
    if expected["slots_fit"] is not True or expected["max_active_slots"] != expected["slots"]:
        raise ValueError("4K paired capacity evidence lacks four active slots")
    if expected["zero_preemption"] is not True or expected["zero_eviction"] is not True:
        raise ValueError("4K paired capacity evidence observed preemption or eviction")
    return expected


def build_paired_rollback_record(baseline_sha256, restarted_sha256):
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "restart": "fresh-default-4k-target-only",
        "profile_opt_in_removed": True,
        "dspark_opt_in_disabled": True,
        "baseline_sha256": baseline_sha256,
        "reference_sha256": restarted_sha256,
        "matched": baseline_sha256 == restarted_sha256,
        "scope": "Post-paired rollback only: fresh default 4K TP2 target-only greedy parity request "
        "with no paired profile opt-in or DSpark opt-in; no serving default or configs/ change.",
    }


def validate_paired_rollback(rollback_dir, model, identity_summary):
    rollback_dir = Path(rollback_dir)
    if not rollback_dir.is_dir():
        raise ValueError("Missing paired rollback evidence")
    baseline = long_gate.validate_default_4k_control(
        rollback_dir / "baseline", "greedy", model, identity_summary
    )
    restarted = long_gate.validate_default_4k_control(
        rollback_dir / "restarted", "greedy", model, identity_summary
    )
    path = rollback_dir / "rollback.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing paired rollback summary evidence")
    expected = build_paired_rollback_record(baseline["output_sha256"], restarted["output_sha256"])
    if read(path) != expected:
        raise ValueError("Paired rollback evidence mismatch")
    if expected["matched"] is not True:
        raise ValueError("Paired rollback parity digest differs from the baseline")
    return {
        "matched": True,
        "baseline_sha256": expected["baseline_sha256"],
        "reference_sha256": expected["reference_sha256"],
        "restart": expected["restart"],
        "scope": expected["scope"],
    }


def validate_paired_arm(
    arm_dir,
    profile_name,
    sampler,
    model,
    order_seed,
    entries,
    identity_summary,
):
    arm_dir = Path(arm_dir)
    profile = validate_profile(profile_name)
    server = validate_paired_server(arm_dir, profile_name, sampler, model)
    workers = validate_arm_worker_evidence(arm_dir, profile_name, sampler, identity_summary)
    requests_path = arm_dir / "requests.jsonl"
    if not requests_path.is_file() or requests_path.is_symlink():
        raise ValueError("Missing paired requests.jsonl")
    records = rows(requests_path)
    validate_request_records(profile_name, sampler, order_seed, records)
    timing_path = arm_dir / "timing.json"
    replay_path = arm_dir / "replay.json"
    probe_path = arm_dir / "probe.json"
    for path in (timing_path, replay_path, probe_path):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing {path.name}")
    timing = validate_timing_summary(read(timing_path), profile_name, sampler, records)
    replay = validate_replay_summary(read(replay_path), profile_name, records)
    probe = validate_probe_summary(read(probe_path), profile_name, records)
    draft_path = arm_dir / "draft-evidence.json"
    if not draft_path.is_file() or draft_path.is_symlink():
        raise ValueError("Missing paired draft-evidence.json")
    draft = analyze_paired_draft_evidence(arm_dir, profile, entries, sampler, records)
    if read(draft_path) != draft:
        raise ValueError("Paired draft evidence summary mismatch")
    graphs_path = arm_dir / "graphs.json"
    memory_path = arm_dir / "memory.json"
    for path in (graphs_path, memory_path):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing {path.name}")
    graphs = validate_paired_graphs(arm_dir, profile_name, entries, draft, read(graphs_path))
    bdfs = core.placement_bdf_map(identity_summary["placements"])
    device_bytes = {rank: item["bytes"] for rank, item in enumerate(identity_summary["devices"])}
    memory = core.validate_memory(arm_dir, read(memory_path), bdfs, device_bytes)
    capacity = validate_paired_capacity(arm_dir, profile_name, identity_summary, memory, draft)
    request_validation = None
    if sampler == "probabilistic":
        validation_path = arm_dir / REQUEST_VALIDATION
        if not validation_path.is_file() or validation_path.is_symlink():
            raise ValueError("Missing probabilistic arm request-validation.json")
        request_validation = core.validate_request_validation_record(
            read(validation_path), profile_name, sampler
        )
    return {
        "server": server,
        "workers": workers["workers"],
        "receipts": workers["receipts"],
        "records": records,
        "timing": timing,
        "replay": replay,
        "probe": probe,
        "draft": draft,
        "graphs": graphs,
        "memory": memory,
        "capacity": capacity,
        "request_validation": request_validation,
    }


def validate_paired_order(
    order_dir,
    order,
    profile_name,
    model,
    identity_summary,
):
    order_dir = Path(order_dir)
    if order not in ORDERS:
        raise ValueError(f"Unknown paired launch order: {order!r}")
    if not order_dir.is_dir():
        raise ValueError("Missing paired order directory")
    pass_path = order_dir / "pass.json"
    if not pass_path.is_file() or pass_path.is_symlink():
        raise ValueError("Missing paired pass.json")
    expected_pass = {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE,
        "kind": KIND,
        "order": order,
        "profile": profile_name,
        "tp": TP,
        "model": model,
        "seed": ORDER_SEEDS[order],
        "plan": plan_public(profile_name),
    }
    pass_data = read(pass_path)
    if pass_data != expected_pass:
        raise ValueError("Paired order pass metadata mismatch")
    actual_dirs = {path.name for path in order_dir.iterdir() if path.is_dir()}
    if actual_dirs != set(ARMS):
        raise ValueError("Missing or unexpected paired arm directories")
    entries = plan_entries(profile_name)
    arms = {}
    warnings = []
    for sampler in ARMS:
        arm = validate_paired_arm(
            order_dir / sampler,
            profile_name,
            sampler,
            model,
            ORDER_SEEDS[order],
            entries,
            identity_summary,
        )
        arms[sampler] = arm
        if arm["memory"]["available"] is False:
            warnings.append(f"{order}/{sampler} per-rank HBM mapping unavailable: {arm['memory']['reason']}")
    greedy_rows = arms["greedy"]["records"]
    prob_rows = arms["probabilistic"]["records"]
    if len(greedy_rows) != len(prob_rows):
        raise ValueError("Paired arms have different request groups")
    for left, right in zip(greedy_rows, prob_rows, strict=True):
        for key in (
            "case",
            "workload",
            "phase",
            "load",
            "slot",
            "recipe",
            "prompt_tokens",
            "prompt_sha256",
            "prompt_token_sha256",
            "cap",
            "seed",
            "ignore_eos",
            "stream",
        ):
            if left.get(key) != right.get(key):
                raise ValueError(f"Matched paired arm input differs for {left.get('case')}: {key}")
    cells = {}
    ratio_failures = []
    for workload in ("fixed", "natural"):
        cells[workload] = {}
        for load in profile_loads(profile_name):
            key = f"c{load}"
            greedy_cell = arms["greedy"]["timing"]["cells"][workload][key]
            prob_cell = arms["probabilistic"]["timing"]["cells"][workload][key]
            if greedy_cell["lost_completions"] or prob_cell["lost_completions"]:
                raise ValueError(f"Lost completions in paired {order}/{workload}/{key}")
            if greedy_cell["requests"] != load or prob_cell["requests"] != load:
                raise ValueError(f"Missing paired group in {order}/{workload}/{key}")
            greedy_ttft = greedy_cell["ttft_s"]["median"]
            prob_ttft = prob_cell["ttft_s"]["median"]
            if greedy_ttft <= 0:
                raise ValueError("Non-positive greedy first-token latency")
            ratio = prob_ttft / greedy_ttft
            passed = bool(math.isfinite(ratio) and ratio > 0 and ratio <= FIRST_TOKEN_RATIO_LIMIT + 1e-12)
            cell = {
                "order": order,
                "kind": workload,
                "load": load,
                "greedy_ttft_s": greedy_ttft,
                "probabilistic_ttft_s": prob_ttft,
                "ttft_ratio": ratio,
                "limit": FIRST_TOKEN_RATIO_LIMIT,
                "passed": passed,
                "greedy": greedy_cell,
                "probabilistic": prob_cell,
            }
            cells[workload][key] = cell
            if not passed:
                ratio_failures.append(
                    {
                        "order": order,
                        "kind": workload,
                        "load": load,
                        "ratio": ratio,
                        "limit": FIRST_TOKEN_RATIO_LIMIT,
                    }
                )
    return {
        "order": order,
        "seed": ORDER_SEEDS[order],
        "arms": arms,
        "cells": cells,
        "ratio_failures": ratio_failures,
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Device runner. No module in this path is imported by review/--help.


def _server_setup(arm_dir, profile_name, sampler, model):
    port = core._free_loopback_port()
    if profile_name == "4k":
        command = core.dspark_command(sampler, model=model, port=port)
        env = core.server_env(arm_dir, os.environ)
        config = core.server_config_record(command, "dspark", sampler, model, env, arm_dir)
    else:
        profile = validate_profile(profile_name)
        command = mini_long.serve_command(profile.name, TP, sampler, port, model=model)
        env = mini_long.serve_env(profile.name, os.environ, evidence_dir=arm_dir.resolve())
        config = mini_long.server_config_record(profile.name, TP, sampler, port, model=model, env=env)
    save(arm_dir / "server-command.json", command)
    save(arm_dir / "server-config.json", config)
    return port, command, env


def run_paired_arm(arm_dir, profile_name, sampler, order_seed, model, identity_summary, entries):
    arm_dir = Path(arm_dir)
    if arm_dir.exists():
        raise FileExistsError(f"Use a fresh paired arm directory: {arm_dir}")
    arm_dir.mkdir(parents=True)
    profile = validate_profile(profile_name)
    port, command, env = _server_setup(arm_dir, profile_name, sampler, model)
    logs_dir = arm_dir / "logs"
    logs_dir.mkdir()
    log_path = logs_dir / "server.log"
    start_id = uuid.uuid4().hex
    obs.arm_native(arm_dir, start_id)
    core._mark_phase(arm_dir, start_id, "startup")
    process = None
    log_handle = None
    memory_sampler = core._MemorySampler(arm_dir)
    public_rows = []
    validation_record = None
    try:
        log_handle = log_path.open("w", encoding="utf-8")
        memory_sampler.start()
        process = subprocess.Popen(
            command,
            env=env,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        started = time.monotonic()
        base = f"http://127.0.0.1:{port}"
        while True:
            if process.poll() is not None:
                raise RuntimeError("Paired Mini exited during startup; see logs/server.log")
            try:
                core._http_json(base, "/health", timeout=2)
                break
            except (OSError, ValueError):
                if time.monotonic() - started > STARTUP_TIMEOUT_SECONDS:
                    raise TimeoutError("Paired Mini startup deadline") from None
                time.sleep(2)
        save(arm_dir / "startup.json", {"seconds": time.monotonic() - started})
        tokenized = {}
        for entry in entries:
            if entry.is_text:
                tokenized[entry.case] = _tokenize_prompt(base, entry.prompt_text())
        groups = plan_groups(entries)
        first_phase = True
        for phase, group in groups.items():
            core._mark_phase(arm_dir, start_id, phase)
            prompts = {
                entry.case: (
                    tokenized[entry.case] if entry.is_text else mini_long.recipe_tokens(entry.recipe)
                )
                for entry in group
            }
            if len(group) == 1:
                raw_rows = [_completion_request(base, group[0], sampler, order_seed, prompts[group[0].case])]
            else:
                barrier = threading.Barrier(len(group), timeout=60)

                def send(entry):
                    barrier.wait()
                    return _completion_request(base, entry, sampler, order_seed, prompts[entry.case])

                with concurrent.futures.ThreadPoolExecutor(max_workers=len(group)) as pool:
                    raw_rows = list(pool.map(send, group))
            for entry, raw in zip(group, raw_rows, strict=True):
                row = build_paired_request_row(entry, raw, sampler, order_seed)
                public_rows.append(row)
            save_rows(arm_dir / "requests.jsonl", public_rows)
            if any(row["status"] != "complete" for row in public_rows[-len(group) :]):
                raise ValueError(f"Incomplete paired request stream in {phase}")
            obs.wait_for_returns(arm_dir, phase, timeout=60, native_size=len(group))
            if first_phase and sampler == "probabilistic":
                validation_record = core.run_request_validation(
                    base, profile_name, sampler, schedule_dir=arm_dir, model=model
                )
                save(arm_dir / REQUEST_VALIDATION, validation_record)
                if validation_record["status"] != "pass":
                    raise ValueError("Live probabilistic request-validation gate failed")
            first_phase = False
        time.sleep(GRAPH_DRAIN_SECONDS)
    finally:
        try:
            if process is not None:
                core.stop_process_group(process)
        finally:
            if log_handle is not None:
                log_handle.close()
            memory_sampler.stop()
    validate_paired_server(arm_dir, profile_name, sampler, model)
    workers = validate_arm_worker_evidence(arm_dir, profile_name, sampler, identity_summary)
    validate_request_records(profile_name, sampler, order_seed, public_rows)
    replay = build_replay_summary(profile_name, public_rows)
    save(arm_dir / "replay.json", replay)
    validate_replay_summary(replay, profile_name, public_rows)
    probe = build_probe_summary(profile_name, public_rows)
    save(arm_dir / "probe.json", probe)
    validate_probe_summary(probe, profile_name, public_rows)
    timing = build_timing_summary(profile_name, sampler, public_rows)
    save(arm_dir / "timing.json", timing)
    draft = analyze_paired_draft_evidence(arm_dir, profile, entries, sampler, public_rows)
    save(arm_dir / "draft-evidence.json", draft)
    graphs = build_paired_graph_summary(arm_dir, profile_name, entries, draft)
    save(arm_dir / "graphs.json", graphs)
    validate_paired_graphs(arm_dir, profile_name, entries, draft, graphs)
    bdfs = core.placement_bdf_map(identity_summary["placements"])
    device_bytes = {rank: item["bytes"] for rank, item in enumerate(identity_summary["devices"])}
    memory = core.build_memory_record(arm_dir, bdfs)
    save(arm_dir / "memory.json", memory)
    memory_summary = core.validate_memory(arm_dir, memory, bdfs, device_bytes)
    capacity = build_paired_capacity_record(profile_name, identity_summary, memory_summary, draft)
    save(arm_dir / "capacity.json", capacity)
    validate_paired_capacity(arm_dir, profile_name, identity_summary, memory_summary, draft)
    if validation_record is not None:
        core.validate_request_validation_record(read(arm_dir / REQUEST_VALIDATION), profile_name, sampler)
    return {
        "workers": workers["workers"],
        "records": public_rows,
        "timing": timing,
        "replay": replay,
        "probe": probe,
        "draft": draft,
        "graphs": graphs,
        "memory": memory_summary,
        "capacity": capacity,
        "request_validation": validation_record,
    }


def _validate_applications_file(path):
    path = Path(path)
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing locked applications file")
    from tests.helpers import mini_live_4k

    items = mini_live_4k.applications(path)
    if not isinstance(items, list) or len(items) != 12:
        raise ValueError("Locked applications file does not contain twelve applications")
    return sha(path)


def _prepare_output(out):
    out = Path(out)
    if out.exists():
        if not out.is_dir() or any(out.iterdir()):
            raise FileExistsError(f"Use a fresh output directory: {out}")
    else:
        out.mkdir(parents=True)
    return out


def run_paired_qualification(profile_name, order, model, output, applications=None):
    try:
        validate_profile(profile_name)
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    if order not in (*ORDERS, "both"):
        raise ValueError("Expected launch order ab, ba or both")
    model = str(Path(os.fspath(model)))
    applications_sha = _validate_applications_file(applications) if applications else None
    out = _prepare_output(output)
    events = out / EVENTS
    identity = {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE,
        "kind": KIND,
        "profile": profile_name,
        "tp": TP,
        "model": model,
        "status": "failed",
        "failure": None,
    }
    append(
        events,
        {"event": "start", "gate": GATE, "profile": profile_name, "order": order, "tp": TP},
    )
    stage = "allocation"
    try:
        allocation = core.validate_allocation(os.environ)
        core.export_effective_rocr(os.environ, allocation)
        identity["allocation"] = allocation
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "provenance"
        identity["provenance"] = core.validate_provenance(os.environ)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "memory"
        identity["memory_entitlement"] = core.collect_memory_entitlement()
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "runtime"
        host_metadata = core.collect_host_metadata()
        import torch

        identity["runtime"] = core.collect_runtime_identity(torch, host_metadata)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "checkpoint"
        identity["checkpoint"] = core.verify_checkpoint(model)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "devices"
        identity["devices"] = core.collect_devices(torch)
        identity["device_placements"] = core.collect_device_placements(torch, allocation, identity["devices"])
        probe = dict(identity, status="complete", failure=None)
        identity_summary = validate_paired_identity(probe, profile_name)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        save(out / "protocol.json", build_protocol_record(profile_name, model, applications_sha))
        entries = plan_entries(profile_name)
        selected_orders = list(ORDERS) if order == "both" else [order]
        orders_dir = out / "orders"
        orders_dir.mkdir()
        root_validation_saved = False
        for selected in selected_orders:
            order_dir = orders_dir / selected
            order_dir.mkdir()
            save(
                order_dir / "pass.json",
                {
                    "schema_version": SCHEMA_VERSION,
                    "gate": GATE,
                    "kind": KIND,
                    "order": selected,
                    "profile": profile_name,
                    "tp": TP,
                    "model": model,
                    "seed": ORDER_SEEDS[selected],
                    "plan": plan_public(profile_name),
                },
            )
            for sampler in ORDERS[selected]:
                stage = f"order-{selected}-{sampler}"
                result = run_paired_arm(
                    order_dir / sampler,
                    profile_name,
                    sampler,
                    ORDER_SEEDS[selected],
                    model,
                    identity_summary,
                    entries,
                )
                if sampler == "probabilistic" and not root_validation_saved:
                    save(out / REQUEST_VALIDATION, result["request_validation"])
                    root_validation_saved = True
                append(events, {"event": "progress", "gate": GATE, "stage": stage})
        if not root_validation_saved:
            raise ValueError("Missing probabilistic arm request-validation evidence")
        stage = "rollback"
        rollback_dir = out / "rollback"
        rollback_dir.mkdir()
        baseline = long_gate.run_default_4k_control(
            rollback_dir / "baseline", "greedy", model, identity_summary
        )
        restarted = long_gate.run_default_4k_control(
            rollback_dir / "restarted", "greedy", model, identity_summary
        )
        save(
            rollback_dir / "rollback.json",
            build_paired_rollback_record(baseline["output_sha256"], restarted["output_sha256"]),
        )
        validate_paired_rollback(rollback_dir, model, identity_summary)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "quality"
        natural_rows = []
        for selected in selected_orders:
            for sampler in ARMS:
                natural_rows.extend(
                    row
                    for row in rows(orders_dir / selected / sampler / "requests.jsonl")
                    if row.get("workload") == "natural"
                )
        quality = build_quality_review(natural_rows, date.today().isoformat())
        save(out / "quality-review.json", quality)
        validate_quality_review(quality, natural_rows)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "validation"
        validate_paired_identity(dict(identity, status="complete", failure=None), profile_name)
        for selected in selected_orders:
            validate_paired_order(orders_dir / selected, selected, profile_name, model, identity_summary)
        path = out / REQUEST_VALIDATION
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing request-validation.json")
        core.validate_request_validation_record(read(path), profile_name, "probabilistic")
        identity["status"] = "complete"
        identity["failure"] = None
        append(events, {"event": "complete", "status": "complete"})
        rc = 0
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        identity["status"] = "failed"
        identity["failure"] = failure
        append(
            events,
            {"event": "failed", "status": "failed", "stage": stage, "failure": failure},
        )
        print(f"MI210 TP2 paired probabilistic gate failed at {stage}: {failure}", file=sys.stderr)
        rc = 1
    save(out / "identity.json", identity)
    core.write_manifest(out, GATE)
    return rc


# ---------------------------------------------------------------------------
# Offline fail-closed paired review and explicit owner waiver.


WAIVER_KEYS = frozenset(
    {
        "schema_version",
        "kind",
        "title",
        "issue",
        "date",
        "owner",
        "signature",
        "commit",
        "source_sha256",
        "sif_sha256",
        "wheel_sha256",
        "profile",
        "tp",
        "job_ids",
        "workloads",
        "orders",
        "failing_cells",
        "limits",
        "scope",
        "rollback",
        "expiry",
    }
)


def required_paired_root_files():
    names = {
        "identity.json",
        "protocol.json",
        "events.jsonl",
        REQUEST_VALIDATION,
        "quality-review.json",
    }
    names.add("rollback/rollback.json")
    for control in ("baseline", "restarted"):
        prefix = f"rollback/{control}"
        names.update(
            {
                f"{prefix}/server-command.json",
                f"{prefix}/server-config.json",
                f"{prefix}/startup.json",
                f"{prefix}/requests.jsonl",
                f"{prefix}/logs/server.log",
            }
        )
        for rank in range(TP):
            names.add(f"{prefix}/worker-{rank}.json")
    return names


def _validate_iso_date(value, label):
    if not isinstance(value, str) or DATE_RE.fullmatch(value) is None:
        raise ValueError(f"Invalid owner-waiver {label}")
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"Invalid owner-waiver {label}") from exc


def validate_owner_waiver(waiver, context, measured_failures):
    if not isinstance(waiver, dict):
        raise ValueError("Malformed owner waiver")
    core.assert_clean_evidence_value(waiver, "owner-waiver")
    if set(waiver) != WAIVER_KEYS:
        missing = sorted(WAIVER_KEYS - set(waiver))
        extra = sorted(set(waiver) - WAIVER_KEYS)
        raise ValueError(f"Owner waiver schema mismatch: missing={missing}, extra={extra}")
    if waiver.get("schema_version") != SCHEMA_VERSION or waiver.get("kind") != "owner-waiver":
        raise ValueError("Invalid owner-waiver schema or kind")
    if waiver.get("issue") != 329:
        raise ValueError("Owner waiver must reference issue #329")
    title = waiver.get("title")
    if not isinstance(title, str) or len(title.strip()) < 10:
        raise ValueError("Owner waiver needs a specific title")
    signed_date = _validate_iso_date(waiver.get("date"), "date")
    expiry = _validate_iso_date(waiver.get("expiry"), "expiry")
    if expiry <= signed_date:
        raise ValueError("Owner waiver expiry must follow its signature date")
    owner = waiver.get("owner")
    signature = waiver.get("signature")
    if not isinstance(owner, str) or len(owner.strip()) < 2 or owner.strip() != owner:
        raise ValueError("Owner waiver needs an owner")
    if not isinstance(signature, str) or len(signature.strip()) < 4:
        raise ValueError("Owner waiver needs an explicit signature")
    commit = waiver.get("commit")
    if not isinstance(commit, str) or HEX40.fullmatch(commit) is None or commit != context["head_sha"]:
        raise ValueError("Owner waiver commit differs from attempt provenance")
    for key in ("source_sha256", "sif_sha256", "wheel_sha256"):
        value = waiver.get(key)
        if not isinstance(value, str) or HEX64.fullmatch(value) is None or value != context[key]:
            raise ValueError(f"Owner waiver {key} differs from attempt provenance")
    if waiver.get("profile") != context["profile"] or waiver.get("tp") != TP:
        raise ValueError("Owner waiver profile or TP differs from reviewed attempts")
    job_ids = waiver.get("job_ids")
    expected_jobs = sorted(context["job_ids"])
    if (
        not isinstance(job_ids, list)
        or not job_ids
        or any(not isinstance(item, str) or not item for item in job_ids)
        or len(set(job_ids)) != len(job_ids)
        or sorted(job_ids) != expected_jobs
    ):
        raise ValueError("Owner waiver job IDs differ from reviewed attempts")
    workloads = waiver.get("workloads")
    if workloads != sorted(context["workloads"]):
        raise ValueError("Owner waiver workloads differ from measured cells")
    orders = waiver.get("orders")
    if orders != sorted(context["orders"]):
        raise ValueError("Owner waiver orders differ from measured orders")

    measured = {}
    for item in measured_failures:
        key = (item["order"], item["kind"], item["load"])
        measured[key] = item["ratio"]
    waiver_cells = waiver.get("failing_cells")
    if not isinstance(waiver_cells, list) or not waiver_cells:
        raise ValueError("Owner waiver must name exact failing first-token cells")
    seen = set()
    waiver_ratios = {}
    for item in waiver_cells:
        if not isinstance(item, dict) or set(item) != {"order", "kind", "load", "ratio"}:
            raise ValueError("Malformed owner-waiver failing cell")
        order, kind, load, ratio = item.get("order"), item.get("kind"), item.get("load"), item.get("ratio")
        if (
            order not in ORDERS
            or kind not in ("fixed", "natural")
            or type(load) is not int
            or type(ratio) not in (int, float)
            or not math.isfinite(ratio)
            or ratio <= FIRST_TOKEN_RATIO_LIMIT
        ):
            raise ValueError("Invalid owner-waiver failing cell")
        key = (order, kind, load)
        if key in seen:
            raise ValueError("Duplicate owner-waiver failing cell")
        seen.add(key)
        waiver_ratios[key] = float(ratio)
    if seen != set(measured):
        raise ValueError("Owner waiver failing cells do not exactly match measured failing cells")
    for key, ratio in measured.items():
        if not math.isclose(waiver_ratios[key], ratio, rel_tol=0.0, abs_tol=1e-9):
            raise ValueError("Owner waiver failing ratio differs from measured ratio")
    limits = waiver.get("limits")
    if not isinstance(limits, dict) or set(limits) != {"max_ratio", "max_cells"}:
        raise ValueError("Owner waiver needs explicit max_ratio and max_cells limits")
    max_ratio = limits.get("max_ratio")
    max_cells = limits.get("max_cells")
    if (
        type(max_ratio) not in (int, float)
        or not math.isfinite(max_ratio)
        or max_ratio < max(measured.values()) - 1e-12
        or max_ratio <= FIRST_TOKEN_RATIO_LIMIT
        or type(max_cells) is not int
        or max_cells != len(measured)
    ):
        raise ValueError("Owner waiver limits do not cover the exact failing cells")
    scope = waiver.get("scope")
    if not isinstance(scope, str) or len(scope.strip()) < 20:
        raise ValueError("Owner waiver needs an explicit limited scope")
    rollback = waiver.get("rollback")
    if (
        not isinstance(rollback, dict)
        or set(rollback) != {"trigger", "procedure"}
        or any(
            not isinstance(rollback.get(key), str) or len(rollback[key].strip()) < 8
            for key in ("trigger", "procedure")
        )
    ):
        raise ValueError("Owner waiver needs explicit rollback trigger and procedure")
    return {
        "applied": True,
        "title": title,
        "date": waiver["date"],
        "expiry": waiver["expiry"],
        "owner": owner,
        "issue": 329,
        "profile": waiver["profile"],
        "tp": TP,
        "job_ids": sorted(job_ids),
        "orders": orders,
        "workloads": workloads,
        "failing_cells": waiver_cells,
        "limits": limits,
        "scope": scope,
        "rollback": rollback,
        "waiver_sha256": digest(waiver),
    }


def _order_public(order_result, ratio_cells):
    arms = {}
    for sampler, arm in order_result["arms"].items():
        arms[sampler] = {
            "workers": arm["workers"],
            "receipts": arm["receipts"],
            "timing": arm["timing"],
            "replay": arm["replay"],
            "probe": arm["probe"],
            "draft": {
                "start_id": arm["draft"]["start_id"],
                "phases": arm["draft"]["phases"],
                "max_active_slots": arm["draft"]["max_active_slots"],
                "scheduler": arm["draft"]["scheduler"],
                "rejection_observed": arm["draft"]["rejection_observed"],
                "rollback_observed": arm["draft"]["rollback_observed"],
                "recovery_observed": arm["draft"]["recovery_observed"],
                "preemption_observed": arm["draft"]["preemption_observed"],
                "eviction_observed": arm["draft"]["eviction_observed"],
                "ranks": arm["draft"]["ranks"],
            },
            "graphs": arm["graphs"],
            "memory": arm["memory"],
            "capacity": arm["capacity"],
            "request_validation": (
                {
                    "status": arm["request_validation"]["status"],
                    "profile": arm["request_validation"]["profile"],
                    "sampler": arm["request_validation"]["sampler"],
                    "case_count": arm["request_validation"]["case_count"],
                }
                if arm["request_validation"] is not None
                else None
            ),
        }
    return {
        "order": order_result["order"],
        "seed": order_result["seed"],
        "arms": arms,
        "cells": ratio_cells,
    }


def review_paired_attempts(attempt_refs, profile_name, owner_waiver=None):
    if profile_name not in PROFILES:
        raise ValueError(f"Unsupported paired profile: {profile_name!r}")
    validate_profile(profile_name)
    failures = []
    warnings = []
    attempts = []
    orders = {}
    order_results = {}
    contexts = []
    quality_count = 0
    for index, ref in enumerate(attempt_refs):
        evidence, _ = core.resolve_evidence(ref)
        prefix = f"attempt {index}: "
        info = {"index": index}
        try:
            manifest_count = core.validate_manifest(evidence, GATE)
            manifest = read(evidence / "manifest.json")
            files = manifest.get("files")
            if not isinstance(files, dict):
                raise ValueError("Missing manifest file digests")
            missing = sorted(required_paired_root_files() - set(files))
            if missing:
                raise ValueError(f"Manifest is missing required paired evidence files: {missing[0]}")
            info["manifest_files"] = manifest_count
        except Exception as exc:
            failures.append(prefix + str(exc))
        try:
            long_gate.scan_evidence_for_token_arrays(evidence)
        except Exception as exc:
            failures.append(prefix + str(exc))
        identity = None
        identity_summary = None
        try:
            identity_path = evidence / "identity.json"
            if not identity_path.is_file() or identity_path.is_symlink():
                raise ValueError("Missing identity.json")
            identity = read(identity_path)
            identity_summary = validate_paired_identity(identity, profile_name)
            info.update(
                job_id=identity_summary["job_id"],
                hostname=identity_summary["hostname"],
                partition=identity_summary["partition"],
                head_sha=identity_summary["head_sha"],
                source_sha256=identity_summary["source_sha256"],
                sif_sha256=identity_summary["sif_sha256"],
                wheel_sha256=identity_summary["wheel_sha256"],
                checkpoint_identity=identity_summary["checkpoint"]["identity"],
                site_hash=identity_summary["site_hash"],
                bdfs=[item["bdf"] for item in identity_summary["placements"]],
                memory_entitlement=identity_summary["memory_entitlement"],
            )
        except Exception as exc:
            failures.append(prefix + str(exc))
        try:
            if identity is None:
                raise ValueError("Cannot validate events without identity.json")
            info["events"] = core.validate_events(evidence, identity.get("status"))
        except Exception as exc:
            failures.append(prefix + str(exc))
        model = identity_summary["model"] if identity_summary is not None else None
        if model is None and isinstance(identity, dict) and isinstance(identity.get("model"), str):
            model = identity["model"]
        if identity_summary is not None and model is not None:
            try:
                protocol = read(evidence / "protocol.json")
                validate_protocol_record(protocol, profile_name, model)
                info["protocol"] = {
                    "profile": profile_name,
                    "tp": TP,
                    "loads": protocol["loads"],
                    "slots": protocol["slots"],
                    "plan_cases": len(protocol["plan"]),
                    "applications_sha256": protocol.get("applications_sha256"),
                }
            except Exception as exc:
                failures.append(prefix + str(exc))
        natural_rows = []
        attempt_orders = []
        attempt_root_validation = None
        try:
            validation_path = evidence / REQUEST_VALIDATION
            if not validation_path.is_file() or validation_path.is_symlink():
                raise ValueError("Missing request-validation.json")
            attempt_root_validation = core.validate_request_validation_record(
                read(validation_path), profile_name, "probabilistic"
            )
            info["request_validation"] = {
                "status": attempt_root_validation["status"],
                "profile": attempt_root_validation["profile"],
                "sampler": attempt_root_validation["sampler"],
                "case_count": attempt_root_validation["case_count"],
            }
        except Exception as exc:
            failures.append(prefix + str(exc))
        if identity_summary is not None:
            try:
                orders_dir = evidence / "orders"
                if not orders_dir.is_dir():
                    raise ValueError("Missing orders directory")
                names = sorted(path.name for path in orders_dir.iterdir() if path.is_dir())
                if not names:
                    raise ValueError("Missing paired launch order evidence")
                probabilistic_arm_validations = []
                for order in names:
                    if order not in ORDERS:
                        raise ValueError(f"Unknown paired launch order directory {order!r}")
                    if order in orders:
                        raise ValueError(f"Duplicate launch order {order!r} across attempts")
                    result = validate_paired_order(
                        orders_dir / order, order, profile_name, model, identity_summary
                    )
                    orders[order] = result
                    order_results[order] = result
                    attempt_orders.append(order)
                    natural_rows.extend(
                        row
                        for sampler in ARMS
                        for row in result["arms"][sampler]["records"]
                        if row.get("workload") == "natural"
                    )
                    probabilistic_arm_validations.append(
                        result["arms"]["probabilistic"]["request_validation"]
                    )
                if attempt_root_validation is not None and not any(
                    attempt_root_validation == record for record in probabilistic_arm_validations
                ):
                    raise ValueError("Root request-validation.json differs from probabilistic arm evidence")
                info["orders"] = attempt_orders
            except Exception as exc:
                failures.append(prefix + str(exc))
            try:
                rollback = validate_paired_rollback(evidence / "rollback", model, identity_summary)
                info["rollback"] = rollback
            except Exception as exc:
                failures.append(prefix + str(exc))
            try:
                quality_path = evidence / "quality-review.json"
                if not quality_path.is_file() or quality_path.is_symlink():
                    raise ValueError("Missing quality-review.json")
                if not natural_rows:
                    raise ValueError("Missing natural workloads for blind quality review")
                quality = validate_quality_review(read(quality_path), natural_rows)
                info["quality"] = quality
                quality_count += len(natural_rows)
            except Exception as exc:
                failures.append(prefix + str(exc))
            contexts.append(
                {
                    "job_ids": [identity_summary["job_id"]],
                    "head_sha": identity_summary["head_sha"],
                    "source_sha256": identity_summary["source_sha256"],
                    "sif_sha256": identity_summary["sif_sha256"],
                    "wheel_sha256": identity_summary["wheel_sha256"],
                    "profile": profile_name,
                    "model": model,
                }
            )
        attempts.append(info)
    if contexts:
        for key in ("head_sha", "source_sha256", "sif_sha256", "wheel_sha256", "model"):
            if len({context[key] for context in contexts}) != 1:
                failures.append(f"Paired attempts differ in {key}")
    missing_orders = sorted(set(ORDERS) - set(orders))
    if missing_orders:
        failures.append("Missing launch order(s): " + ", ".join(missing_orders))
    ratio_cells = {}
    measured_failures = []
    for order in sorted(order_results):
        result = order_results[order]
        ratio_cells[order] = {}
        for workload, kind_cells in result["cells"].items():
            ratio_cells[order][workload] = {}
            for load_key, cell in kind_cells.items():
                ratio_cells[order][workload][load_key] = {
                    "greedy_ttft_s": cell["greedy_ttft_s"],
                    "probabilistic_ttft_s": cell["probabilistic_ttft_s"],
                    "ttft_ratio": cell["ttft_ratio"],
                    "limit": FIRST_TOKEN_RATIO_LIMIT,
                    "passed": cell["passed"],
                }
                if not cell["passed"]:
                    measured_failures.append(
                        {
                            "order": cell["order"],
                            "kind": cell["kind"],
                            "load": cell["load"],
                            "ratio": cell["ttft_ratio"],
                        }
                    )
        warnings.extend(result["warnings"])
    measured_failures.sort(key=lambda item: (item["order"], item["kind"], item["load"]))
    waiver_summary = None
    waiver_applied = False
    if owner_waiver is not None:
        try:
            waiver = read(Path(owner_waiver))
            context = {
                "job_ids": sorted({job for item in contexts for job in item["job_ids"]}),
                "head_sha": contexts[0]["head_sha"] if contexts else None,
                "source_sha256": contexts[0]["source_sha256"] if contexts else None,
                "sif_sha256": contexts[0]["sif_sha256"] if contexts else None,
                "wheel_sha256": contexts[0]["wheel_sha256"] if contexts else None,
                "profile": profile_name,
                "model": contexts[0]["model"] if contexts else None,
                "workloads": sorted({"fixed", "natural"}),
                "orders": sorted(orders),
            }
            if failures:
                raise ValueError("Owner waiver cannot cure non-first-token or evidence failures")
            waiver_summary = validate_owner_waiver(waiver, context, measured_failures)
            waiver_applied = True
        except Exception as exc:
            failures.append("Owner waiver invalid: " + str(exc))
    if measured_failures and not waiver_applied:
        for item in measured_failures:
            failures.append(
                f"First-token gate failed for {item['order']}/{item['kind']}/c{item['load']}: "
                f"ratio {item['ratio']:.6f} > {FIRST_TOKEN_RATIO_LIMIT}"
            )
    passed = not failures
    if passed and measured_failures and waiver_applied:
        action = "qualified-under-owner-waiver"
    elif passed:
        action = "qualify-probabilistic-tp2"
    else:
        action = "reject"
    public_orders = {}
    for order in sorted(order_results):
        public_orders[order] = _order_public(order_results[order], ratio_cells[order])
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE,
        "profile": profile_name,
        "tp": TP,
        "status": "pass" if passed else "fail",
        "action": action,
        "qualified": bool(passed),
        "qualified_under_owner_waiver": bool(passed and waiver_applied and measured_failures),
        "default_change_eligible": False,
        "first_token_gate": {
            "limit": FIRST_TOKEN_RATIO_LIMIT,
            "passed": not measured_failures,
            "waived": bool(waiver_applied and measured_failures),
            "failing_cells": measured_failures,
            "cells": ratio_cells,
        },
        "owner_waiver": waiver_summary,
        "summary": {
            "attempts": attempts,
            "orders": public_orders,
            "quality_cases": quality_count,
        },
        "warnings": sorted(set(warnings)),
        "failures": failures,
        "non_results": list(NON_RESULTS),
    }


def review_paired_attempt(attempt, profile_name, owner_waiver=None):
    return review_paired_attempts([attempt], profile_name, owner_waiver=owner_waiver)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="Run one MI210 TP2 paired probabilistic qualification attempt")
    run_parser.add_argument("--profile", choices=PROFILES, required=True)
    run_parser.add_argument("--order", choices=("ab", "ba", "both"), default="ab")
    run_parser.add_argument("--model", type=Path, required=True)
    run_parser.add_argument("--applications", type=Path)
    run_parser.add_argument("--output", type=Path, required=True)
    review_parser = sub.add_parser(
        "review", help="Review paired probabilistic TP2 attempts offline without torch or vLLM"
    )
    review_parser.add_argument("--profile", choices=PROFILES, required=True)
    review_parser.add_argument("--attempt", type=Path, action="append", required=True)
    review_parser.add_argument("--owner-waiver", type=Path)
    review_parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command == "run":
        return run_paired_qualification(
            args.profile, args.order, str(args.model), args.output, applications=args.applications
        )
    result = review_paired_attempts(args.attempt, args.profile, owner_waiver=args.owner_waiver)
    target = args.output
    if target is None and len(args.attempt) == 1:
        _, attempt_root = core.resolve_evidence(args.attempt[0])
        target = attempt_root / "review.json"
    return core._emit(result, target)


if __name__ == "__main__":
    sys.exit(main())
