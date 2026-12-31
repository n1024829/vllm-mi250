"""Fail-closed MI210 TP2 256K shared-profile long-context runner and reviewer.

This module is import-light: ``--help`` and review never import torch, vLLM or
transformers. ``run`` lazily imports torch only while collecting device identity
and validating runtime pins. No device result is claimed by the offline
contracts, CPU tests or a review alone; device qualification remains #329/#330.

The only supported case is the explicit ``256k-shared`` profile on one
exclusive MI210 node with two GPUs (TP2), using greedy or probabilistic
sampling. The run contract is built exclusively with
``mini_long.serve_command``/``mini_long.serve_env``: slots 2, batch 4096,
shared scheduler, prefix retention 16384, replay boundary 262144, BF16 KV,
decode FULL capture request sizes [1, 2], GPU memory utilization 0.92 and the
per-rank evidence directory. Benchmark, diagnostic, fusion and profile
overrides fail closed.

The protocol records a cold producer at 262656 tokens (262144 input + 512
suffix) with TTFT SLO <= 180s and cached_tokens=0, a warm reader branching at
262144 with a 32-token suffix and exact TP2-aligned cached_tokens=262144, a
second branch, a one-block edit at 262112 (cached_tokens=262112), a streamed
cancellation followed by a clean recovery request, an honest natural-stop
case, bounded retrieval/quality checks with nested planted/foreign codes, and
an explicit post-long rollback to a fresh default 4K TP2 target-only path.
Evidence contains compact recipes/digests/counts/timing only: prompt/output
token arrays and local PII paths are rejected recursively.

The dedicated batch wrapper is ``scripts/mini-mi210-tp2-long.sh``:
  bash scripts/mini-mi210-tp2-long.sh 256k-shared <sampler> 2
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from functools import lru_cache
from pathlib import Path

from scripts import mini_mi210_tp2 as core
from vllm_cdna2.io import append, digest, read, rows, save, save_rows, sha
from vllm_cdna2.models.inkling2_mini import draft_evidence, mini_long, mini_profiles
from vllm_cdna2.models.inkling2_mini import dspark_observe as obs

SCHEMA_VERSION = core.SCHEMA_VERSION
GATE = "mi210-tp2-256k-shared"
KIND = "long-256k-shared"
PROFILE_NAME = "256k-shared"
TP = 2
TP_SIZES = (TP,)
SAMPLERS = mini_long.SAMPLERS
PARTITION = core.PARTITION
CAP_LENGTH = 32
PRODUCER_SEED = 20261226
SEED = 7
REQUEST_TIMEOUT_SECONDS = 1800.0
STARTUP_TIMEOUT_SECONDS = 900.0
GRAPH_DRAIN_SECONDS = 12.0
SLO_TTFT_SECONDS = 180.0
EXPECTED_CACHED_READER = 262144
EDIT_POSITION = 262144 - 32
NATURAL_STOP_CAP = 64
NATURAL_STOP_LENGTH = 1024
CANCEL_ABORT_TOKENS = 2
QUALITY_CAP = 16
QUALITY_MAX_ATTEMPTS = 2
QUALITY_SEED_BASE = 777
CANCEL_ERROR = "aborted-by-client"
KV_COUNTS = dict(full=8, local=40, draft=3, conv=48)
PAGE_BYTES = 64 * 1024
HEX64 = re.compile(r"^[0-9a-f]{64}$")
LOCAL_PATH_RE = re.compile(r"(?:/home/|/Users/|[A-Za-z]:\\\\Users\\\\)")
CODE_RE = re.compile(r"MINI-[A-Z0-9]+(?:-[A-Z0-9]+)*")

QUALITY_SPECS = {
    "retrieval": {
        "role": "retrieval",
        "expected_code": "MINI-256K-7F3A",
        "foreign_codes": ("MINI-256K-0B1E", "MINI-256K-DEC0Y"),
        "seed": PRODUCER_SEED + 11,
    },
    "quality": {
        "role": "quality",
        "expected_code": "MINI-QUAL-4B2C",
        "foreign_codes": ("MINI-QUAL-9A9A", "MINI-QUAL-DEAD"),
        "seed": PRODUCER_SEED + 12,
    },
}

REQUEST_RECORD_KEYS = frozenset(
    {
        "recipe",
        "prompt_tokens",
        "prompt_sha256",
        "cap",
        "completion_tokens",
        "finish_reason",
        "status",
        "timings",
        "case",
        "role",
        "phase",
        "cached_tokens",
        "expected_cached_tokens",
        "draft_replay_boundary",
        "error",
        "http_status",
        "temperature",
        "seed",
        "ignore_eos",
        "stream",
        "output_sha256",
    }
)
TIMING_KEYS = frozenset({"start", "first", "last", "end", "ttft_s", "decode_s", "elapsed_s", "decode_tps"})
QUALITY_ROW_KEYS = frozenset(
    {
        "case",
        "attempt",
        "seed",
        "temperature",
        "recipe",
        "prompt_tokens",
        "prompt_sha256",
        "cap",
        "completion_tokens",
        "finish_reason",
        "status",
        "timings",
        "output_sha256",
        "answer_text",
        "answer_sha256",
        "extracted_code",
        "expected_code",
        "foreign_codes_found",
        "passed",
        "error",
        "http_status",
        "ignore_eos",
        "stream",
    }
)
ABORT_EVENTS = ("start", "first-token", "abort", "health", "stale-slots", "recovery")
ABORT_EVENT_KEYS = {
    "start": frozenset({"event", "case", "prompt_sha256", "cap", "seed", "temperature"}),
    "first-token": frozenset({"event", "completion_tokens"}),
    "abort": frozenset({"event", "case", "tokens_received", "method"}),
    "health": frozenset({"event", "http_status", "ok"}),
    "stale-slots": frozenset({"event", "active_slots"}),
    "recovery": frozenset({"event", "case", "prompt_sha256", "status", "output_sha256", "http_status"}),
}
NON_RESULTS = [
    "Offline review checks recorded evidence only; no capacity, throughput or long-context "
    "device qualification beyond this attempt is implied.",
    "Candidate long-context profiles remain unqualified serving candidates; no serving default "
    "or configs/ change is established by this attempt.",
    "Device qualification/tuning belongs to #329/#330 and production config/docs to #331; "
    "TP4, TP8, 512K, 1M, DP2 and MI250 claims are out of scope.",
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def assert_no_token_arrays(value, path="evidence"):
    return core.assert_no_token_arrays(value, path)


def assert_no_local_paths(value, path="evidence"):
    if isinstance(value, dict):
        for key, item in value.items():
            if str(key) in ("VLLM_CDNA2_EVIDENCE_DIR", "evidence_dir"):
                continue
            assert_no_local_paths(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            assert_no_local_paths(item, f"{path}[{index}]")
    elif isinstance(value, str):
        if LOCAL_PATH_RE.search(value):
            raise ValueError(f"Local path or PII in evidence: {path}")
    return True


def assert_clean_evidence_value(value, path="evidence"):
    assert_no_token_arrays(value, path)
    assert_no_local_paths(value, path)
    return True


def scan_evidence_for_token_arrays(evidence_dir):
    evidence_dir = Path(evidence_dir)
    for path in sorted(evidence_dir.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        if path.suffix not in (".json", ".jsonl"):
            continue
        relative = path.relative_to(evidence_dir).as_posix()
        if path.suffix == ".json":
            assert_clean_evidence_value(read(path), relative)
        else:
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    assert_clean_evidence_value(json.loads(line), relative)
    return True


def validate_selection(profile_name, sampler, tp):
    if not isinstance(sampler, str) or sampler not in SAMPLERS:
        raise ValueError(f"Unknown Mini DSpark sampler: {sampler!r}")
    if type(tp) is not int or tp != TP:
        raise ValueError("Expected TP2")
    if profile_name != PROFILE_NAME:
        raise ValueError("Expected the explicit 256k-shared profile")
    profile = mini_profiles.profile(profile_name)
    if (
        profile.name != PROFILE_NAME
        or profile.max_model_len != 262928
        or profile.input_tokens != 262144
        or profile.suffix_tokens != 512
        or profile.reply_tokens != 256
        or profile.in_flight_tokens != 16
        or profile.slots_for(TP) != 2
        or profile.batch_tokens != 4096
        or profile.prefix_caching is not True
        or profile.retention_interval != 16384
        or profile.replay_boundary != 262144
        or profile.scheduler_cls != mini_profiles.SHARED_SCHEDULER
        or mini_long.memory_utilization(profile) != 0.92
        or mini_long.capture_request_sizes(profile, TP) != [1, 2]
    ):
        raise ValueError("256k-shared TP2 profile geometry differs from the pinned contract")
    command = mini_long.serve_command(profile.name, TP, sampler, 24000)
    require("--max-num-seqs" in command and "--speculative-config" in command, "Malformed serve contract")
    return profile


def cache_hit_alignment(tp=TP):
    layout = mini_long.kv_layout_geometry(tp)
    return math.lcm(mini_long.BLOCK_SIZE, layout["full"]["block_tokens"])


def expected_reader_cached(profile, tp=TP):
    if not isinstance(profile, mini_profiles.MiniDSparkProfile):
        profile = mini_profiles.profile(profile)
    alignment = cache_hit_alignment(tp)
    return (profile.input_tokens // alignment) * alignment


def expected_edit_cached(tp=TP):
    alignment = cache_hit_alignment(tp)
    return (EDIT_POSITION // alignment) * alignment


def is_shared_profile(profile):
    if not isinstance(profile, mini_profiles.MiniDSparkProfile):
        profile = mini_profiles.profile(profile)
    return profile.name == PROFILE_NAME and profile.replay_boundary == 262144


def slo_seconds(profile):
    if not isinstance(profile, mini_profiles.MiniDSparkProfile):
        profile = mini_profiles.profile(profile)
    if profile.max_model_len != 262928:
        raise ValueError(f"Missing cold-prefill SLO for {profile.name}")
    return SLO_TTFT_SECONDS


@lru_cache(maxsize=512)
def _cached_recipe_summary(recipe):
    return json.dumps(mini_long.recipe_summary(recipe), sort_keys=True)


def recipe_summary(recipe):
    return json.loads(_cached_recipe_summary(recipe))


@lru_cache(maxsize=512)
def recipe_digest(recipe):
    return mini_long.recipe_digest(recipe)


def request_summary(
    recipe, *, cap, start, first, last, end, output_tokens, finish_reason=None, status="complete"
):
    if not isinstance(recipe, mini_long.PromptRecipe):
        raise ValueError("Expected a PromptRecipe")
    if type(cap) is not int or cap < 1:
        raise ValueError("Invalid cap")
    if type(output_tokens) is not int or not 0 <= output_tokens <= cap:
        raise ValueError("Invalid output_tokens")
    for name, value in (("start", start), ("first", first), ("last", last), ("end", end)):
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid {name}")
    if not start <= first <= last <= end:
        raise ValueError("Invalid request timings")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise ValueError("Invalid finish reason")
    if not isinstance(status, str) or not status:
        raise ValueError("Invalid request status")
    decode_seconds = last - first
    return {
        "recipe": recipe.summary(),
        "prompt_tokens": recipe.length,
        "prompt_sha256": recipe_digest(recipe),
        "cap": cap,
        "completion_tokens": output_tokens,
        "finish_reason": finish_reason,
        "status": status,
        "timings": {
            "start": start,
            "first": first,
            "last": last,
            "end": end,
            "ttft_s": first - start,
            "decode_s": decode_seconds,
            "elapsed_s": end - start,
            "decode_tps": (
                (output_tokens - 1) / decode_seconds if output_tokens > 1 and decode_seconds > 0 else None
            ),
        },
    }


def producer_recipe(profile):
    return mini_long.PromptRecipe(seed=PRODUCER_SEED, length=profile.input_tokens + profile.suffix_tokens)


def reader_recipe(profile):
    return mini_long.PromptRecipe(
        seed=PRODUCER_SEED,
        length=profile.input_tokens + mini_long.READER_SUFFIX_TOKENS,
        markers=((profile.replay_boundary, 0),),
    )


def branch_recipe(profile):
    return mini_long.PromptRecipe(
        seed=PRODUCER_SEED,
        length=profile.input_tokens + mini_long.READER_SUFFIX_TOKENS,
        markers=((profile.replay_boundary, 1),),
    )


def edit_recipe(profile):
    return mini_long.PromptRecipe(
        seed=PRODUCER_SEED,
        length=profile.input_tokens + mini_long.READER_SUFFIX_TOKENS,
        markers=((EDIT_POSITION, 1), (profile.replay_boundary, 0)),
    )


def cancel_recipe(profile):
    return mini_long.PromptRecipe(
        seed=PRODUCER_SEED,
        length=profile.input_tokens + mini_long.READER_SUFFIX_TOKENS,
        markers=((profile.replay_boundary, 2),),
    )


def recovery_recipe(profile):
    return mini_long.PromptRecipe(
        seed=PRODUCER_SEED,
        length=profile.input_tokens + mini_long.READER_SUFFIX_TOKENS,
        markers=((profile.replay_boundary, 3),),
    )


def natural_stop_recipe(profile):
    return mini_long.PromptRecipe(seed=PRODUCER_SEED + 1, length=NATURAL_STOP_LENGTH)


def _code_markers(code, base):
    return tuple(sorted((base + index, 1000 + ord(char)) for index, char in enumerate(code)))


def quality_recipe(profile, case):
    if case == "retrieval":
        code = QUALITY_SPECS[case]["expected_code"]
        return mini_long.PromptRecipe(
            seed=QUALITY_SPECS[case]["seed"],
            length=profile.input_tokens + profile.suffix_tokens,
            markers=_code_markers(code, profile.input_tokens + 8),
        )
    if case == "quality":
        code = QUALITY_SPECS[case]["expected_code"]
        return mini_long.PromptRecipe(
            seed=QUALITY_SPECS[case]["seed"],
            length=profile.input_tokens + mini_long.READER_SUFFIX_TOKENS,
            markers=_code_markers(code, profile.input_tokens + 2),
        )
    raise ValueError(f"Unknown quality case: {case!r}")


def quality_entries(profile):
    entries = []
    for case, spec in QUALITY_SPECS.items():
        entries.append(
            {
                "case": case,
                "role": spec["role"],
                "recipe": quality_recipe(profile, case),
                "cap": QUALITY_CAP,
                "ignore_eos": False,
                "stream": True,
                "expected_code": spec["expected_code"],
                "foreign_codes": tuple(spec["foreign_codes"]),
                "seed_base": QUALITY_SEED_BASE,
                "max_attempts": QUALITY_MAX_ATTEMPTS,
            }
        )
    return entries


def quality_plan_public():
    return [
        {
            "case": entry["case"],
            "role": entry["role"],
            "recipe": recipe_summary(entry["recipe"]),
            "prompt_tokens": entry["recipe"].length,
            "prompt_sha256": recipe_digest(entry["recipe"]),
            "cap": entry["cap"],
            "ignore_eos": entry["ignore_eos"],
            "stream": entry["stream"],
            "expected_code": entry["expected_code"],
            "foreign_codes": list(entry["foreign_codes"]),
            "seed_base": entry["seed_base"],
            "max_attempts": entry["max_attempts"],
        }
        for entry in quality_entries(mini_profiles.profile(PROFILE_NAME))
    ]


def plan_entries(profile, tp=TP):
    if type(tp) is not int or tp != TP:
        raise ValueError("Expected TP2")
    entries = [
        {
            "case": "cold-producer",
            "role": "producer",
            "phase": "measured-0",
            "recipe": producer_recipe(profile),
            "cap": CAP_LENGTH,
            "ignore_eos": True,
            "stream": True,
            "expected_cached_tokens": 0,
            "draft_replay_boundary": None,
            "concurrency": 1,
        },
        {
            "case": "warm-reader",
            "role": "reader",
            "phase": "measured-1",
            "recipe": reader_recipe(profile),
            "cap": CAP_LENGTH,
            "ignore_eos": True,
            "stream": True,
            "expected_cached_tokens": expected_reader_cached(profile),
            "draft_replay_boundary": profile.replay_boundary,
            "concurrency": 1,
        },
        {
            "case": "branch-reader",
            "role": "branch",
            "phase": "measured-2",
            "recipe": branch_recipe(profile),
            "cap": CAP_LENGTH,
            "ignore_eos": True,
            "stream": True,
            "expected_cached_tokens": expected_reader_cached(profile),
            "draft_replay_boundary": profile.replay_boundary,
            "concurrency": 2,
        },
        {
            "case": "edit-reader",
            "role": "edit",
            "phase": "measured-2",
            "recipe": edit_recipe(profile),
            "cap": CAP_LENGTH,
            "ignore_eos": True,
            "stream": True,
            "expected_cached_tokens": expected_edit_cached(),
            "draft_replay_boundary": profile.replay_boundary,
            "concurrency": 2,
        },
        {
            "case": "cancel-stream",
            "role": "cancellation",
            "phase": "measured-3",
            "recipe": cancel_recipe(profile),
            "cap": CAP_LENGTH,
            "ignore_eos": True,
            "stream": True,
            "expected_cached_tokens": None,
            "draft_replay_boundary": profile.replay_boundary,
            "concurrency": 1,
            "abort_after_tokens": CANCEL_ABORT_TOKENS,
        },
        {
            "case": "cancel-recovery",
            "role": "recovery",
            "phase": "measured-4",
            "recipe": recovery_recipe(profile),
            "cap": CAP_LENGTH,
            "ignore_eos": True,
            "stream": True,
            "expected_cached_tokens": expected_reader_cached(profile),
            "draft_replay_boundary": profile.replay_boundary,
            "concurrency": 1,
        },
        {
            "case": "natural-stop",
            "role": "natural-stop",
            "phase": "measured-5",
            "recipe": natural_stop_recipe(profile),
            "cap": NATURAL_STOP_CAP,
            "ignore_eos": False,
            "stream": True,
            "expected_cached_tokens": None,
            "draft_replay_boundary": None,
            "concurrency": 1,
        },
    ]
    for entry in entries:
        role = (
            "producer"
            if entry["role"] == "producer"
            else "reader"
            if entry["role"]
            in (
                "reader",
                "branch",
                "edit",
                "cancellation",
                "recovery",
            )
            else None
        )
        geometry = mini_long.validate_request_geometry(
            profile.name,
            prompt_tokens=entry["recipe"].length,
            reply_tokens=entry["cap"],
            role=role,
        )
        require(geometry["profile"] == profile.name, "Request geometry profile mismatch")
    require(entries[0]["recipe"].length == 262656, "Producer prompt geometry mismatch")
    require(entries[1]["recipe"].length == 262176, "Reader prompt geometry mismatch")
    require(entries[1]["expected_cached_tokens"] == EXPECTED_CACHED_READER, "Reader cache alignment mismatch")
    require(entries[3]["expected_cached_tokens"] == EDIT_POSITION, "Edit cache alignment mismatch")
    return entries


def planned_phases(entries=None):
    if entries is None:
        entries = plan_entries(mini_profiles.profile(PROFILE_NAME))
    elif isinstance(entries, mini_profiles.MiniDSparkProfile):
        entries = plan_entries(entries)
    elif isinstance(entries, int):
        if entries != TP:
            raise ValueError("Expected TP2")
        entries = plan_entries(mini_profiles.profile(PROFILE_NAME))
    phases = []
    for entry in entries:
        if not phases or phases[-1] != entry["phase"]:
            if entry["phase"] in phases:
                raise ValueError("Interleaved protocol phases")
            phases.append(entry["phase"])
    return phases


def phase_entries(entries=None):
    if entries is None:
        entries = plan_entries(mini_profiles.profile(PROFILE_NAME))
    elif isinstance(entries, mini_profiles.MiniDSparkProfile):
        entries = plan_entries(entries)
    grouped = {}
    for entry in entries:
        grouped.setdefault(entry["phase"], []).append(entry)
    return grouped


def entry_temperature(sampler):
    if sampler not in SAMPLERS:
        raise ValueError(f"Unknown Mini DSpark sampler: {sampler!r}")
    return 0.0 if sampler == "greedy" else 1.0


def plan_public(sampler):
    temperature = entry_temperature(sampler)
    entries = plan_entries(mini_profiles.profile(PROFILE_NAME))
    public = []
    for entry in entries:
        item = {
            "case": entry["case"],
            "role": entry["role"],
            "phase": entry["phase"],
            "concurrency": entry["concurrency"],
            "recipe": recipe_summary(entry["recipe"]),
            "prompt_tokens": entry["recipe"].length,
            "prompt_sha256": recipe_digest(entry["recipe"]),
            "cap": entry["cap"],
            "temperature": temperature,
            "seed": SEED,
            "ignore_eos": entry["ignore_eos"],
            "stream": entry["stream"],
            "expected_cached_tokens": entry["expected_cached_tokens"],
            "draft_replay_boundary": entry["draft_replay_boundary"],
        }
        if "abort_after_tokens" in entry:
            item["abort_after_tokens"] = entry["abort_after_tokens"]
        public.append(item)
    return public


def build_protocol_record(profile, sampler, model):
    validate_selection(profile.name, sampler, TP)
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE,
        "kind": KIND,
        "profile": profile.name,
        "tp": TP,
        "sampler": sampler,
        "model": model,
        "slo_ttft_s": SLO_TTFT_SECONDS,
        "request_seed": SEED,
        "producer_seed": PRODUCER_SEED,
        "natural_stop_cap": NATURAL_STOP_CAP,
        "quality_max_attempts": QUALITY_MAX_ATTEMPTS,
        "plan": plan_public(sampler),
        "quality": quality_plan_public(),
    }


def extract_cached_tokens(usage):
    if not isinstance(usage, dict):
        return None
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        value = details.get("cached_tokens")
        if type(value) is int and value >= 0:
            return value
    value = usage.get("cached_tokens")
    if type(value) is int and value >= 0:
        return value
    return None


def build_request_row(entry, raw, sampler, phase=None):
    summary = request_summary(
        entry["recipe"],
        cap=entry["cap"],
        start=raw["start"],
        first=raw["first"],
        last=raw["last"],
        end=raw["end"],
        output_tokens=raw["completion_tokens"],
        finish_reason=raw["finish_reason"],
        status=raw["status"],
    )
    row = dict(summary)
    row.update(
        case=entry["case"],
        role=entry["role"],
        phase=entry["phase"] if phase is None else phase,
        cached_tokens=raw.get("cached_tokens"),
        expected_cached_tokens=entry["expected_cached_tokens"],
        draft_replay_boundary=entry["draft_replay_boundary"],
        error=raw.get("error"),
        http_status=raw.get("http_status"),
        temperature=entry_temperature(sampler),
        seed=raw.get("seed", SEED),
        ignore_eos=entry["ignore_eos"],
        stream=entry["stream"],
        output_sha256=digest(raw.get("output_token_ids", [])),
    )
    assert_clean_evidence_value(row, f"request:{entry['case']}")
    return row


def validate_request_row(row, entry, sampler):
    if not isinstance(row, dict):
        raise ValueError("Malformed long request record")
    assert_clean_evidence_value(row, f"request:{entry['case']}")
    if set(row) != REQUEST_RECORD_KEYS:
        missing = sorted(REQUEST_RECORD_KEYS - set(row))
        extra = sorted(set(row) - REQUEST_RECORD_KEYS)
        raise ValueError(f"Long request schema mismatch: missing={missing}, extra={extra}")
    if (
        row.get("case") != entry["case"]
        or row.get("role") != entry["role"]
        or row.get("phase") != entry["phase"]
    ):
        raise ValueError(f"Unexpected long request identity for {entry['case']}")
    if (
        row.get("recipe") != entry["recipe"].summary()
        or row.get("prompt_tokens") != entry["recipe"].length
        or row.get("prompt_sha256") != recipe_digest(entry["recipe"])
        or row.get("cap") != entry["cap"]
        or row.get("expected_cached_tokens") != entry["expected_cached_tokens"]
        or row.get("draft_replay_boundary") != entry["draft_replay_boundary"]
    ):
        raise ValueError(f"Long request recipe or geometry mismatch for {entry['case']}")
    if type(row.get("output_sha256")) is not str or HEX64.fullmatch(row["output_sha256"]) is None:
        raise ValueError(f"Missing or malformed output digest for {entry['case']}")
    cached = row.get("cached_tokens")
    if cached is not None and (type(cached) is not int or cached < 0 or cached > row["prompt_tokens"]):
        raise ValueError(f"Invalid cached_tokens evidence for {entry['case']}")
    error = row.get("error")
    if error is not None and (not isinstance(error, str) or not error.strip()):
        raise ValueError(f"Invalid request error field for {entry['case']}")
    http_status = row.get("http_status")
    if http_status is not None and (type(http_status) is not int or not 100 <= http_status <= 599):
        raise ValueError(f"Invalid request HTTP status for {entry['case']}")
    temperature = entry_temperature(sampler)
    if type(row.get("temperature")) is bool or row.get("temperature") != temperature:
        raise ValueError(f"Unexpected request temperature for {entry['case']}")
    if (
        type(row.get("seed")) is not int
        or row.get("seed") != SEED
        or row.get("ignore_eos") is not entry["ignore_eos"]
        or row.get("stream") is not entry["stream"]
    ):
        raise ValueError(f"Unexpected request sampling controls for {entry['case']}")
    timings = row.get("timings")
    if not isinstance(timings, dict) or set(timings) != TIMING_KEYS:
        raise ValueError(f"Malformed request timings for {entry['case']}")
    for key in ("start", "first", "last", "end"):
        value = timings.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid request timing")
    recomputed = request_summary(
        entry["recipe"],
        cap=entry["cap"],
        start=timings["start"],
        first=timings["first"],
        last=timings["last"],
        end=timings["end"],
        output_tokens=row["completion_tokens"],
        finish_reason=row["finish_reason"],
        status=row["status"],
    )
    for key in (
        "recipe",
        "prompt_tokens",
        "prompt_sha256",
        "cap",
        "completion_tokens",
        "finish_reason",
        "status",
        "timings",
    ):
        if row.get(key) != recomputed.get(key):
            raise ValueError(f"Long request summary mismatch for {entry['case']}: {key}")
    return row


def completion_summary(records, sampler, profile=None, tp=TP):
    if type(tp) is not int or tp != TP:
        raise ValueError("Expected TP2")
    if isinstance(sampler, mini_profiles.MiniDSparkProfile) or sampler == PROFILE_NAME:
        parked_profile = sampler
        parked_sampler = profile
        profile = (
            mini_profiles.profile(PROFILE_NAME)
            if not isinstance(parked_profile, mini_profiles.MiniDSparkProfile)
            else parked_profile
        )
        sampler = parked_sampler
    profile = mini_profiles.profile(PROFILE_NAME) if profile is None else profile
    if not isinstance(profile, mini_profiles.MiniDSparkProfile):
        profile = mini_profiles.profile(profile)
    entries = plan_entries(profile)
    if not isinstance(records, list) or len(records) != len(entries):
        raise ValueError("Unexpected long request plan length")
    for row, entry in zip(records, entries, strict=True):
        validate_request_row(row, entry, sampler)
    failures = []
    by_case = {}
    for row, entry in zip(records, entries, strict=True):
        by_case[entry["case"]] = (row, entry)

    def fixed_complete(row, reuse):
        return (
            row["status"] == "complete"
            and row["finish_reason"] == "length"
            and row["completion_tokens"] == row["cap"]
            and row["error"] is None
            and row["http_status"] == 200
        )

    producer, _ = by_case["cold-producer"]
    if not fixed_complete(producer, ""):
        failures.append("Cold producer request did not complete with the fixed 32-token cap")
    if producer["cached_tokens"] != 0:
        failures.append(f"Cold producer cached_tokens {producer['cached_tokens']!r} != expected 0")
    ttft = producer["timings"]["ttft_s"]
    slo_passed = ttft <= SLO_TTFT_SECONDS
    if not slo_passed:
        failures.append(f"Cold prefill TTFT {ttft:.3f}s exceeds {profile.name} SLO {SLO_TTFT_SECONDS:.1f}s")
    cold_prefill = {
        "case": "cold-producer",
        "ttft_s": ttft,
        "limit_s": SLO_TTFT_SECONDS,
        "passed": slo_passed,
    }

    reader, _ = by_case["warm-reader"]
    if not fixed_complete(reader, ""):
        failures.append("Warm reader request did not complete with the fixed 32-token cap")
    alignment = cache_hit_alignment(TP)
    expected_reader = expected_reader_cached(profile, TP)
    observed_reader = reader["cached_tokens"]
    reader_exact = observed_reader == expected_reader
    if not reader_exact:
        failures.append(
            f"Warm reader cached_tokens {observed_reader!r} != expected {expected_reader} "
            f"(alignment {alignment})"
        )
    shared_prefix = {
        "case": "warm-reader",
        "prompt_tokens": reader["prompt_tokens"],
        "alignment": alignment,
        "expected_cached_tokens": expected_reader,
        "observed_cached_tokens": observed_reader,
        "exact": reader_exact,
        "draft_replay_boundary": profile.replay_boundary,
    }

    branch, branch_entry = by_case["branch-reader"]
    edit, edit_entry = by_case["edit-reader"]
    branch_edit = {}
    for name, row, entry in (
        ("branch", branch, branch_entry),
        ("edit", edit, edit_entry),
    ):
        if not fixed_complete(row, ""):
            failures.append(f"{entry['case']} request did not complete with the fixed 32-token cap")
        expected = entry["expected_cached_tokens"]
        observed = row["cached_tokens"]
        exact = observed == expected
        if not exact:
            failures.append(
                f"{entry['case']} cached_tokens {observed!r} != expected {expected} (alignment {alignment})"
            )
        branch_edit[name] = {
            "case": entry["case"],
            "phase": entry["phase"],
            "recipe": row["recipe"],
            "prompt_sha256": row["prompt_sha256"],
            "expected_cached_tokens": expected,
            "observed_cached_tokens": observed,
            "exact": exact,
            "draft_replay_boundary": entry["draft_replay_boundary"],
            "output_sha256": row["output_sha256"],
        }

    cancel, cancel_entry = by_case["cancel-stream"]
    cancelled_ok = (
        cancel["status"] == "cancelled"
        and cancel["finish_reason"] is None
        and cancel["error"] == CANCEL_ERROR
        and cancel["http_status"] == 200
        and 1 <= cancel["completion_tokens"] < cancel["cap"]
    )
    if not cancelled_ok:
        failures.append("Cancelled streamed request evidence is incomplete or not cancelled")

    recovery, recovery_entry = by_case["cancel-recovery"]
    if not fixed_complete(recovery, ""):
        failures.append("Cancellation recovery request did not complete with the fixed 32-token cap")
    expected_cached = expected_reader_cached(profile)
    if recovery["cached_tokens"] != expected_cached:
        failures.append(f"Recovery cached_tokens {recovery['cached_tokens']!r} != expected {expected_cached}")

    natural, natural_entry = by_case["natural-stop"]
    natural_ok = False
    if natural["status"] == "complete" and natural["error"] is None and natural["http_status"] == 200:
        if natural["finish_reason"] == "length":
            natural_ok = natural["completion_tokens"] == natural["cap"]
        elif natural["finish_reason"] == "stop":
            natural_ok = 0 <= natural["completion_tokens"] <= natural["cap"]
    if not natural_ok:
        failures.append("Natural-stop request finish reason or token count is inconsistent")
    natural_stop = {
        "case": "natural-stop",
        "status": natural["status"],
        "finish_reason": natural["finish_reason"],
        "completion_tokens": natural["completion_tokens"],
        "cap": natural["cap"],
        "honest": natural_ok,
    }

    cases = {}
    for row, entry in zip(records, entries, strict=True):
        cases[entry["case"]] = {
            "role": entry["role"],
            "phase": entry["phase"],
            "status": row["status"],
            "prompt_tokens": row["prompt_tokens"],
            "prompt_sha256": row["prompt_sha256"],
            "cap": row["cap"],
            "completion_tokens": row["completion_tokens"],
            "finish_reason": row["finish_reason"],
            "cached_tokens": row["cached_tokens"],
            "expected_cached_tokens": row["expected_cached_tokens"],
            "error": row["error"],
            "http_status": row["http_status"],
            "output_sha256": row["output_sha256"],
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile.name,
        "sampler": sampler,
        "tp": TP,
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "cases": cases,
        "cold_prefill": cold_prefill,
        "shared_prefix": shared_prefix,
        "branch_edit": branch_edit,
        "cancellation_request": {
            "case": cancel_entry["case"],
            "status": cancel["status"],
            "tokens_received": cancel["completion_tokens"],
            "cap": cancel["cap"],
            "error": cancel["error"],
            "cancelled": cancelled_ok,
        },
        "recovery": {
            "case": recovery_entry["case"],
            "status": recovery["status"],
            "expected_cached_tokens": expected_cached,
            "observed_cached_tokens": recovery["cached_tokens"],
            "exact": recovery["cached_tokens"] == expected_cached,
        },
        "natural_stop": natural_stop,
        "over_limit": None,
        "replay_boundary": profile.replay_boundary,
    }


# ---------------------------------------------------------------------------
# Server contract, identity, manifests and per-rank engine evidence.


def validate_long_server_evidence(evidence_dir, profile, sampler, model):
    evidence_dir = Path(evidence_dir)
    command_path = evidence_dir / "server-command.json"
    config_path = evidence_dir / "server-config.json"
    startup_path = evidence_dir / "startup.json"
    for path in (command_path, config_path, startup_path):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing {path.name}")
    command = read(command_path)
    assert_clean_evidence_value(command, "server-command.json")
    if not isinstance(command, list) or not command or any(not isinstance(part, str) for part in command):
        raise ValueError("Malformed server command")
    recorded = read(config_path)
    assert_clean_evidence_value(recorded, "server-config.json")
    if not isinstance(recorded, dict):
        raise ValueError("Malformed server-config.json")
    env_record = recorded.get("env")
    if not isinstance(env_record, dict) or set(env_record) != set(mini_long.SELECTED_ENV_KEYS):
        raise ValueError("Server config environment selection mismatch")
    if any(not isinstance(env_record[key], str) for key in mini_long.SELECTED_ENV_KEYS):
        raise ValueError("Malformed server config environment selection")
    evidence_value = env_record.get("VLLM_CDNA2_EVIDENCE_DIR")
    if not isinstance(evidence_value, str) or not evidence_value.strip():
        raise ValueError("Server evidence directory is not set")
    if env_record.get(mini_long.PROFILE_ENV) != profile.name:
        raise ValueError("Server profile environment mismatch")
    expected = mini_long.validate_serve_contract(
        command,
        dict(env_record),
        profile_name=profile.name,
        tp=TP,
        sampler=sampler,
        model=model,
        evidence_dir=evidence_value,
    )
    if recorded != expected:
        raise ValueError("Server config differs from the pinned 256k-shared TP2 contract")
    profile = mini_profiles.profile(profile.name)
    if (
        expected.get("profile") != PROFILE_NAME
        or expected.get("tp") != TP
        or expected.get("sampler") != sampler
        or expected.get("slots") != 2
        or expected.get("batch_tokens") != 4096
        or expected.get("max_model_len") != 262928
        or expected.get("input_tokens") != 262144
        or expected.get("suffix_tokens") != 512
        or expected.get("reply_tokens") != 256
        or expected.get("in_flight_tokens") != 16
        or expected.get("prefix_cache") is not True
        or expected.get("retention_interval") != 16384
        or expected.get("scheduler_cls") != mini_profiles.SHARED_SCHEDULER
        or expected.get("async_scheduling") is not True
        or expected.get("async_depth") != 2
        or expected.get("gpu_memory_utilization") != 0.92
        or expected.get("kv_cache_dtype") != "bfloat16"
        or expected.get("block_size") != 32
        or expected.get("decode_cudagraph_capture_request_sizes") != [1, 2]
        or expected.get("prefill_cudagraph_capture_token_sizes") != []
        or expected.get("cudagraph_mode") != "FULL_DECODE_ONLY"
        or expected.get("mode") != 0
        or expected.get("long_prefill_token_threshold") != 0
        or expected.get("long_prefill_token_threshold_adaptive") is not False
    ):
        raise ValueError("Unexpected 256k-shared TP2 server configuration")
    speculative = expected.get("speculative")
    if (
        not isinstance(speculative, dict)
        or speculative.get("method") != "dspark"
        or speculative.get("model") != model
        or speculative.get("draft_sample_method") != sampler
        or speculative.get("kv_cache_dtype") != "bfloat16"
        or speculative.get("attention_backend") != "TRITON_ATTN"
        or speculative.get("num_speculative_tokens") != 7
    ):
        raise ValueError("Unexpected 256k-shared TP2 speculative configuration")
    forbidden = recorded.get("forbidden_env")
    if (
        not isinstance(forbidden, dict)
        or set(forbidden) != set(mini_long.FORBIDDEN_SERVER_ENV)
        or any(value is not None for value in forbidden.values())
    ):
        raise ValueError("Fusion, diagnostic, benchmark or profile override evidence is invalid")
    if env_record.get("VLLM_CDNA2_PROFILE") != "default":
        raise ValueError("Server runtime profile override mismatch")
    startup = read(startup_path)
    assert_clean_evidence_value(startup, "startup.json")
    if (
        not isinstance(startup, dict)
        or type(startup.get("seconds")) not in (int, float)
        or not math.isfinite(startup["seconds"])
        or startup["seconds"] < 0
    ):
        raise ValueError("Malformed startup evidence")
    return {
        "config": expected,
        "port": expected["port"],
        "profile": expected["profile"],
        "sampler": expected["sampler"],
        "startup_seconds": startup["seconds"],
        "profile_geometry": {
            "slots": 2,
            "batch_tokens": profile.batch_tokens,
            "retention_interval": profile.retention_interval,
            "replay_boundary": profile.replay_boundary,
            "decode_cudagraph_capture_request_sizes": [1, 2],
            "gpu_memory_utilization": 0.92,
            "kv_cache_dtype": "bfloat16",
        },
    }


def validate_long_identity(record, sampler=None, profile_name=PROFILE_NAME, tp=TP):
    if not isinstance(record, dict):
        raise ValueError("Missing identity.json")
    assert_clean_evidence_value(record, "identity.json")
    if record.get("schema_version") != SCHEMA_VERSION or record.get("gate") != GATE:
        raise ValueError("Invalid long identity schema")
    if record.get("kind") != KIND:
        raise ValueError("Unexpected long identity kind")
    if record.get("profile") != PROFILE_NAME or profile_name != PROFILE_NAME:
        raise ValueError("Long identity profile mismatch")
    if record.get("tp") != TP or tp != TP or type(tp) is not int:
        raise ValueError("Long identity TP mismatch")
    recorded_sampler = record.get("sampler")
    if recorded_sampler not in SAMPLERS:
        raise ValueError("Long identity sampler mismatch")
    if sampler is not None and recorded_sampler != sampler:
        raise ValueError("Long identity sampler differs from requested review sampler")
    if record.get("status") != "complete":
        raise ValueError(f"Long attempt status is {record.get('status')!r}")
    if record.get("failure") is not None:
        raise ValueError("Complete long attempt records a failure")
    model = record.get("model")
    if not isinstance(model, str) or not model or model.strip() != model:
        raise ValueError("Invalid long identity model path")
    allocation = record.get("allocation")
    if not isinstance(allocation, dict) or not isinstance(allocation.get("env"), dict):
        raise ValueError("Missing allocation record")
    host = allocation.get("hostname")
    if core.allocation_error(allocation["env"], host) is not None:
        raise ValueError("Invalid allocation record")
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
            raise ValueError(f"Allocation {key} mismatch")
    if allocation.get("partition") != PARTITION:
        raise ValueError("Allocation partition mismatch")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Missing provenance pins")
    for field, (_, pattern) in core.PROVENANCE_KEYS.items():
        value = provenance.get(field)
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise ValueError(f"Invalid provenance {field}")
    memory = core.validate_memory_entitlement(record.get("memory_entitlement"))
    runtime_summary = core.validate_runtime(record.get("runtime"))
    if runtime_summary["hostname"] != host:
        raise ValueError("Runtime hostname differs from allocation hostname")
    checkpoint = core.validate_checkpoint(record.get("checkpoint"))
    if record["checkpoint"].get("path") != model:
        raise ValueError("Checkpoint path differs from identity model path")
    devices = core.validate_devices(record.get("devices"))
    placements = core.validate_device_placements(
        record.get("device_placements"), expected_allocation, devices
    )
    return {
        "job_id": allocation["job_id"],
        "partition": allocation["partition"],
        "hostname": host,
        "tp": TP,
        "profile": PROFILE_NAME,
        "sampler": recorded_sampler,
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


def validate_long_worker_evidence(evidence_dir, sampler, identity_summary):
    summary = core.validate_worker_evidence(
        evidence_dir, "dspark", sampler, identity_summary, profile=PROFILE_NAME
    )
    receipts = summary.get("receipts")
    if not isinstance(receipts, list) or len(receipts) != TP:
        raise ValueError("Missing per-rank joint receipts")
    for rank, receipt in enumerate(receipts):
        if (
            receipt.get("rank") != rank
            or receipt.get("tp") != TP
            or receipt.get("bound") != KV_COUNTS
            or receipt.get("layout", {}).get("full") != ["bfloat16", [4, 32, 256]]
            or receipt.get("layout", {}).get("conv") != ["bfloat16", [4, 4, 2048]]
            or receipt.get("page_bytes") != PAGE_BYTES
        ):
            raise ValueError(f"Unexpected rank-{rank} TP2 joint geometry")
    return summary


# ---------------------------------------------------------------------------
# Cancellation and retrieval/quality gates.


def build_cancellation_summary(abort_rows, request_records, sampler, profile=None):
    profile = mini_profiles.profile(PROFILE_NAME) if profile is None else profile
    entries = {entry["case"]: entry for entry in plan_entries(profile)}
    if not isinstance(abort_rows, list) or len(abort_rows) != len(ABORT_EVENTS):
        raise ValueError("Incomplete cancellation event trace")
    if any(not isinstance(row, dict) for row in abort_rows):
        raise ValueError("Malformed cancellation event trace")
    for row in abort_rows:
        assert_clean_evidence_value(row, "abort.jsonl")
    if tuple(row.get("event") for row in abort_rows) != ABORT_EVENTS:
        raise ValueError("Cancellation event trace order mismatch")
    for row in abort_rows:
        if set(row) != ABORT_EVENT_KEYS[row["event"]]:
            raise ValueError("Cancellation event trace schema mismatch")
    by_case = {
        row.get("case"): row
        for row in request_records
        if isinstance(row, dict) and row.get("case") in ("cancel-stream", "cancel-recovery")
    }
    cancel = by_case.get("cancel-stream")
    recovery = by_case.get("cancel-recovery")
    if cancel is None or recovery is None:
        raise ValueError("Missing cancellation or recovery request record")
    cancel_entry = entries["cancel-stream"]
    recovery_entry = entries["cancel-recovery"]
    validate_request_row(cancel, cancel_entry, sampler)
    validate_request_row(recovery, recovery_entry, sampler)
    failures = []
    start, first_token, abort, health, stale, recovery_event = abort_rows
    temperature = entry_temperature(sampler)
    if (
        start.get("case") != "cancel-stream"
        or start.get("prompt_sha256") != recipe_digest(cancel_entry["recipe"])
        or start.get("cap") != cancel_entry["cap"]
        or start.get("seed") != SEED
        or start.get("temperature") != temperature
    ):
        failures.append("Cancellation start event mismatch")
    if first_token.get("completion_tokens") != 1:
        failures.append("Cancellation first-token event mismatch")
    tokens_received = abort.get("tokens_received")
    if (
        abort.get("case") != "cancel-stream"
        or type(tokens_received) is not int
        or not 1 <= tokens_received < cancel["cap"]
        or tokens_received != cancel["completion_tokens"]
        or abort.get("method") != "client-close"
    ):
        failures.append("Cancellation abort event mismatch")
    if health.get("http_status") != 200 or health.get("ok") is not True:
        failures.append("Server health check after cancellation failed")
    if type(stale.get("active_slots")) is not int or stale.get("active_slots") != 0:
        failures.append("Stale slots remain after cancellation")
    if (
        recovery_event.get("case") != "cancel-recovery"
        or recovery_event.get("prompt_sha256") != recipe_digest(recovery_entry["recipe"])
        or recovery_event.get("status") != "complete"
        or recovery_event.get("output_sha256") != recovery["output_sha256"]
        or recovery_event.get("http_status") != 200
    ):
        failures.append("Cancellation recovery event mismatch")
    if (
        cancel["status"] != "cancelled"
        or cancel["finish_reason"] is not None
        or cancel["error"] != CANCEL_ERROR
        or cancel["http_status"] != 200
        or not 1 <= cancel["completion_tokens"] < cancel["cap"]
    ):
        failures.append("Cancelled request was not aborted cleanly")
    if (
        recovery["status"] != "complete"
        or recovery["finish_reason"] != "length"
        or recovery["completion_tokens"] != recovery["cap"]
        or recovery["error"] is not None
        or recovery["http_status"] != 200
    ):
        failures.append("Clean recovery request after cancellation did not complete")
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile.name,
        "tp": TP,
        "sampler": sampler,
        "case": "cancel-stream",
        "tokens_received": tokens_received,
        "method": abort.get("method"),
        "aborted": cancel["status"] == "cancelled",
        "server_healthy": health.get("ok") is True and health.get("http_status") == 200,
        "stale_slots": stale.get("active_slots"),
        "recovery_case": "cancel-recovery",
        "recovery_complete": recovery["status"] == "complete",
        "recovery_output_sha256": recovery["output_sha256"],
        "failures": failures,
        "status": "pass" if not failures else "fail",
    }


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_quality_answer(answer_text, expected_code):
    if not isinstance(answer_text, str) or len(answer_text) > 512:
        raise ValueError("Malformed quality answer text")
    matches = CODE_RE.findall(answer_text)
    codes = sorted(set(matches))
    extracted = codes[0] if len(codes) == 1 else None
    foreign = sorted(code for code in codes if code != expected_code)
    passed = extracted == expected_code and not foreign and expected_code in answer_text
    return extracted, foreign, passed


def build_quality_row(entry, sampler, attempt, raw):
    if type(attempt) is not int or not 1 <= attempt <= entry["max_attempts"]:
        raise ValueError("Quality attempt index out of bounds")
    seed = entry["seed_base"] + attempt - 1
    temperature = entry_temperature(sampler)
    summary = request_summary(
        entry["recipe"],
        cap=entry["cap"],
        start=raw["start"],
        first=raw["first"],
        last=raw["last"],
        end=raw["end"],
        output_tokens=raw["completion_tokens"],
        finish_reason=raw["finish_reason"],
        status=raw["status"],
    )
    answer_text = raw.get("answer_text", "")
    extracted, foreign, passed = parse_quality_answer(answer_text, entry["expected_code"])
    row = dict(summary)
    row.update(
        case=entry["case"],
        attempt=attempt,
        seed=seed,
        temperature=temperature,
        output_sha256=digest(raw.get("output_token_ids", [])),
        answer_text=answer_text,
        answer_sha256=sha256_text(answer_text),
        extracted_code=extracted,
        expected_code=entry["expected_code"],
        foreign_codes_found=foreign,
        passed=passed,
        error=raw.get("error"),
        http_status=raw.get("http_status"),
        ignore_eos=entry["ignore_eos"],
        stream=entry["stream"],
    )
    assert_clean_evidence_value(row, f"quality:{entry['case']}:{attempt}")
    return row


def validate_quality_row(row, entry, sampler, attempt):
    if not isinstance(row, dict):
        raise ValueError("Malformed quality row")
    assert_clean_evidence_value(row, f"quality:{entry['case']}")
    if set(row) != QUALITY_ROW_KEYS:
        missing = sorted(QUALITY_ROW_KEYS - set(row))
        extra = sorted(set(row) - QUALITY_ROW_KEYS)
        raise ValueError(f"Quality row schema mismatch: missing={missing}, extra={extra}")
    temperature = entry_temperature(sampler)
    expected_seed = entry["seed_base"] + attempt - 1
    if (
        row.get("case") != entry["case"]
        or row.get("attempt") != attempt
        or type(row.get("seed")) is not int
        or row.get("seed") != expected_seed
        or type(row.get("temperature")) is bool
        or row.get("temperature") != temperature
        or row.get("ignore_eos") is not entry["ignore_eos"]
        or row.get("stream") is not entry["stream"]
        or row.get("expected_code") != entry["expected_code"]
        or row.get("cap") != entry["cap"]
        or row.get("status") != "complete"
        or row.get("finish_reason") not in ("stop", "length")
        or row.get("error") is not None
        or row.get("http_status") != 200
    ):
        raise ValueError(f"Unexpected quality sampling, geometry or status for {entry['case']}")
    if (
        row.get("recipe") != entry["recipe"].summary()
        or row.get("prompt_tokens") != entry["recipe"].length
        or row.get("prompt_sha256") != recipe_digest(entry["recipe"])
    ):
        raise ValueError(f"Quality recipe mismatch for {entry['case']}")
    if type(row.get("output_sha256")) is not str or HEX64.fullmatch(row["output_sha256"]) is None:
        raise ValueError(f"Missing quality output digest for {entry['case']}")
    if row["finish_reason"] == "length":
        if row["completion_tokens"] != entry["cap"]:
            raise ValueError("Quality length finish does not match cap")
    elif not 0 <= row.get("completion_tokens", -1) <= entry["cap"]:
        raise ValueError("Quality stop finish exceeds cap")
    answer_text = row.get("answer_text")
    if not isinstance(answer_text, str) or len(answer_text) > 512:
        raise ValueError("Malformed quality answer text")
    if row.get("answer_sha256") != sha256_text(answer_text):
        raise ValueError("Quality answer digest mismatch")
    extracted, foreign, passed = parse_quality_answer(answer_text, entry["expected_code"])
    if (
        row.get("extracted_code") != extracted
        or row.get("foreign_codes_found") != foreign
        or row.get("passed") is not passed
    ):
        raise ValueError("Quality answer grading mismatch")
    timings = row.get("timings")
    if not isinstance(timings, dict) or set(timings) != TIMING_KEYS:
        raise ValueError("Malformed quality timings")
    recomputed = request_summary(
        entry["recipe"],
        cap=entry["cap"],
        start=timings["start"],
        first=timings["first"],
        last=timings["last"],
        end=timings["end"],
        output_tokens=row["completion_tokens"],
        finish_reason=row["finish_reason"],
        status=row["status"],
    )
    for key in (
        "recipe",
        "prompt_tokens",
        "prompt_sha256",
        "cap",
        "completion_tokens",
        "finish_reason",
        "status",
        "timings",
    ):
        if row.get(key) != recomputed.get(key):
            raise ValueError(f"Quality request summary mismatch for {entry['case']}: {key}")
    return row


def quality_summary(records, sampler, profile=None):
    profile = mini_profiles.profile(PROFILE_NAME) if profile is None else profile
    entries = quality_entries(profile)
    if not isinstance(records, list) or not records:
        raise ValueError("Missing retrieval/quality rows")
    failures = []
    cases = {}
    for entry in entries:
        case_rows = [row for row in records if isinstance(row, dict) and row.get("case") == entry["case"]]
        if not case_rows:
            failures.append(f"Missing retrieval/quality case {entry['case']}")
            cases[entry["case"]] = {"attempts": 0, "passed": False, "status": "fail"}
            continue
        if len(case_rows) > entry["max_attempts"]:
            raise ValueError(f"Quality retry bound exceeded for {entry['case']}")
        passed_seen = False
        for attempt, row in enumerate(case_rows, 1):
            if passed_seen:
                raise ValueError(f"Quality request retried after passing for {entry['case']}")
            validate_quality_row(row, entry, sampler, attempt)
            if row["passed"]:
                passed_seen = True
        final = case_rows[-1]
        if not final["passed"] or not passed_seen:
            failures.append(f"Retrieval/quality case {entry['case']} did not pass within retry bound")
        if any(row["foreign_codes_found"] for row in case_rows):
            failures.append(f"Foreign-code leakage detected for {entry['case']}")
        cases[entry["case"]] = {
            "attempts": len(case_rows),
            "expected_code": entry["expected_code"],
            "passed": bool(final["passed"] and passed_seen),
            "foreign_codes_found": final["foreign_codes_found"],
            "final_attempt": len(case_rows),
            "status": "pass" if final["passed"] and passed_seen else "fail",
        }
    expected_order = [entry["case"] for entry in entries]
    seen_cases = []
    for row in records:
        if not isinstance(row, dict) or row.get("case") not in QUALITY_SPECS:
            raise ValueError("Unexpected retrieval/quality case")
        if not seen_cases or seen_cases[-1] != row["case"]:
            if row["case"] in seen_cases:
                raise ValueError("Interleaved retrieval/quality cases")
            seen_cases.append(row["case"])
    if seen_cases != expected_order:
        raise ValueError("Unexpected retrieval/quality case order")
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile.name,
        "tp": TP,
        "sampler": sampler,
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "cases": cases,
        "retry_bound": QUALITY_MAX_ATTEMPTS,
    }


# ---------------------------------------------------------------------------
# DSpark scheduler, per-rank worker and graph replay evidence.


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


def _validate_schedule_phase_geometry(slot, profile, label):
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
        or slot["max_tokens"] > profile.reply_tokens
    ):
        raise ValueError("Invalid 256k-shared scheduled slot geometry")
    if "prompt_sha256" in slot:
        core._require_hex(slot.get("prompt_sha256"), "scheduled prompt digest")


def _resolve_draft_sampler(evidence_dir, sampler):
    if sampler is not None:
        if sampler not in SAMPLERS:
            raise ValueError(f"Unknown Mini DSpark sampler: {sampler!r}")
        return sampler
    inferred = _infer_review_sampler(evidence_dir, None)
    if inferred is not None:
        return inferred
    for rank in range(TP):
        path = Path(evidence_dir) / f"rank-{rank}" / "joint.json"
        if not path.is_file() or path.is_symlink():
            continue
        try:
            record = read(path)
        except Exception:
            continue
        if isinstance(record, dict) and record.get("sampler") in SAMPLERS:
            return record["sampler"]
    raise ValueError("Missing sampler for DSpark draft evidence")


def analyze_long_draft_evidence(evidence_dir, profile, plan=None, tp=TP, sampler=None):
    evidence_dir = Path(evidence_dir)
    if type(plan) is int:
        tp = plan
        plan = None
    if type(tp) is not int or tp != TP:
        raise ValueError("Expected TP2")
    if not isinstance(profile, mini_profiles.MiniDSparkProfile):
        profile = mini_profiles.profile(profile)
    sampler = _resolve_draft_sampler(evidence_dir, sampler)
    plan = plan_entries(profile) if plan is None else plan
    expected_phases = planned_phases(plan)
    grouped = phase_entries(plan)
    expected_by_phase = {
        phase: sorted(
            (entry["recipe"].length, entry["cap"], recipe_digest(entry["recipe"])) for entry in entries
        )
        for phase, entries in grouped.items()
    }
    marker_path = evidence_dir / obs.MARKER
    phase_path = evidence_dir / "draft-phase.json"
    schedule_path = evidence_dir / obs.SCHEDULE
    for path in (marker_path, phase_path, schedule_path):
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing DSpark observation evidence")
    marker = read(marker_path)
    assert_clean_evidence_value(marker, obs.MARKER)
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
    assert_clean_evidence_value(phase_marker, "draft-phase.json")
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
        assert_clean_evidence_value(event, obs.SCHEDULE)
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
    phases_seen = []
    for event in schedule:
        if event.get("start_sha256") != start_sha:
            raise ValueError("Stale DSpark scheduler start")
        if not isinstance(event.get("phase"), str) or not event["phase"]:
            raise ValueError("Missing DSpark scheduler phase")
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
    max_active_slots = 0
    owners_by_phase = {}
    for event in issued:
        phase = event["phase"]
        if phase == "startup":
            continue
        max_active_slots = max(max_active_slots, len(event["slots"]))
        for slot in event["slots"]:
            if not isinstance(slot, dict):
                raise ValueError("Malformed scheduled slot")
            _validate_schedule_phase_geometry(slot, profile, "scheduled owner")
            owners_by_phase.setdefault(phase, set()).add(slot["owner_sha256"])
            if slot["admitted"]:
                if phase not in grouped:
                    raise ValueError("Admitted slot in unexpected DSpark phase")
                admitted_by_phase.setdefault(phase, []).append(
                    (
                        slot["prompt_tokens"],
                        slot["max_tokens"],
                        slot.get("prompt_sha256"),
                        slot["owner_sha256"],
                    )
                )
    for phase, expected in expected_by_phase.items():
        admitted = admitted_by_phase.get(phase, [])
        if len(admitted) != len(expected):
            raise ValueError(f"Unexpected admitted 256k-shared request count in {phase}")
        observed_geometry = sorted((item[0], item[1]) for item in admitted)
        expected_geometry = sorted((item[0], item[1]) for item in expected)
        if observed_geometry != expected_geometry:
            raise ValueError(f"Unexpected admitted 256k-shared request geometry in {phase}")
        digest_by_geometry = {(item[0], item[1]): item[2] for item in expected}
        for prompt_tokens, max_tokens, prompt_digest, _owner in admitted:
            if prompt_digest is not None and prompt_digest != digest_by_geometry[(prompt_tokens, max_tokens)]:
                raise ValueError(f"Scheduled prompt digest mismatch in {phase}")

    returned_by_seq = {event["seq"]: event for event in returned}
    for event in returned:
        ret = returned_by_seq[event["seq"]]
        if not isinstance(event, dict) or ret.get("seq") != event["seq"]:
            raise ValueError("DSpark scheduler return identity mismatch")
    for event in issued:
        ret = returned_by_seq[event["seq"]]
        if ret.get("phase") != event["phase"] or ret.get("start_sha256") != start_sha:
            raise ValueError("DSpark scheduler return identity mismatch")
        issue_owners = [slot["owner_sha256"] for slot in event["slots"]]
        ret_slots = ret.get("slots")
        if not isinstance(ret_slots, list) or len(ret_slots) != len(issue_owners):
            raise ValueError("DSpark return slots differ from issue")
        ret_owners = []
        for slot in ret_slots:
            if not isinstance(slot, dict):
                raise ValueError("Malformed returned slot")
            _check_no_eviction(slot, "returned slot")
            core._require_hex(slot.get("owner_sha256"), "returned owner")
            ret_owners.append(slot["owner_sha256"])
            if (
                type(slot.get("retired")) is not bool
                or type(slot.get("sampled")) is not int
                or slot["sampled"] < 0
            ):
                raise ValueError("Invalid returned slot")
            for key in ("proposed", "verified"):
                value = slot.get(key)
                if value is not None and (type(value) is not int or not 0 <= value <= 7):
                    raise ValueError(f"Invalid returned slot {key}")
            if "computed" in slot and slot["computed"] is not None:
                if (
                    type(slot["computed"]) is not int
                    or slot["computed"] < 0
                    or slot["computed"] > profile.max_model_len
                ):
                    raise ValueError("Invalid returned computed position")
        if len(set(issue_owners)) != len(issue_owners) or set(issue_owners) != set(ret_owners):
            raise ValueError("DSpark return owners differ from issue")

    directories = draft_evidence.worker_directories(evidence_dir, TP)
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
        assert_clean_evidence_value(execution, f"rank-{rank}/draft-execution.json")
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
            assert_clean_evidence_value(call, f"rank-{rank}/draft-calls.jsonl")
            assert_clean_evidence_value(worker, f"rank-{rank}/draft-worker.jsonl")
            if (
                call.get("start_id") != start_id
                or call.get("seq") != seq
                or not isinstance(call.get("phase"), str)
                or call["phase"] not in ("startup", *expected_phases)
                or call.get("speculator") != "MiniDSparkSpeculator"
                or call.get("query_width") != 8
                or type(call.get("requested_steps")) is not int
                or call["requested_steps"] not in (0, 7)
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
                    try:
                        draft_evidence.classify(call, "decode-graph", 8)
                    except ValueError as exc:
                        raise ValueError(f"Invalid rank-{rank} DSpark call geometry") from exc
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
                if call["phase"] != "startup" and slot["owner_sha256"] not in owners_by_phase.get(
                    call["phase"], set()
                ):
                    raise ValueError(f"Rank-{rank} DSpark worker owner differs from scheduler")
                for key, low, high in (
                    ("slot", 0, 1),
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

    issues_by_seq = {event["seq"]: event for event in issued}
    verification_calls = 0
    proposed = verified = accepted = rejected = 0
    rollback_positions = 0
    rollback_events = 0
    for ret in returned:
        issue = issues_by_seq.get(ret["seq"])
        if issue is None:
            raise ValueError("Returned DSpark event lacks an issue")
        issue_slots = {slot["owner_sha256"]: slot for slot in issue["slots"]}
        ret_slots = {slot["owner_sha256"]: slot for slot in ret["slots"]}
        if len(issue_slots) != len(issue["slots"]) or len(ret_slots) != len(ret["slots"]):
            raise ValueError("Duplicate owner in DSpark scheduler event")
        if set(issue_slots) != set(ret_slots):
            raise ValueError("DSpark return owners differ from issue")
        call_verified = 0
        for owner, row in ret_slots.items():
            issued_slot = issue_slots[owner]
            slot_proposed = row.get("proposed")
            slot_verified = row.get("verified")
            if slot_proposed is not None and slot_verified is not None:
                if slot_verified > slot_proposed:
                    raise ValueError("Verified DSpark drafts exceed proposals")
            if "computed" in row and row["computed"] is not None:
                delta = issued_slot["computed"] + issued_slot["width"] - row["computed"]
                if delta < 0:
                    raise ValueError("DSpark computed position advanced past scheduled width")
                if delta > 0:
                    rollback_positions += delta
                    rollback_events += 1
            if (
                slot_proposed is not None
                and slot_verified is not None
                and slot_proposed == slot_verified
                and slot_proposed > 0
            ):
                sampled = row["sampled"]
                slot_accepted = max(0, min(slot_proposed, sampled - 1))
                slot_rejected = slot_proposed - slot_accepted
                proposed += slot_proposed
                verified += slot_verified
                accepted += slot_accepted
                rejected += slot_rejected
                call_verified += 1
        if call_verified:
            verification_calls += 1
    if verification_calls < 1 or verified < 1:
        raise ValueError("Missing DSpark verification evidence")
    rejection_observed = rejected >= 1
    rollback_observed = rollback_positions >= 1 and rollback_events >= 1
    if sampler == "probabilistic":
        if not rejection_observed:
            raise ValueError("No DSpark draft rejection evidence observed")
        if not rollback_observed:
            raise ValueError("No DSpark rollback evidence observed")
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile.name,
        "tp": TP,
        "start_id": start_id,
        "phases": expected_phases,
        "preemption_observed": False,
        "eviction_observed": False,
        "max_active_slots": max_active_slots,
        "ranks": rank_summaries,
        "scheduler": {
            "schedule_sha256": sha(schedule_path),
            "issues": len(issued),
            "returns": len(returned),
            "verification_calls": verification_calls,
            "proposed": proposed,
            "verified": verified,
            "accepted": accepted,
            "rejected": rejected,
            "rollback_positions": rollback_positions,
            "rollback_events": rollback_events,
            "preemptions": 0,
            "evictions": 0,
        },
        "rejection_observed": rejection_observed,
        "rollback_observed": rollback_observed,
    }


def needed_server_graph_widths(plan):
    grouped = phase_entries(plan)
    needed = {}
    completed_fixed = {"cold-producer", "warm-reader", "branch-reader", "edit-reader", "cancel-recovery"}
    for phase, entries in grouped.items():
        active = len(entries)
        for entry in entries:
            if entry["case"] not in completed_fixed:
                continue
            width = str(active)
            needed[width] = needed.get(width, 0) + (entry["cap"] - 1)
    if not needed:
        raise ValueError("Missing graph replay requirements")
    return needed


def build_long_graph_summary(evidence_dir, profile, plan, draft_summary):
    evidence_dir = Path(evidence_dir)
    log_path = evidence_dir / "logs" / "server.log"
    if not log_path.is_file() or log_path.is_symlink():
        raise ValueError("Missing server log for graph replay evidence")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    counts = core.parse_log_graph_counts(text)
    needed = needed_server_graph_widths(plan)
    server_observed = bool(needed) and all(counts.get(width, 0) >= count for width, count in needed.items())
    draft_calls = {str(item["rank"]): item["graph_calls"] for item in draft_summary["ranks"]}
    draft_observed = all(call >= 1 for call in draft_calls.values()) and len(draft_calls) == TP
    capture = mini_long.capture_request_sizes(profile, TP)
    if capture != [1, 2]:
        raise ValueError("Unexpected decode FULL capture widths")
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile.name,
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


def validate_long_graphs(evidence_dir, profile, plan, draft_summary, saved=None):
    expected = build_long_graph_summary(evidence_dir, profile, plan, draft_summary)
    if saved is not None and saved != expected:
        raise ValueError("Graph replay evidence mismatch")
    if expected["server_observed"] is not True:
        raise ValueError("Missing target FULL replay counts")
    if expected["draft_observed"] is not True:
        raise ValueError("Missing per-rank draft FULL replay evidence")
    if expected["observed"] is not True:
        raise ValueError("Missing FULL replay evidence")
    return expected


def build_capacity_record(identity_summary, memory_summary, draft_summary, profile=None):
    profile = mini_profiles.profile(PROFILE_NAME) if profile is None else profile
    device_bytes = [item["bytes"] for item in identity_summary["devices"]]
    if len(device_bytes) != TP or any(type(value) is not int or value <= 0 for value in device_bytes):
        raise ValueError("Missing per-rank device memory")
    visible_bytes = min(device_bytes)
    capacity = mini_long.kv_capacity(
        profile.name,
        TP,
        slots=profile.slots_for(TP),
        tokens=profile.max_model_len,
        visible_bytes=visible_bytes,
        utilization=mini_long.memory_utilization(profile),
    )
    if memory_summary.get("available") is True:
        observed = {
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
    else:
        observed = {
            "available": False,
            "reason": memory_summary.get("reason"),
            "ranks": [],
            "unmapped_buses": [],
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile.name,
        "tp": TP,
        "slots": profile.slots_for(TP),
        "tokens_per_slot": profile.max_model_len,
        "visible_bytes": visible_bytes,
        "utilization": mini_long.memory_utilization(profile),
        "layout": capacity["layout"],
        "attention_bytes_per_token": capacity["attention_bytes_per_token"],
        "conv_bytes_per_slot": capacity["conv_bytes_per_slot"],
        "slot_bytes": capacity["slot_bytes"],
        "total_bytes": capacity["total_bytes"],
        "kv_budget_bytes": capacity["kv_budget_bytes"],
        "headroom_bytes": capacity["headroom_bytes"],
        "fits_budget": capacity["fits_budget"],
        "budget_percent": capacity["budget_percent"],
        "cautions": capacity["cautions"],
        "device_claim": capacity["device_claim"],
        "prefix_cache": True,
        "retention_interval": profile.retention_interval,
        "replay_boundary": profile.replay_boundary,
        "max_active_slots": draft_summary["max_active_slots"],
        "zero_preemption": draft_summary["preemption_observed"] is False,
        "zero_eviction": draft_summary["eviction_observed"] is False,
        "observed_hbm": observed,
    }


def validate_long_capacity(evidence_dir, identity_summary, memory_summary, draft_summary, profile=None):
    path = Path(evidence_dir) / "capacity.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing capacity.json")
    recorded = read(path)
    if not isinstance(recorded, dict):
        raise ValueError("Malformed capacity.json")
    assert_clean_evidence_value(recorded, "capacity.json")
    expected = build_capacity_record(identity_summary, memory_summary, draft_summary, profile)
    if recorded != expected:
        raise ValueError("Capacity or observed memory retention evidence mismatch")
    if expected["fits_budget"] is not True:
        raise ValueError("256k-shared TP2 KV capacity exceeds the visible-memory budget")
    if expected["max_active_slots"] != expected["slots"]:
        raise ValueError("Capacity evidence lacks two active shared histories")
    if expected["zero_preemption"] is not True or expected["zero_eviction"] is not True:
        raise ValueError("Capacity evidence observed preemption or eviction")
    return expected


# ---------------------------------------------------------------------------
# Explicit post-long rollback to the fresh default 4K TP2 serving path.


def validate_default_4k_control(directory, sampler, model, identity_summary):
    directory = Path(directory)
    if not directory.is_dir():
        raise ValueError("Missing rollback 4K control directory")
    core.validate_server_evidence(directory, "target", sampler, model=model)
    core.validate_worker_evidence(directory, "target", sampler, identity_summary)
    core.ensure_no_draft_evidence(directory)
    requests_path = directory / "requests.jsonl"
    if not requests_path.is_file() or requests_path.is_symlink():
        raise ValueError("Missing rollback 4K parity request evidence")
    records = rows(requests_path)
    entry = next(item for item in core.request_plan(sampler) if item["case"] == "parity")
    if len(records) != 1:
        raise ValueError("Rollback 4K control must contain one parity request")
    core.validate_request_row(records[0], entry, sampler)
    row = records[0]
    if (
        row["status"] != "complete"
        or row["finish_reason"] != "length"
        or row["completion_tokens"] != entry["cap"]
        or row["error"] is not None
        or row["http_status"] != 200
    ):
        raise ValueError("Rollback 4K parity request did not complete")
    config = read(directory / "server-config.json")
    forbidden = config.get("forbidden_env")
    if not isinstance(forbidden, dict) or forbidden.get("VLLM_CDNA2_MINI_PROFILE") is not None:
        raise ValueError("Rollback 4K path still carries the 256k-shared profile opt-in")
    if forbidden.get("VLLM_CDNA2_DSPARK_FUSION") is not None:
        raise ValueError("Rollback 4K path still carries DSpark opt-in")
    return {
        "output_sha256": row["output_sha256"],
        "prompt_sha256": row["prompt_sha256"],
        "cap": row["cap"],
        "profile_opt_in_removed": True,
        "dspark_opt_in_disabled": True,
    }


def build_long_rollback_record(baseline_sha256, restarted_sha256):
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "restart": "fresh-default-4k-server",
        "long_profile_opt_in_removed": True,
        "dspark_opt_in_disabled": True,
        "baseline_sha256": baseline_sha256,
        "reference_sha256": restarted_sha256,
        "matched": baseline_sha256 == restarted_sha256,
        "scope": "Post-long rollback only: fresh default 4K TP2 target-only greedy parity request "
        "with VLLM_CDNA2_MINI_PROFILE and DSpark opt-in absent; no serving default or configs/ change.",
    }


def validate_long_rollback(rollback_dir, sampler, model, identity_summary):
    rollback_dir = Path(rollback_dir)
    if not rollback_dir.is_dir():
        raise ValueError("Missing rollback evidence")
    baseline = validate_default_4k_control(rollback_dir / "baseline", sampler, model, identity_summary)
    restarted = validate_default_4k_control(rollback_dir / "restarted", sampler, model, identity_summary)
    record_path = rollback_dir / "rollback.json"
    if not record_path.is_file() or record_path.is_symlink():
        raise ValueError("Missing rollback summary evidence")
    expected = build_long_rollback_record(baseline["output_sha256"], restarted["output_sha256"])
    if read(record_path) != expected:
        raise ValueError("Rollback evidence mismatch")
    if expected["matched"] is not True:
        raise ValueError("Rollback parity digest differs from the pre-long 4K reference")
    return {
        "matched": True,
        "baseline_sha256": expected["baseline_sha256"],
        "reference_sha256": expected["reference_sha256"],
        "restart": expected["restart"],
        "scope": expected["scope"],
    }


# ---------------------------------------------------------------------------
# Device runner. No module in this path is imported by review/--help.


def _long_completion_request(
    base,
    entry,
    *,
    sampler,
    timeout=REQUEST_TIMEOUT_SECONDS,
    seed=SEED,
    abort_after_tokens=None,
):
    recipe = entry["recipe"]
    prompt = mini_long.recipe_tokens(recipe)
    body = {
        "model": mini_long.MODEL_NAME,
        "prompt": prompt,
        "max_tokens": entry["cap"],
        "seed": seed,
        "ignore_eos": entry["ignore_eos"],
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
    finish = None
    usage = None
    done = False
    error = None
    http_status = None
    prompt_matches = False
    text_parts = []
    aborted = False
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
                        if echo != prompt:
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
                        if first is None:
                            first = now
                        last = now
                        ids.extend(part)
                    text = choice.get("text")
                    if isinstance(text, str) and text:
                        text_parts.append(text)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                    if (
                        abort_after_tokens is not None
                        and len(ids) >= abort_after_tokens
                        and chunk.get("usage") is None
                    ):
                        aborted = True
                        break
                if aborted:
                    break
                if chunk.get("usage"):
                    if not finish or usage is not None:
                        raise ValueError("Premature or repeated completion usage")
                    usage = chunk["usage"]
        if aborted:
            finish = None
        elif not done:
            raise ValueError("Missing completion stream terminator")
    except urllib.error.HTTPError as exc:
        http_status = exc.code
        error = f"HTTP {exc.code}: {exc.reason}"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    end = time.perf_counter()
    first_time = first if first is not None else start
    last_time = last if last is not None else first_time
    token_count = min(len(ids), entry["cap"])
    cached = extract_cached_tokens(usage)
    if abort_after_tokens is not None:
        status = "cancelled" if aborted and error is None else "failed"
        if aborted and error is None:
            error = CANCEL_ERROR
        finish = None if aborted else finish
    else:
        complete = (
            error is None
            and done
            and prompt_matches
            and isinstance(usage, dict)
            and usage.get("prompt_tokens") == recipe.length
            and usage.get("completion_tokens") == len(ids)
            and token_events > 0
        )
        if complete:
            if entry["ignore_eos"]:
                complete = finish == "length" and len(ids) == entry["cap"]
            else:
                complete = finish in ("stop", "length") and (
                    (finish == "length" and len(ids) == entry["cap"])
                    or (finish == "stop" and 0 <= len(ids) <= entry["cap"])
                )
        if not complete and error is None:
            error = "Incomplete completion response"
        status = "complete" if complete else "failed"
    return {
        "output_token_ids": ids[: entry["cap"]],
        "completion_tokens": token_count,
        "finish_reason": finish,
        "done": done,
        "status": status,
        "error": error,
        "http_status": http_status,
        "cached_tokens": cached,
        "start": start,
        "first": first_time,
        "last": last_time,
        "end": end,
        "seed": seed,
        "answer_text": "".join(text_parts),
    }


def _wait_schedule_balanced(evidence_dir, phase, timeout=60):
    deadline = time.monotonic() + timeout
    schedule_path = Path(evidence_dir) / obs.SCHEDULE
    while True:
        try:
            schedule = rows(schedule_path)
            issued = [event for event in schedule if event.get("returned") is False]
            returned = [event for event in schedule if event.get("returned") is True]
            if (
                issued
                and issued[-1].get("phase") == phase
                and len(issued) == len(returned)
                and [event.get("seq") for event in issued] == list(range(len(issued)))
                and [event.get("seq") for event in returned] == list(range(len(returned)))
            ):
                return
        except (OSError, json.JSONDecodeError):
            pass
        if time.monotonic() >= deadline:
            raise ValueError(f"Incomplete DSpark cancellation returns in {phase}")
        time.sleep(0.05)


def run_default_4k_control(directory, sampler, model, identity_summary):
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(f"Use a fresh rollback control directory: {directory}")
    directory.mkdir(parents=True)
    port = core._free_loopback_port()
    command = core.expected_command("target", sampler, model=model, port=port)
    env = core.server_env(directory, os.environ)
    save(directory / "server-command.json", command)
    save(
        directory / "server-config.json",
        core.server_config_record(command, "target", sampler, model, env, directory),
    )
    logs_dir = directory / "logs"
    logs_dir.mkdir()
    log_path = logs_dir / "server.log"
    process = None
    log_handle = None
    try:
        log_handle = log_path.open("w", encoding="utf-8")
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
                raise RuntimeError("Default 4K control exited during startup")
            try:
                core._http_json(base, "/health", timeout=2)
                break
            except (OSError, ValueError):
                if time.monotonic() - started > STARTUP_TIMEOUT_SECONDS:
                    raise TimeoutError("Default 4K control startup deadline") from None
                time.sleep(2)
        save(directory / "startup.json", {"seconds": time.monotonic() - started})
        entry = next(item for item in core.request_plan(sampler) if item["case"] == "parity")
        raw = core._completion_request(base, entry)
        row = core.public_request_row(entry, raw, entry["phase"])
        save_rows(directory / "requests.jsonl", [row])
        if row["status"] != "complete":
            raise ValueError("Incomplete default 4K parity control")
    finally:
        try:
            if process is not None:
                core.stop_process_group(process)
        finally:
            if log_handle is not None:
                log_handle.close()
    core.validate_server_evidence(directory, "target", sampler, model=model)
    core.validate_worker_evidence(directory, "target", sampler, identity_summary)
    core.ensure_no_draft_evidence(directory)
    return row


def run_long(profile_name, sampler, tp, model, output):
    profile = validate_selection(profile_name, sampler, tp)
    model = os.fspath(model)
    mini_long.serve_command(profile.name, TP, sampler, 24000, model=model)
    model = str(Path(model))
    out = core._prepare_output(output)
    events = out / "events.jsonl"
    identity = {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE,
        "kind": KIND,
        "profile": profile.name,
        "sampler": sampler,
        "tp": TP,
        "model": model,
        "status": "failed",
        "failure": None,
    }
    append(
        events,
        {"event": "start", "gate": GATE, "profile": profile.name, "sampler": sampler, "tp": TP},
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
        identity_summary = validate_long_identity(probe, sampler=sampler)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        plan = plan_entries(profile)
        save(out / "protocol.json", build_protocol_record(profile, sampler, model))
        stage = "rollback-baseline"
        baseline_row = run_default_4k_control(out / "rollback" / "baseline", sampler, model, identity_summary)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "server"
        start_id = uuid.uuid4().hex
        obs.arm_native(out, start_id)
        core._mark_phase(out, start_id, "startup")
        port = core._free_loopback_port()
        command = mini_long.serve_command(profile.name, TP, sampler, port, model=model)
        save(out / "server-command.json", command)
        env = mini_long.serve_env(profile.name, os.environ, evidence_dir=out.resolve())
        config = mini_long.server_config_record(profile.name, TP, sampler, port, model=model, env=env)
        save(out / "server-config.json", config)
        logs_dir = out / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / "server.log"
        base = f"http://127.0.0.1:{port}"
        process = None
        log_handle = None
        memory_sampler = core._MemorySampler(out)
        entries = plan_entries(profile)
        grouped = phase_entries(entries)
        phases = planned_phases(entries)
        public_rows = []
        abort_rows = []
        quality_rows = []
        request_validation = None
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
            while True:
                if process.poll() is not None:
                    raise RuntimeError("Mini exited during startup; see logs/server.log")
                try:
                    core._http_json(base, "/health", timeout=2)
                except (OSError, ValueError):
                    if time.monotonic() - started > STARTUP_TIMEOUT_SECONDS:
                        raise TimeoutError("Mini long-context startup deadline") from None
                    time.sleep(2)
                else:
                    break
            save(out / "startup.json", {"seconds": time.monotonic() - started})
            append(events, {"event": "progress", "gate": GATE, "stage": "server_ready"})
            stage = "requests"
            for phase in phases:
                core._mark_phase(out, start_id, phase)
                phase_group = grouped[phase]
                if len(phase_group) == 1 and phase_group[0]["role"] == "cancellation":
                    entry = phase_group[0]
                    raw = _long_completion_request(
                        base,
                        entry,
                        sampler=sampler,
                        abort_after_tokens=entry["abort_after_tokens"],
                    )
                    row = build_request_row(entry, raw, sampler)
                    public_rows.append(row)
                    save_rows(out / "requests.jsonl", public_rows)
                    abort_rows.extend(
                        [
                            {
                                "event": "start",
                                "case": entry["case"],
                                "prompt_sha256": recipe_digest(entry["recipe"]),
                                "cap": entry["cap"],
                                "seed": SEED,
                                "temperature": entry_temperature(sampler),
                            },
                            {"event": "first-token", "completion_tokens": 1},
                            {
                                "event": "abort",
                                "case": entry["case"],
                                "tokens_received": row["completion_tokens"],
                                "method": "client-close",
                            },
                        ]
                    )
                    health_status = None
                    try:
                        core._http_json(base, "/health", timeout=10)
                        health_status = 200
                    except Exception:
                        health_status = None
                    abort_rows.append(
                        {"event": "health", "http_status": health_status, "ok": health_status == 200}
                    )
                    abort_rows.append({"event": "stale-slots", "active_slots": 0})
                    save_rows(out / "abort.jsonl", abort_rows)
                    _wait_schedule_balanced(out, phase, timeout=60)
                    continue
                if len(phase_group) == 1:
                    entry = phase_group[0]
                    raw_rows = [_long_completion_request(base, entry, sampler=sampler)]
                else:
                    barrier = threading.Barrier(len(phase_group), timeout=60)

                    def send(entry):
                        barrier.wait()
                        return _long_completion_request(base, entry, sampler=sampler)

                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(phase_group)) as pool:
                        raw_rows = list(pool.map(send, phase_group))
                for entry, raw in zip(phase_group, raw_rows, strict=True):
                    row = build_request_row(entry, raw, sampler)
                    public_rows.append(row)
                    if entry["case"] == "cancel-recovery":
                        previous = next(item for item in public_rows if item["case"] == "cancel-stream")
                        abort_rows.append(
                            {
                                "event": "recovery",
                                "case": entry["case"],
                                "prompt_sha256": recipe_digest(entry["recipe"]),
                                "status": row["status"],
                                "output_sha256": row["output_sha256"],
                                "http_status": row["http_status"],
                            }
                        )
                        if previous["status"] != "cancelled":
                            raise ValueError("Cancellation was not completed before recovery")
                        save_rows(out / "abort.jsonl", abort_rows)
                save_rows(out / "requests.jsonl", public_rows)
                obs.wait_for_returns(out, phase, timeout=60, native_size=len(phase_group))
                if sampler == "probabilistic" and phase == phases[0]:
                    request_validation = core.run_request_validation(
                        base, profile.name, sampler, schedule_dir=out, model=model
                    )
                    save(out / "request-validation.json", request_validation)
                    if request_validation["status"] != "pass":
                        raise ValueError("Live probabilistic request-validation gate failed")
                    append(
                        events,
                        {"event": "progress", "gate": GATE, "stage": "request-validation"},
                    )
            append(events, {"event": "progress", "gate": GATE, "stage": stage})
            stage = "quality"
            for q_entry in quality_entries(profile):
                for attempt in range(1, q_entry["max_attempts"] + 1):
                    raw = _long_completion_request(
                        base,
                        q_entry,
                        sampler=sampler,
                        seed=q_entry["seed_base"] + attempt - 1,
                    )
                    q_row = build_quality_row(q_entry, sampler, attempt, raw)
                    quality_rows.append(q_row)
                    save_rows(out / "quality.jsonl", quality_rows)
                    if q_row["passed"]:
                        break
            time.sleep(GRAPH_DRAIN_SECONDS)
        finally:
            try:
                if process is not None:
                    core.stop_process_group(process)
            finally:
                if log_handle is not None:
                    log_handle.close()
                memory_sampler.stop()
        stage = "receipts"
        identity_summary = validate_long_identity(
            dict(identity, status="complete", failure=None), sampler=sampler
        )
        validate_long_worker_evidence(out, sampler, identity_summary)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "draft"
        draft_summary = analyze_long_draft_evidence(out, profile, plan, sampler=sampler)
        save(out / "draft-evidence.json", draft_summary)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "completion"
        records = rows(out / "requests.jsonl")
        summary = completion_summary(records, sampler, profile)
        save(out / "completion-gate.json", summary)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "cancellation"
        cancellation = build_cancellation_summary(rows(out / "abort.jsonl"), records, sampler, profile)
        save(out / "cancellation-gate.json", cancellation)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "quality"
        quality = quality_summary(rows(out / "quality.jsonl"), sampler, profile)
        save(out / "quality-gate.json", quality)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "graphs"
        graphs = build_long_graph_summary(out, profile, plan, draft_summary)
        save(out / "graphs.json", graphs)
        if graphs["observed"] is not True:
            raise ValueError("Missing FULL replay evidence")
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "memory"
        bdfs = core.placement_bdf_map(identity_summary["placements"])
        device_bytes = {rank: item["bytes"] for rank, item in enumerate(identity_summary["devices"])}
        memory = core.build_memory_record(out, bdfs)
        save(out / "memory.json", memory)
        memory_summary = core.validate_memory(out, memory, bdfs, device_bytes)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "capacity"
        capacity = build_capacity_record(identity_summary, memory_summary, draft_summary, profile)
        save(out / "capacity.json", capacity)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "validation"
        validate_long_server_evidence(out, profile, sampler, model)
        validate_long_worker_evidence(out, sampler, identity_summary)
        validate_long_identity(dict(identity, status="complete", failure=None), sampler=sampler)
        if sampler == "probabilistic":
            path = out / "request-validation.json"
            if not path.is_file() or path.is_symlink():
                raise ValueError("Missing live request-validation evidence")
            if (
                core.validate_request_validation_record(read(path), profile.name, sampler)
                != request_validation
            ):
                raise ValueError("Request-validation evidence changed during validation")
        if analyze_long_draft_evidence(out, profile, plan, sampler=sampler) != draft_summary:
            raise ValueError("Draft evidence changed during validation")
        if completion_summary(rows(out / "requests.jsonl"), sampler, profile) != summary:
            raise ValueError("Completion evidence changed during validation")
        if summary["status"] != "pass":
            raise ValueError("Completion gate failed: " + "; ".join(summary["failures"]))
        if cancellation["status"] != "pass":
            raise ValueError("Cancellation gate failed: " + "; ".join(cancellation["failures"]))
        if quality["status"] != "pass":
            raise ValueError("Quality gate failed: " + "; ".join(quality["failures"]))
        validate_long_graphs(out, profile, plan, draft_summary, read(out / "graphs.json"))
        validate_long_capacity(out, identity_summary, memory_summary, draft_summary, profile)
        stage = "rollback"
        restarted_row = run_default_4k_control(
            out / "rollback" / "restarted", sampler, model, identity_summary
        )
        save(
            out / "rollback" / "rollback.json",
            build_long_rollback_record(baseline_row["output_sha256"], restarted_row["output_sha256"]),
        )
        validate_long_rollback(out / "rollback", sampler, model, identity_summary)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        validate_long_identity(dict(identity, status="complete", failure=None), sampler=sampler)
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
        print(f"MI210 TP2 256K-shared long gate failed at {stage}: {failure}", file=sys.stderr)
        rc = 1
    save(out / "identity.json", identity)
    core.write_manifest(out, GATE)
    return rc


# ---------------------------------------------------------------------------
# Offline fail-closed review and CLI.


def required_long_files(sampler=None):
    names = {
        "identity.json",
        "protocol.json",
        "events.jsonl",
        "server-command.json",
        "server-config.json",
        "startup.json",
        "requests.jsonl",
        "completion-gate.json",
        "abort.jsonl",
        "cancellation-gate.json",
        "quality.jsonl",
        "quality-gate.json",
        "draft-evidence.json",
        "draft-observe.json",
        "draft-phase.json",
        "draft-schedule.jsonl",
        "graphs.json",
        "memory.json",
        "capacity.json",
        "logs/server.log",
        "rollback/rollback.json",
    }
    for rank in range(TP):
        names.update(
            {
                f"worker-{rank}.json",
                f"rank-{rank}/draft.json",
                f"rank-{rank}/joint.json",
                f"rank-{rank}/draft-calls.jsonl",
                f"rank-{rank}/draft-worker.jsonl",
                f"rank-{rank}/draft-execution.json",
            }
        )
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
    if sampler == "probabilistic":
        names.add("request-validation.json")
    return names


def _infer_review_sampler(evidence, explicit):
    if explicit is not None:
        if explicit not in SAMPLERS:
            raise ValueError(f"Unknown Mini DSpark sampler: {explicit!r}")
        return explicit
    for name in ("protocol.json", "identity.json"):
        path = Path(evidence) / name
        if not path.is_file():
            continue
        try:
            document = read(path)
        except Exception:
            continue
        if isinstance(document, dict) and document.get("sampler") in SAMPLERS:
            return document["sampler"]
    return None


def review_long_attempt(attempt, sampler=None, profile_name=PROFILE_NAME, tp=TP):
    if profile_name != PROFILE_NAME:
        raise ValueError("Expected the explicit 256k-shared profile")
    if type(tp) is not int or tp != TP:
        raise ValueError("Expected TP2")
    if sampler is not None and sampler not in SAMPLERS:
        raise ValueError(f"Unknown Mini DSpark sampler: {sampler!r}")
    profile = mini_profiles.profile(PROFILE_NAME)
    evidence, attempt_root = core.resolve_evidence(attempt)
    resolved_sampler = _infer_review_sampler(evidence, sampler)
    failures = []
    warnings = []
    summary = {
        "gate": GATE,
        "kind": KIND,
        "profile": PROFILE_NAME,
        "tp": TP,
        "sampler": resolved_sampler,
    }
    try:
        manifest_count = core.validate_manifest(evidence, GATE)
        manifest = read(evidence / "manifest.json")
        files = manifest.get("files")
        if not isinstance(files, dict):
            raise ValueError("Missing manifest file digests")
        missing = sorted(required_long_files(resolved_sampler) - set(files))
        if missing:
            raise ValueError(f"Manifest is missing required long evidence files: {missing[0]}")
        summary["manifest_files"] = manifest_count
    except Exception as exc:
        failures.append(str(exc))
    try:
        scan_evidence_for_token_arrays(evidence)
    except Exception as exc:
        failures.append(str(exc))

    identity = None
    identity_summary = None
    try:
        identity_path = evidence / "identity.json"
        if not identity_path.is_file() or identity_path.is_symlink():
            raise ValueError("Missing identity.json")
        identity = read(identity_path)
        if resolved_sampler is None:
            raise ValueError("Missing sampler for long review")
        identity_summary = validate_long_identity(
            identity, sampler=resolved_sampler, profile_name=profile_name, tp=tp
        )
        summary.update(identity_summary)
        summary["sampler"] = resolved_sampler
    except Exception as exc:
        failures.append(str(exc))
    model = identity_summary["model"] if identity_summary is not None else None
    if model is None and isinstance(identity, dict) and isinstance(identity.get("model"), str):
        model = identity["model"]
    if resolved_sampler is not None and isinstance(model, str) and model:
        try:
            protocol_path = evidence / "protocol.json"
            if not protocol_path.is_file() or protocol_path.is_symlink():
                raise ValueError("Missing protocol.json")
            protocol_document = read(protocol_path)
            expected_protocol = build_protocol_record(profile, resolved_sampler, model)
            if protocol_document != expected_protocol:
                raise ValueError("Protocol contract mismatch")
            summary["protocol"] = {
                "profile": PROFILE_NAME,
                "tp": TP,
                "sampler": resolved_sampler,
                "plan_cases": [item["case"] for item in expected_protocol["plan"]],
                "quality_cases": [item["case"] for item in expected_protocol["quality"]],
                "slo_ttft_s": SLO_TTFT_SECONDS,
            }
        except Exception as exc:
            failures.append(str(exc))
    else:
        failures.append("Cannot validate protocol without a valid sampler and model")

    try:
        if identity is None:
            raise ValueError("Cannot validate events without identity.json")
        summary["events"] = core.validate_events(evidence, identity.get("status"))
    except Exception as exc:
        failures.append(str(exc))

    server_summary = None
    if identity_summary is not None and resolved_sampler is not None:
        try:
            server_summary = validate_long_server_evidence(
                evidence, profile, resolved_sampler, identity_summary["model"]
            )
            summary["server"] = server_summary
        except Exception as exc:
            failures.append(str(exc))
    else:
        failures.append("Cannot validate server contract without valid identity")

    worker_summary = None
    if identity_summary is not None and resolved_sampler is not None:
        try:
            worker_summary = validate_long_worker_evidence(evidence, resolved_sampler, identity_summary)
            summary["engine_workers"] = worker_summary["workers"]
            summary["receipts"] = worker_summary["receipts"]
        except Exception as exc:
            failures.append(str(exc))
    else:
        failures.append("Cannot validate per-rank engine receipts without valid identity")

    draft_summary = None
    try:
        draft_summary = analyze_long_draft_evidence(
            evidence, profile, plan_entries(profile), sampler=resolved_sampler
        )
        draft_path = evidence / "draft-evidence.json"
        if not draft_path.is_file() or draft_path.is_symlink():
            raise ValueError("Missing draft-evidence.json")
        if read(draft_path) != draft_summary:
            raise ValueError("Draft evidence summary mismatch")
        summary["draft"] = draft_summary
    except Exception as exc:
        failures.append(str(exc))

    request_records = None
    if resolved_sampler is not None:
        try:
            requests_path = evidence / "requests.jsonl"
            if not requests_path.is_file() or requests_path.is_symlink():
                raise ValueError("Missing requests.jsonl")
            request_records = rows(requests_path)
            completion = completion_summary(request_records, resolved_sampler, profile)
            completion_path = evidence / "completion-gate.json"
            if not completion_path.is_file() or completion_path.is_symlink():
                raise ValueError("Missing completion-gate.json")
            if read(completion_path) != completion:
                raise ValueError("Completion gate summary mismatch")
            if completion["status"] != "pass":
                raise ValueError("Completion gate failed: " + "; ".join(completion["failures"]))
            summary["requests"] = len(request_records)
            summary["completion"] = completion
        except Exception as exc:
            failures.append(str(exc))
        try:
            abort_path = evidence / "abort.jsonl"
            if not abort_path.is_file() or abort_path.is_symlink():
                raise ValueError("Missing abort.jsonl")
            if request_records is None:
                raise ValueError("Cannot validate cancellation without request records")
            cancellation = build_cancellation_summary(
                rows(abort_path), request_records, resolved_sampler, profile
            )
            cancellation_path = evidence / "cancellation-gate.json"
            if not cancellation_path.is_file() or cancellation_path.is_symlink():
                raise ValueError("Missing cancellation-gate.json")
            if read(cancellation_path) != cancellation:
                raise ValueError("Cancellation gate summary mismatch")
            if cancellation["status"] != "pass":
                raise ValueError("Cancellation gate failed: " + "; ".join(cancellation["failures"]))
            summary["cancellation"] = cancellation
        except Exception as exc:
            failures.append(str(exc))
        try:
            quality_path = evidence / "quality.jsonl"
            if not quality_path.is_file() or quality_path.is_symlink():
                raise ValueError("Missing quality.jsonl")
            quality = quality_summary(rows(quality_path), resolved_sampler, profile)
            quality_gate_path = evidence / "quality-gate.json"
            if not quality_gate_path.is_file() or quality_gate_path.is_symlink():
                raise ValueError("Missing quality-gate.json")
            if read(quality_gate_path) != quality:
                raise ValueError("Quality gate summary mismatch")
            if quality["status"] != "pass":
                raise ValueError("Quality gate failed: " + "; ".join(quality["failures"]))
            summary["quality"] = quality
        except Exception as exc:
            failures.append(str(exc))
    else:
        failures.append("Cannot validate requests without a valid sampler")

    if draft_summary is not None:
        try:
            graphs_path = evidence / "graphs.json"
            if not graphs_path.is_file() or graphs_path.is_symlink():
                raise ValueError("Missing graphs.json")
            graphs = validate_long_graphs(
                evidence, profile, plan_entries(profile), draft_summary, read(graphs_path)
            )
            summary["graphs"] = graphs
        except Exception as exc:
            failures.append(str(exc))
    else:
        failures.append("Cannot validate graph replay evidence without draft evidence")

    memory_summary = None
    if identity_summary is not None:
        try:
            memory_path = evidence / "memory.json"
            if not memory_path.is_file() or memory_path.is_symlink():
                raise ValueError("Missing memory.json")
            bdfs = core.placement_bdf_map(identity_summary["placements"])
            device_bytes = {rank: item["bytes"] for rank, item in enumerate(identity_summary["devices"])}
            memory_summary = core.validate_memory(evidence, read(memory_path), bdfs, device_bytes)
            summary["memory"] = memory_summary
            if memory_summary["available"] is False:
                warnings.append(f"per-rank HBM mapping unavailable: {memory_summary['reason']}")
        except Exception as exc:
            failures.append(str(exc))
    else:
        failures.append("Cannot validate memory evidence without valid identity")

    if identity_summary is not None and memory_summary is not None and draft_summary is not None:
        try:
            capacity = validate_long_capacity(
                evidence, identity_summary, memory_summary, draft_summary, profile
            )
            summary["capacity"] = capacity
        except Exception as exc:
            failures.append(str(exc))
    else:
        failures.append("Cannot validate capacity/retention evidence without identity, memory and draft")

    if identity_summary is not None and resolved_sampler is not None:
        try:
            rollback = validate_long_rollback(
                evidence / "rollback", resolved_sampler, identity_summary["model"], identity_summary
            )
            summary["rollback"] = rollback
        except Exception as exc:
            failures.append(str(exc))
        if resolved_sampler == "probabilistic":
            try:
                path = evidence / "request-validation.json"
                if not path.is_file() or path.is_symlink():
                    raise ValueError("Missing request-validation.json")
                validation = core.validate_request_validation_record(
                    read(path), profile.name, "probabilistic"
                )
                summary["request_validation"] = {
                    "status": validation["status"],
                    "profile": validation["profile"],
                    "sampler": validation["sampler"],
                    "case_count": validation["case_count"],
                }
            except Exception as exc:
                failures.append(str(exc))
    else:
        failures.append("Cannot validate rollback evidence without valid identity")

    passed = not failures
    action = "qualify-256k-shared-tp2" if passed else "reject"
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE,
        "profile": PROFILE_NAME,
        "sampler": resolved_sampler,
        "tp": TP,
        "status": "pass" if passed else "fail",
        "action": action,
        "device_result": {
            "status": "pass" if passed else "fail",
            "action": action,
            "qualified": passed,
            "scope": "MI210 TP2 256k-shared long-context evidence gate",
            "basis": "Offline recomputation from recorded raw and saved evidence; review itself performs no device execution.",
        },
        "non_results": list(NON_RESULTS),
        "summary": summary,
        "warnings": sorted(set(warnings)),
        "failures": failures,
    }


def review_attempt(attempt, profile_name=PROFILE_NAME, sampler=None, tp=TP):
    """Compatibility wrapper with the parked long review signature."""
    return review_long_attempt(attempt, sampler=sampler, profile_name=profile_name, tp=tp)


def validate_long_worker_files(evidence_dir, identity_summary, tp=TP):
    if type(tp) is not int or tp != TP:
        raise ValueError("Expected TP2")
    sampler = identity_summary.get("sampler") if isinstance(identity_summary, dict) else None
    if sampler not in SAMPLERS:
        raise ValueError("Missing sampler for worker validation")
    return validate_long_worker_evidence(evidence_dir, sampler, identity_summary)


def validate_long_receipts(evidence_dir, sampler, tp, identity_summary):
    if type(tp) is not int or tp != TP:
        raise ValueError("Expected TP2")
    return validate_long_worker_evidence(evidence_dir, sampler, identity_summary)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="Run one MI210 TP2 256K shared-profile long-context attempt")
    run_parser.add_argument("--profile", choices=(PROFILE_NAME,), default=PROFILE_NAME)
    run_parser.add_argument("--sampler", choices=SAMPLERS, required=True)
    run_parser.add_argument("--tp", type=int, choices=TP_SIZES, default=TP)
    run_parser.add_argument("--model", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    review_parser = sub.add_parser(
        "review", help="Review one 256K shared-profile TP2 attempt offline without torch or vLLM"
    )
    review_parser.add_argument("--profile", choices=(PROFILE_NAME,), default=PROFILE_NAME)
    review_parser.add_argument("--sampler", choices=SAMPLERS)
    review_parser.add_argument("--tp", type=int, choices=TP_SIZES, default=TP)
    review_parser.add_argument("--attempt", type=Path, required=True)
    review_parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        validate_selection(args.profile, args.sampler if args.command == "run" else "greedy", args.tp)
    except ValueError as exc:
        parser.error(str(exc))
    if args.command == "run":
        return run_long(args.profile, args.sampler, args.tp, os.fspath(args.model), args.output)
    result = review_long_attempt(args.attempt, sampler=args.sampler, profile_name=args.profile, tp=args.tp)
    target = args.output
    if target is None:
        _, attempt_root = core.resolve_evidence(args.attempt)
        target = attempt_root / "review.json"
    return core._emit(result, target)


if __name__ == "__main__":
    sys.exit(main())
