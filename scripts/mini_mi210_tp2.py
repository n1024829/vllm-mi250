"""Fail-closed MI210 TP2 4K target-vs-DSpark qualification runner and reviewer.

This module is import-light: ``--help`` and ``review``/``compare`` never import
torch, vLLM or transformers. ``run`` lazily imports torch only while collecting
device identity and validating runtime pins. No device result is claimed by
the offline contracts, CPU tests or a review alone.

CLI:
  python -m scripts.mini_mi210_tp2 run --sampler greedy|probabilistic \
      --order ab|ba|both --model /model --output /evidence
  python -m scripts.mini_mi210_tp2 review --attempt ATTEMPT [--attempt ATTEMPT ...] \
      [--sampler greedy|probabilistic] [--output review.json]
  python -m scripts.mini_mi210_tp2 compare --attempt ATTEMPT --attempt ATTEMPT \
      [--output comparison.json]
  python -m scripts.mini_mi210_tp2 tp1-run --model /model --output /evidence/tp1
  python -m scripts.mini_mi210_tp2 tp1-review --attempt /evidence/tp1 \
      [--output review.json]
  python -m scripts.mini_mi210_tp2 run-long --sampler greedy|probabilistic \
      [--profile 256k-shared] [--tp 2] --model /model --output /evidence
  python -m scripts.mini_mi210_tp2 review-long --attempt ATTEMPT \
      [--profile 256k-shared] [--tp 2] [--sampler greedy|probabilistic] [--output review.json]
  python -m scripts.mini_mi210_tp2 run-paired --profile 4k|256k-shared \
      --order ab|ba|both --model /model --output /evidence [--applications FILE]
  python -m scripts.mini_mi210_tp2 review-paired --profile 4k|256k-shared \
      --attempt ATTEMPT [--attempt ATTEMPT ...] [--owner-waiver FILE] [--output review.json]

The ``run-long``/``review-long`` commands cover the explicit MI210 TP2
``256k-shared`` long-context contract implemented in
``scripts/mini_mi210_tp2_long.py``; see ``scripts/mini-mi210-tp2-long.sh`` for
the dedicated batch payload.

The runner requires an exclusive MI210 Slurm allocation on one node with
exactly two allocated GPUs, unique GPU IDs and no ``--mem`` request. Observed
``/proc/meminfo`` and cgroup memory entitlement is recorded instead of Slurm
memory values. The shell wrapper ``scripts/mini-mi210-tp2.sh`` is a batch
payload only: it performs allocation/artifact preflight and never submits or
retries jobs. Review evidence with two launch orders (``ab`` and ``ba``), either
inside one attempt or by passing two attempts to ``review``/``compare``.

The TP1 regression mode preserves the single-MI210-GPU teacher gap ``<0.02``
nat and 4K greedy parity controls via the existing Mini helpers. Actual device
runs remain outside the CPU/offline contract.
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from vllm_cdna2 import catalog, runtime, serve, telemetry
from vllm_cdna2.io import append, digest, read, rows, save, save_rows, sha
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2_mini import draft_evidence, mini_long, mini_profiles
from vllm_cdna2.models.inkling2_mini import dspark_observe as obs
from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint

SCHEMA_VERSION = 1
GATE = "mi210-tp2-4k"
TP = 2
PARTITION = "MI210"
PROFILE = "4k"
MODEL_LENGTH = 4096
SAMPLERS = ("greedy", "probabilistic")
ORDERS = {"ab": ("target", "dspark"), "ba": ("dspark", "target")}
PROMPT_LENGTH = 1024
CAP_LENGTH = 64
PARITY_CAP = 32
REQUEST_SEED = 7
SEEDS = {"c1": 33701, "c2-0": 33702, "c2-1": 33703, "parity": 33704}
PLAN_ORDER = ("c1", "c2-0", "c2-1", "parity")
PHASES = {"c1": "measured-0", "c2": "measured-1", "parity": "measured-2"}
STARTUP_TIMEOUT_SECONDS = 900.0
REQUEST_TIMEOUT_SECONDS = 1800.0
GRAPH_DRAIN_SECONDS = 12.0
PROCESS_TERM_TIMEOUT_SECONDS = 30.0
PROCESS_KILL_TIMEOUT_SECONDS = 10.0
C1_DECODE_MIN_TPS = 50.0
C2_AGGREGATE_MIN_TPS = 80.0
SPEEDUP_MIN = 1.3
TEACHER_GAP_LIMIT = 0.02

PINNED_REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
PINNED_TARGET_SHA256 = "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"
PINNED_MTP_SHA256 = "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2"
TARGET_WEIGHT = "model-00001-of-00001.safetensors"
MTP_WEIGHT = "mtp.safetensors"
EXPECTED_GPU_COUNT = TP
KV_COUNTS = {"full": 8, "local": 40, "draft": 3, "conv": 48}
PAGE_BYTES = 64 * 1024

HEX40 = re.compile(r"^[0-9a-f]{40}$")
HEX64 = re.compile(r"^[0-9a-f]{64}$")
BDF_RE = re.compile(r"^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7]$")
BDF_SEARCH = re.compile(r"([0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7])")
ALLOCATION_KEYS = (
    "SLURM_JOB_ID",
    "SLURM_JOB_PARTITION",
    "SLURM_JOB_NUM_NODES",
    "SLURM_NNODES",
    "SLURMD_NODENAME",
    "SLURM_GPUS_ON_NODE",
    "SLURM_JOB_GPUS",
    "SLURM_STEP_GPUS",
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)
OPTIONAL_MASK_KEYS = (
    "SLURM_STEP_GPUS",
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "CUDA_VISIBLE_DEVICES",
    "GPU_DEVICE_ORDINAL",
)
MEMORY_REQUEST_KEYS = ("SLURM_MEM_PER_NODE", "SLURM_MEM_PER_CPU", "SLURM_MEM_PER_GPU")
PROVENANCE_KEYS = {
    "head_sha": ("HEAD_SHA", HEX40),
    "source_sha256": ("SOURCE_SHA256", HEX64),
    "sif_sha256": ("SIF_SHA256", HEX64),
    "wheel_sha256": ("WHEEL_SHA256", HEX64),
}
PINNED_SERVER_ENV = dict(mini_long.PINNED_SERVER_ENV)
FORBIDDEN_SERVER_ENV = tuple(dict.fromkeys((*mini_long.FORBIDDEN_SERVER_ENV, "VLLM_CDNA2_MINI_PROFILE")))
SELECTED_ENV_KEYS = tuple(
    dict.fromkeys((*PINNED_SERVER_ENV, "VLLM_CDNA2_EVIDENCE_DIR", "ROCR_VISIBLE_DEVICES"))
)
FORBIDDEN_TOKEN_ARRAY_KEYS = frozenset(
    {
        "prompt_token_ids",
        "output_token_ids",
        "input_ids",
        "token_ids",
        "generated_token_ids",
        "prompt_ids",
        "output_ids",
        "generated_ids",
        "prompt_token_arrays",
        "output_token_arrays",
    }
)
REQUEST_ROW_KEYS = frozenset(
    {
        "case",
        "cohort",
        "concurrency",
        "slot",
        "recipe",
        "prompt_tokens",
        "prompt_sha256",
        "cap",
        "completion_tokens",
        "finish_reason",
        "status",
        "timings",
        "output_sha256",
        "model",
        "temperature",
        "seed",
        "ignore_eos",
        "stream",
        "first_event_tokens",
        "token_events",
        "error",
        "http_status",
        "phase",
    }
)
TIMING_KEYS = frozenset({"start", "first", "last", "end", "ttft_s", "decode_s", "elapsed_s", "decode_tps"})
DRAFT_ROOT_FILES = (
    "draft.json",
    "joint.json",
    "draft-calls.jsonl",
    "draft-worker.jsonl",
    "draft-execution.json",
    "snapshot.json",
    "draft-checkpoint.json",
    "verifier-routes.jsonl",
    "draft-observe.json",
    "draft-phase.json",
    "draft-schedule.jsonl",
)
NON_RESULTS = [
    "Offline review checks recorded evidence only; no device performance, capacity or quality result "
    "beyond this attempt is implied.",
    "No serving default or configs/ change is established by this qualification attempt.",
]
TP1_NON_RESULTS = [
    "TP1 regression controls cover only one allocated MI210 GPU; they are not a TP2 or performance claim."
]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def assert_no_token_arrays(value, path="evidence"):
    if isinstance(value, dict):
        for key, item in value.items():
            name = str(key)
            if name in FORBIDDEN_TOKEN_ARRAY_KEYS or name.endswith("_token_ids"):
                raise ValueError(f"Forbidden prompt or output token array in evidence: {path}.{name}")
            assert_no_token_arrays(item, f"{path}.{name}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            assert_no_token_arrays(item, f"{path}[{index}]")
    return True


def assert_no_token_arrays_file(path):
    path = Path(path)
    if path.suffix not in (".json", ".jsonl"):
        return True
    raw = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        value = json.loads(raw)
    else:
        value = [json.loads(line) for line in raw.splitlines() if line.strip()]
    return assert_no_token_arrays(value, str(path))


LOCAL_PATH_RE = re.compile(r"(?:/home/|/Users/|[A-Za-z]:\\\\Users\\\\)")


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


# ---------------------------------------------------------------------------
# Shared live invalid-request rejection gate for probabilistic serving.


REQUEST_VALIDATION_GATE = "mi210-tp2-request-validation"
REQUEST_VALIDATION_PROFILES = ("4k", "256k-shared")
REQUEST_VALIDATION_CASE_SPECS = (
    ("temperature-0", "temperature", {"temperature": 0.0}),
    ("temperature-0.5", "temperature", {"temperature": 0.5}),
    ("top-p-0.9", "top_p", {"top_p": 0.9}),
    ("top-k-10", "top_k", {"top_k": 10}),
    ("logit-bias", "logit_bias", {"logit_bias": {"0": 1.0}}),
    ("bad-words", "bad_words", {"bad_words": ["bad"]}),
    (
        "structured-outputs",
        "structured_outputs",
        {"structured_outputs": {"choice": ["yes", "no"]}},
    ),
)
REQUEST_VALIDATION_MODEL = mini_long.MODEL_NAME
REQUEST_VALIDATION_HTTP_STATUSES = frozenset({400, 422})
REQUEST_VALIDATION_CATEGORIES = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "logit_bias",
        "bad_words",
        "structured_outputs",
        "sampling-policy",
    }
)
REQUEST_VALIDATION_ROW_KEYS = frozenset(
    {
        "case",
        "field",
        "request_sha256",
        "http_status",
        "rejected",
        "error_category",
        "error_sha256",
        "completion_token_events",
    }
)
REQUEST_VALIDATION_KEYS = frozenset(
    {
        "schema_version",
        "gate",
        "profile",
        "tp",
        "sampler",
        "request_model",
        "request_seed",
        "cases",
        "case_count",
        "all_rejected",
        "health_after",
        "zero_completion_token_events",
        "slot_admissions_during_validation",
        "zero_slot_admissions",
        "status",
    }
)
REQUEST_VALIDATION_SEED = 352
REQUEST_VALIDATION_PROMPT = mini_long.PromptRecipe(seed=352001, length=16)


def request_validation_cases():
    return [
        {"case": case, "field": field, "override": dict(override)}
        for case, field, override in REQUEST_VALIDATION_CASE_SPECS
    ]


def request_validation_body(case, model=None, seed=REQUEST_VALIDATION_SEED):
    # ``model`` is a legacy compatibility argument only: invalid-request bodies
    # always target the server's served model name, never a checkpoint path.
    detail = next((item for item in request_validation_cases() if item["case"] == case), None)
    if detail is None:
        raise ValueError(f"Unknown request-validation case: {case!r}")
    prompt = mini_long.recipe_tokens(REQUEST_VALIDATION_PROMPT)
    body = {
        "model": REQUEST_VALIDATION_MODEL,
        "prompt": prompt,
        "max_tokens": 4,
        "temperature": 1.0,
        "top_p": 1.0,
        "top_k": -1,
        "seed": seed,
        "ignore_eos": True,
        "stream": True,
        "add_special_tokens": False,
        "skip_special_tokens": False,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    body.update(detail["override"])
    return detail["case"], detail["field"], body


def _validation_error_category(field, text):
    lowered = text.lower()
    aliases = {
        "temperature": ("temperature",),
        "top_p": ("top_p", "top-p", "top p"),
        "top_k": ("top_k", "top-k", "top k"),
        "logit_bias": ("logit_bias", "logit bias"),
        "bad_words": ("bad_words", "bad words"),
        "structured_outputs": ("structured_outputs", "structured outputs"),
    }
    if any(alias in lowered for alias in aliases.get(field, (field,))):
        return field
    for candidate, names in aliases.items():
        if any(alias in lowered for alias in names):
            return candidate
    if any(
        word in lowered
        for word in ("sampling", "probabilistic", "requires", "unsupported", "not support", "validation")
    ):
        return "sampling-policy"
    return None


def _validation_http_case(base, body, field, timeout=60.0):
    import urllib.error
    import urllib.request

    request = urllib.request.Request(
        base + "/v1/completions",
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    token_events = 0
    status = None
    error_bytes = b""
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            status = getattr(response, "status", 200)
            raw_lines = []
            for line in response:
                raw_lines.append(line)
                if len(b"".join(raw_lines)) > 8192:
                    raw_lines = raw_lines[-16:]
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    continue
                try:
                    chunk = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue
                for choice in chunk.get("choices", []):
                    if not isinstance(choice, dict):
                        continue
                    if choice.get("token_ids"):
                        token_events += 1
                    elif isinstance(choice.get("text"), str) and choice["text"]:
                        token_events += 1
            if status is not None and not 200 <= status < 300:
                error_bytes = b"".join(raw_lines)
    except urllib.error.HTTPError as exc:
        status = exc.code
        try:
            error_bytes = exc.read() or b""
        except Exception:
            error_bytes = b""
    except Exception as exc:
        error_bytes = f"{type(exc).__name__}: {exc}".encode("utf-8", "replace")
    text = error_bytes.decode("utf-8", "replace")
    category = _validation_error_category(field, text) if status in REQUEST_VALIDATION_HTTP_STATUSES else None
    category_ok = category in (field, "sampling-policy")
    return {
        "http_status": status,
        "completion_token_events": token_events,
        "rejected": (
            type(status) is int
            and status in REQUEST_VALIDATION_HTTP_STATUSES
            and token_events == 0
            and category_ok
        ),
        "error_category": category,
        "error_sha256": hashlib.sha256(error_bytes).hexdigest() if error_bytes else None,
    }


def _admitted_slot_count(schedule_dir):
    schedule_path = Path(schedule_dir) / obs.SCHEDULE
    if not schedule_path.is_file() or schedule_path.is_symlink():
        return None
    count = 0
    for event in rows(schedule_path):
        if not isinstance(event, dict) or event.get("returned"):
            continue
        for slot in event.get("slots", []):
            if isinstance(slot, dict) and slot.get("admitted"):
                count += 1
    return count


def build_request_validation_record(
    profile,
    sampler,
    outcomes,
    *,
    health_http_status,
    slot_admissions_during_validation,
    request_seed=REQUEST_VALIDATION_SEED,
):
    if profile not in REQUEST_VALIDATION_PROFILES:
        raise ValueError(f"Unsupported request-validation profile: {profile!r}")
    if sampler != "probabilistic":
        raise ValueError("Request validation applies only to probabilistic serving")
    expected = request_validation_cases()
    if not isinstance(outcomes, list) or len(outcomes) != len(expected):
        raise ValueError("Incomplete request-validation outcomes")
    cases = []
    for expected_case, outcome in zip(expected, outcomes, strict=True):
        if not isinstance(outcome, dict):
            raise ValueError("Malformed request-validation outcome")
        status = outcome.get("http_status")
        if status is not None and (type(status) is not int or not 100 <= status <= 599):
            raise ValueError("Invalid request-validation HTTP status")
        token_events = outcome.get("completion_token_events")
        if type(token_events) is not int or token_events < 0:
            raise ValueError("Invalid request-validation token events")
        category = outcome.get("error_category")
        if category is not None and category not in REQUEST_VALIDATION_CATEGORIES:
            raise ValueError("Invalid request-validation error category")
        error_sha = outcome.get("error_sha256")
        if error_sha is not None and (not isinstance(error_sha, str) or HEX64.fullmatch(error_sha) is None):
            raise ValueError("Invalid request-validation error digest")
        # The request digest covers the compact request recipe/controls, never raw tokens.
        request_sha = digest(
            {
                "case": expected_case["case"],
                "field": expected_case["field"],
                "override": expected_case["override"],
                "model": REQUEST_VALIDATION_MODEL,
                "prompt_sha256": mini_long.recipe_digest(REQUEST_VALIDATION_PROMPT),
                "seed": request_seed,
            }
        )
        category_ok = category in (expected_case["field"], "sampling-policy")
        rejected = (
            outcome.get("rejected") is True
            and type(status) is int
            and status in REQUEST_VALIDATION_HTTP_STATUSES
            and token_events == 0
            and category_ok
        )
        cases.append(
            {
                "case": expected_case["case"],
                "field": expected_case["field"],
                "request_sha256": request_sha,
                "http_status": status,
                "rejected": rejected,
                "error_category": category,
                "error_sha256": error_sha,
                "completion_token_events": token_events,
            }
        )
    health_ok = health_http_status == 200
    all_rejected = all(item["rejected"] for item in cases)
    zero_tokens = all(item["completion_token_events"] == 0 for item in cases)
    zero_slots = slot_admissions_during_validation == 0
    passed = all_rejected and zero_tokens and zero_slots and health_ok
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": REQUEST_VALIDATION_GATE,
        "profile": profile,
        "tp": TP,
        "sampler": sampler,
        "request_model": REQUEST_VALIDATION_MODEL,
        "request_seed": request_seed,
        "cases": cases,
        "case_count": len(cases),
        "all_rejected": all_rejected,
        "health_after": {"http_status": health_http_status, "ok": health_ok},
        "zero_completion_token_events": zero_tokens,
        "slot_admissions_during_validation": slot_admissions_during_validation,
        "zero_slot_admissions": zero_slots,
        "status": "pass" if passed else "fail",
    }


def run_request_validation(
    base,
    profile,
    sampler,
    *,
    schedule_dir=None,
    model=None,
    seed=REQUEST_VALIDATION_SEED,
    timeout=60.0,
):
    if sampler != "probabilistic":
        raise ValueError("Request validation applies only to probabilistic serving")
    if profile not in REQUEST_VALIDATION_PROFILES:
        raise ValueError(f"Unsupported request-validation profile: {profile!r}")
    before = None
    if schedule_dir is not None:
        before = _admitted_slot_count(schedule_dir)
        if before is None:
            raise ValueError("Missing DSpark scheduler schedule for request-validation gate")
    outcomes = []
    for case in request_validation_cases():
        _, field, body = request_validation_body(case["case"], seed=seed)
        outcome = _validation_http_case(base, body, field, timeout=timeout)
        outcomes.append(outcome)
    after = _admitted_slot_count(schedule_dir) if schedule_dir is not None else before
    if before is not None and after is not None:
        admissions = max(0, after - before)
    else:
        admissions = 0 if all(item["completion_token_events"] == 0 for item in outcomes) else 1
    health_status = None
    try:
        request = urllib.request.Request(base + "/health")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            health_status = getattr(response, "status", 200)
    except urllib.error.HTTPError as exc:
        health_status = exc.code
    except Exception:
        health_status = None
    record = build_request_validation_record(
        profile,
        sampler,
        outcomes,
        health_http_status=health_status,
        slot_admissions_during_validation=admissions,
        request_seed=seed,
    )
    if record["status"] == "pass":
        validate_request_validation_record(record, profile, sampler)
    return record


def validate_request_validation_record(record, profile, sampler, path="request-validation.json"):
    if profile not in REQUEST_VALIDATION_PROFILES:
        raise ValueError(f"Unsupported request-validation profile: {profile!r}")
    if sampler != "probabilistic":
        raise ValueError("Request validation applies only to probabilistic serving")
    if not isinstance(record, dict):
        raise ValueError(f"Missing {path}")
    assert_clean_evidence_value(record, path)
    if set(record) != REQUEST_VALIDATION_KEYS:
        missing = sorted(REQUEST_VALIDATION_KEYS - set(record))
        extra = sorted(set(record) - REQUEST_VALIDATION_KEYS)
        raise ValueError(f"Request-validation schema mismatch: missing={missing}, extra={extra}")
    if (
        record.get("schema_version") != SCHEMA_VERSION
        or record.get("gate") != REQUEST_VALIDATION_GATE
        or record.get("profile") != profile
        or record.get("tp") != TP
        or record.get("sampler") != sampler
    ):
        raise ValueError("Request-validation profile, sampler or TP mismatch")
    if record.get("request_model") != REQUEST_VALIDATION_MODEL:
        raise ValueError("Request-validation request model mismatch")
    if type(record.get("request_seed")) is not int or record["request_seed"] < 0:
        raise ValueError("Invalid request-validation seed")
    cases = record.get("cases")
    expected = request_validation_cases()
    if not isinstance(cases, list) or len(cases) != len(expected):
        raise ValueError("Missing request-validation cases")
    if record.get("case_count") != len(expected):
        raise ValueError("Request-validation case count mismatch")
    if record.get("all_rejected") is not True:
        raise ValueError("Request-validation requests were not all rejected")
    health = record.get("health_after")
    if health != {"http_status": 200, "ok": True}:
        raise ValueError("Server health was not 200 after invalid requests")
    if record.get("zero_completion_token_events") is not True:
        raise ValueError("Request-validation emitted completion tokens")
    if (
        type(record.get("slot_admissions_during_validation")) is not int
        or record["slot_admissions_during_validation"] != 0
        or record.get("zero_slot_admissions") is not True
    ):
        raise ValueError("Request-validation admitted server slots")
    if record.get("status") != "pass":
        raise ValueError("Request-validation status is not pass")
    for expected_case, row in zip(expected, cases, strict=True):
        if not isinstance(row, dict) or set(row) != REQUEST_VALIDATION_ROW_KEYS:
            raise ValueError("Malformed request-validation case record")
        if row.get("case") != expected_case["case"] or row.get("field") != expected_case["field"]:
            raise ValueError("Request-validation case order or field mismatch")
        if not isinstance(row.get("request_sha256"), str) or HEX64.fullmatch(row["request_sha256"]) is None:
            raise ValueError("Invalid request-validation request digest")
        if (
            type(row.get("http_status")) is not int
            or row["http_status"] not in REQUEST_VALIDATION_HTTP_STATUSES
        ):
            raise ValueError(f"Request-validation status for {row['case']} is not a 400/422 rejection")
        if row.get("rejected") is not True:
            raise ValueError(f"Request-validation case {row['case']} was not rejected")
        category = row.get("error_category")
        if category not in REQUEST_VALIDATION_CATEGORIES:
            raise ValueError(f"Invalid request-validation error category for {row['case']}")
        if category not in (expected_case["field"], "sampling-policy"):
            raise ValueError(f"Unexpected request-validation error category for {row['case']}")
        if not isinstance(row.get("error_sha256"), str) or HEX64.fullmatch(row["error_sha256"]) is None:
            raise ValueError(f"Missing request-validation error digest for {row['case']}")
        if type(row.get("completion_token_events")) is not int or row["completion_token_events"] != 0:
            raise ValueError(f"Request-validation case {row['case']} emitted completion tokens")
    return record


# ---------------------------------------------------------------------------
# Allocation, provenance, observed memory and device placement.


def parse_gpu_mask(value, count=EXPECTED_GPU_COUNT):
    if not isinstance(value, str) or not value or value.strip() != value:
        raise ValueError("Malformed GPU mask")
    parts = value.split(",")
    if any(re.fullmatch(r"[0-7]", part) is None for part in parts):
        raise ValueError("Malformed GPU mask")
    ids = tuple(int(part) for part in parts)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate GPU mask entry")
    if count is not None and len(ids) != count:
        raise ValueError("Unexpected GPU count in mask")
    return ids


def allocation_environment(environment):
    env = {}
    for key in ALLOCATION_KEYS:
        if key in environment:
            env[key] = environment[key]
        elif key == "ROCR_VISIBLE_DEVICES":
            mask = environment.get("SLURM_JOB_GPUS")
            if not isinstance(mask, str) or not mask:
                raise ValueError("Missing SLURM_JOB_GPUS for effective ROCr visibility")
            env[key] = mask
    return env


def export_effective_rocr(environment, allocation):
    if "ROCR_VISIBLE_DEVICES" not in environment:
        environment["ROCR_VISIBLE_DEVICES"] = allocation["env"]["ROCR_VISIBLE_DEVICES"]


def allocation_error(environment, hostname=None):
    if hostname is None:
        hostname = socket.gethostname().split(".")[0]
    if not re.fullmatch(r"[1-9][0-9]*", str(environment.get("SLURM_JOB_ID", ""))):
        return "Expected allocated Slurm job ID"
    if environment.get("SLURM_JOB_PARTITION") != PARTITION:
        return "Expected an allocated MI210 partition"
    if "SLURM_JOB_NUM_NODES" not in environment and "SLURM_NNODES" not in environment:
        return "Expected one allocated node"
    for key in ("SLURM_JOB_NUM_NODES", "SLURM_NNODES"):
        if key in environment and environment[key] != "1":
            return "Expected one allocated node"
    if not isinstance(hostname, str) or not hostname.strip():
        return "Missing allocated node hostname"
    slurm_node = environment.get("SLURMD_NODENAME")
    if slurm_node is not None and slurm_node.split(".")[0] != hostname:
        return "Node hostname differs from SLURMD_NODENAME"
    for key in MEMORY_REQUEST_KEYS:
        if key in environment:
            return "Do not request --mem; record observed memory instead"
    if environment.get("SLURM_GPUS_ON_NODE") != str(EXPECTED_GPU_COUNT):
        on_node = environment.get("SLURM_GPUS_ON_NODE")
        return f"Expected two allocated GPUs: got {on_node!r}, expected '2'"
    job_mask = environment.get("SLURM_JOB_GPUS")
    try:
        ids = parse_gpu_mask(job_mask, EXPECTED_GPU_COUNT)
    except ValueError:
        return (
            "Expected two-GPU Slurm job mask and unchanged visibility: "
            f"got SLURM_JOB_GPUS={job_mask!r}, expected two unique GPU IDs in 0..7"
        )
    for key in OPTIONAL_MASK_KEYS:
        if key not in environment:
            continue
        value = environment[key]
        try:
            optional = parse_gpu_mask(value, EXPECTED_GPU_COUNT)
        except ValueError:
            return (
                f"Ambiguous or narrowed {key} mask: got {value!r}, expected {job_mask!r} (two unique GPU IDs)"
            )
        if optional != ids:
            return f"Ambiguous or narrowed {key} mask: got {value!r}, expected {job_mask!r}"
    return None


def validate_allocation(environment, hostname=None):
    if hostname is None:
        hostname = socket.gethostname().split(".")[0]
    error = allocation_error(environment, hostname)
    if error:
        raise ValueError(error)
    env = allocation_environment(environment)
    mask = env["SLURM_JOB_GPUS"]
    ids = parse_gpu_mask(mask, EXPECTED_GPU_COUNT)
    return {
        "job_id": env["SLURM_JOB_ID"],
        "partition": env["SLURM_JOB_PARTITION"],
        "hostname": hostname,
        "tp": TP,
        "gpu_count": EXPECTED_GPU_COUNT,
        "gpu_mask": mask,
        "gpu_ids": list(ids),
        "placement": [{"rank": rank, "gpu_id": gpu_id} for rank, gpu_id in enumerate(ids)],
        "env": env,
    }


def validate_provenance(environment):
    provenance = {}
    for field, (key, pattern) in PROVENANCE_KEYS.items():
        value = environment.get(key, "")
        if pattern.fullmatch(value) is None:
            raise ValueError(f"Missing or invalid {key}")
        provenance[field] = value
    return provenance


def parse_meminfo(text):
    values = {}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, rest = line.split(":", 1)
        parts = rest.strip().split()
        if not parts:
            continue
        try:
            number = int(parts[0])
        except ValueError:
            continue
        if len(parts) > 1 and parts[1].lower() == "kb":
            number *= 1024
        values[key.strip()] = number
    for key in ("MemTotal", "MemFree", "MemAvailable"):
        if key not in values or type(values[key]) is not int or values[key] <= 0:
            raise ValueError(f"Missing or invalid {key} in /proc/meminfo")
    if values["MemAvailable"] > values["MemTotal"] or values["MemFree"] > values["MemTotal"]:
        raise ValueError("Invalid /proc/meminfo values")
    return {
        "source": "/proc/meminfo",
        "MemTotal": values["MemTotal"],
        "MemFree": values["MemFree"],
        "MemAvailable": values["MemAvailable"],
    }


def _read_int(path):
    try:
        value = Path(path).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if value == "max":
        return "max"
    if not re.fullmatch(r"[0-9]+", value):
        return None
    return int(value)


def parse_cgroup_memory(root=Path("/")):
    root = Path(root)
    candidates = (
        (2, root / "sys/fs/cgroup", root / "sys/fs/cgroup/memory.max", root / "sys/fs/cgroup/memory.current"),
        (
            1,
            root / "sys/fs/cgroup/memory",
            root / "sys/fs/cgroup/memory/memory.limit_in_bytes",
            root / "sys/fs/cgroup/memory/memory.usage_in_bytes",
        ),
    )
    for version, directory, limit_path, usage_path in candidates:
        limit = _read_int(limit_path)
        usage = _read_int(usage_path)
        if limit is None or usage is None or usage == "max":
            continue
        if limit != "max" and limit <= 0:
            raise ValueError("Invalid cgroup memory limit")
        if usage < 0:
            raise ValueError("Invalid cgroup memory usage")
        return {
            "version": version,
            "path": "/" + directory.relative_to(root).as_posix(),
            "limit": limit,
            "limit_bytes": None if limit == "max" else limit,
            "usage_bytes": usage,
        }
    raise ValueError("Missing observed cgroup memory entitlement")


def collect_memory_entitlement(root=Path("/")):
    root = Path(root)
    try:
        meminfo_text = (root / "proc/meminfo").read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError("Missing observed /proc/meminfo") from exc
    cgroup = parse_cgroup_memory(root)
    if cgroup["limit_bytes"] is not None and cgroup["usage_bytes"] > cgroup["limit_bytes"]:
        raise ValueError("Observed cgroup memory usage exceeds limit")
    return {
        "schema_version": SCHEMA_VERSION,
        "meminfo": parse_meminfo(meminfo_text),
        "cgroup": cgroup,
        "slurm_memory_recorded": False,
    }


def validate_memory_entitlement(record):
    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Missing or malformed observed memory entitlement")
    if record.get("slurm_memory_recorded") is not False:
        raise ValueError("Observed memory entitlement must not use Slurm memory values")
    meminfo = record.get("meminfo")
    if not isinstance(meminfo, dict) or meminfo.get("source") != "/proc/meminfo":
        raise ValueError("Missing observed /proc/meminfo record")
    for key in ("MemTotal", "MemFree", "MemAvailable"):
        value = meminfo.get(key)
        if type(value) is not int or value <= 0:
            raise ValueError(f"Invalid observed meminfo {key}")
    if meminfo["MemAvailable"] > meminfo["MemTotal"] or meminfo["MemFree"] > meminfo["MemTotal"]:
        raise ValueError("Inconsistent observed meminfo values")
    cgroup = record.get("cgroup")
    if not isinstance(cgroup, dict) or cgroup.get("version") not in (1, 2):
        raise ValueError("Missing observed cgroup memory entitlement")
    path = cgroup.get("path")
    if not isinstance(path, str) or not path.startswith("/sys/fs/cgroup"):
        raise ValueError("Invalid observed cgroup path")
    limit = cgroup.get("limit")
    limit_bytes = cgroup.get("limit_bytes")
    usage = cgroup.get("usage_bytes")
    if type(usage) is not int or usage < 0:
        raise ValueError("Invalid observed cgroup memory usage")
    if limit == "max":
        if limit_bytes is not None:
            raise ValueError("Unlimited cgroup memory must not record a byte limit")
    elif type(limit) is int and limit > 0 and limit_bytes == limit and usage <= limit:
        pass
    else:
        raise ValueError("Invalid observed cgroup memory limit")
    return {
        "mem_total_bytes": meminfo["MemTotal"],
        "mem_available_bytes": meminfo["MemAvailable"],
        "cgroup_version": cgroup["version"],
        "cgroup_limit_bytes": limit_bytes,
        "cgroup_usage_bytes": usage,
    }


def atomic_hostname():
    return socket.gethostname().split(".")[0]


def read_optional_text(path, limit=8 << 20):
    path = Path(path)
    try:
        if not path.is_file():
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) > limit:
        data = data[:limit]
    return data.decode("utf-8", "replace")


def collect_host_metadata():
    uname = platform.uname()
    cpuinfo = read_optional_text("/proc/cpuinfo")
    cpu_model = None
    if cpuinfo:
        match = re.search(r"(?m)^\s*(?:model name|Hardware)\s*:\s*(.+?)\s*$", cpuinfo)
        if match:
            cpu_model = match.group(1)
    amdgpu_version = read_optional_text("/sys/module/amdgpu/version", limit=4096)
    if amdgpu_version:
        amdgpu_version = amdgpu_version.strip() or None
    if not amdgpu_version and (modinfo := shutil.which("modinfo")):
        try:
            result = subprocess.run(
                [modinfo, "-F", "version", "amdgpu"], capture_output=True, timeout=15, check=False
            )
            if result.returncode == 0:
                amdgpu_version = result.stdout.decode("utf-8", "replace").strip() or None
        except (OSError, subprocess.SubprocessError):
            pass
    rocm_version = None
    for candidate in ("/opt/rocm/.info/version", "/opt/rocm/share/doc/rocm-version"):
        value = read_optional_text(candidate, limit=4096)
        if value and value.strip():
            rocm_version = value.strip()
            break
    return {
        "uname": {
            "sysname": uname.system,
            "nodename": uname.node,
            "release": uname.release,
            "version": uname.version,
            "machine": uname.machine,
        },
        "kernel_release": uname.release,
        "cpu_model": cpu_model,
        "amdgpu_driver_version": amdgpu_version,
        "rocm_version": rocm_version,
        "cpu_count": os.cpu_count(),
    }


def expected_build_identity(site_hash):
    return {
        "build_sha256": site_hash,
        "mini_fusion": None,
        "mini_expert_warps": 2,
        "mini_projection": "lut-32x128+lut-32x64",
        "mini_linear": read(catalog.DATA / "mini-mi210-linear.json"),
        "mini_decode_waves": 3,
    }


def collect_runtime_identity(torch, host_metadata):
    lock = runtime.runtime()
    installed = runtime.check_version()
    build = runtime.rocm_build()
    if installed != build:
        raise ValueError(f"Unexpected vLLM runtime build {installed}; expected {build}")
    if runtime.profile() != (True, None) or "VLLM_CDNA2_DSPARK_FUSION" in os.environ:
        raise ValueError("Start with the default unfused profile")
    site = runtime.site_hash()
    build_identity = runtime.build_identity()
    if build_identity != expected_build_identity(site):
        raise ValueError("Unexpected runtime build profile")
    return {
        "lock": lock,
        "check_version": installed,
        "rocm_build": build,
        "match": True,
        "site_hash": site,
        "build_identity": build_identity,
        "torch_version": str(torch.__version__),
        "hip_version": str(getattr(torch.version, "hip", None) or ""),
        "host": {
            "hostname": atomic_hostname(),
            "kernel_release": host_metadata["kernel_release"],
            "uname": host_metadata["uname"],
        },
        "hardware": {
            "cpu_model": host_metadata["cpu_model"],
            "cpu_count": host_metadata["cpu_count"],
            "amdgpu_driver_version": host_metadata["amdgpu_driver_version"],
            "rocm_version": host_metadata["rocm_version"],
        },
    }


def validate_runtime(record):
    if not isinstance(record, dict):
        raise ValueError("Missing runtime identity")
    try:
        expected_lock = runtime.runtime()
        expected_build = runtime.rocm_build()
        expected_site = runtime.site_hash()
    except Exception as exc:
        raise ValueError("Unable to load pinned runtime identity") from exc
    if record.get("lock") != expected_lock:
        raise ValueError("Runtime lock mismatch")
    installed = record.get("check_version")
    build = record.get("rocm_build")
    if not isinstance(installed, str) or not isinstance(build, str):
        raise ValueError("Missing vLLM runtime version")
    if installed != build or build != expected_build or record.get("match") is not True:
        raise ValueError("vLLM runtime build mismatch")
    site = record.get("site_hash")
    if not isinstance(site, str) or HEX64.fullmatch(site) is None or site != expected_site:
        raise ValueError("Site hash mismatch")
    if record.get("build_identity") != expected_build_identity(site):
        raise ValueError("Runtime build identity mismatch")
    torch_version = record.get("torch_version")
    hip_version = record.get("hip_version")
    if not isinstance(torch_version, str) or not torch_version.strip():
        raise ValueError("Missing torch version")
    if not isinstance(hip_version, str) or not hip_version.strip():
        raise ValueError("Missing HIP version")
    host = record.get("host")
    if not isinstance(host, dict) or not isinstance(host.get("hostname"), str) or not host["hostname"]:
        raise ValueError("Runtime host mismatch")
    if not isinstance(host.get("kernel_release"), str) or not host["kernel_release"].strip():
        raise ValueError("Missing kernel release")
    if not isinstance(host.get("uname"), dict):
        raise ValueError("Missing uname record")
    hardware = record.get("hardware")
    if not isinstance(hardware, dict):
        raise ValueError("Missing hardware record")
    if not isinstance(hardware.get("cpu_model"), str) or not hardware["cpu_model"].strip():
        raise ValueError("Missing CPU model")
    driver = hardware.get("amdgpu_driver_version")
    if not isinstance(driver, str) or not driver.strip():
        raise ValueError("Missing amdgpu driver version")
    rocm_version = hardware.get("rocm_version")
    if rocm_version is not None and not isinstance(rocm_version, str):
        raise ValueError("Malformed ROCm version")
    return {
        "lock_vllm": expected_lock["vllm"],
        "lock_rocm": expected_lock["rocm"],
        "check_version": installed,
        "rocm_build": build,
        "site_hash": site,
        "torch_version": torch_version,
        "hip_version": hip_version,
        "hostname": host["hostname"],
        "amdgpu_driver_version": driver,
        "rocm_version": rocm_version,
    }


def _model_assets():
    item = catalog.models()[catalog.MINI]
    files = {entry["name"]: entry for entry in item["files"]}
    return item, files


def verify_checkpoint(model):
    root = Path(model)
    if not root.is_dir():
        raise ValueError("Missing model snapshot directory")
    item, files = _model_assets()
    if item["revision"] != PINNED_REVISION:
        raise ValueError("Unexpected locked Mini revision")
    if files[TARGET_WEIGHT]["sha256"] != PINNED_TARGET_SHA256:
        raise ValueError("Unexpected locked target weight SHA-256")
    if files[MTP_WEIGHT]["sha256"] != PINNED_MTP_SHA256:
        raise ValueError("Unexpected locked MTP weight SHA-256")
    target = root / TARGET_WEIGHT
    mtp = root / MTP_WEIGHT
    for path in (target, mtp):
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing regular checkpoint file {path.name}")
    target_sha = sha(target)
    if target_sha != PINNED_TARGET_SHA256:
        raise ValueError("Mini target weight SHA-256 mismatch")
    mtp_sha = sha(mtp)
    if mtp_sha != PINNED_MTP_SHA256:
        raise ValueError("Mini DSpark MTP SHA-256 mismatch")
    errors = catalog.checkpoint_check(str(root), hash_weights=True)
    if errors:
        raise ValueError(f"Mini checkpoint lock mismatch: {errors}")
    draft = dspark.verify_draft(str(root))
    if (
        draft.get("sha256") != PINNED_MTP_SHA256
        or draft.get("target_revision") != PINNED_REVISION
        or draft.get("name") != MTP_WEIGHT
        or draft.get("size") != files[MTP_WEIGHT]["size"]
    ):
        raise ValueError("Mini DSpark draft lock mismatch")
    return {
        "path": str(root),
        "revision": item["revision"],
        "target": {"name": TARGET_WEIGHT, "sha256": target_sha, "size": target.stat().st_size},
        "mtp": {"name": MTP_WEIGHT, "sha256": mtp_sha, "size": mtp.stat().st_size},
        "checkpoint_check": errors,
        "draft": draft,
        "identity": catalog.checkpoint_identity(str(root)),
    }


def validate_checkpoint(record):
    if not isinstance(record, dict):
        raise ValueError("Missing checkpoint identity")
    item, files = _model_assets()
    if item["revision"] != PINNED_REVISION:
        raise ValueError("Locked Mini revision differs from the pinned gate")
    if (
        files[TARGET_WEIGHT]["sha256"] != PINNED_TARGET_SHA256
        or files[MTP_WEIGHT]["sha256"] != PINNED_MTP_SHA256
    ):
        raise ValueError("Locked Mini weight pins differ from the pinned gate")
    if record.get("revision") != PINNED_REVISION:
        raise ValueError("Checkpoint revision mismatch")
    for field, name, pin in (
        ("target", TARGET_WEIGHT, PINNED_TARGET_SHA256),
        ("mtp", MTP_WEIGHT, PINNED_MTP_SHA256),
    ):
        entry = record.get(field)
        if not isinstance(entry, dict):
            raise ValueError(f"Missing checkpoint {field} record")
        if entry.get("name") != name:
            raise ValueError(f"Unexpected checkpoint {field} file name")
        if entry.get("sha256") != pin:
            raise ValueError(f"Checkpoint {field} SHA-256 mismatch")
        if type(entry.get("size")) is not int or entry["size"] != files[name]["size"]:
            raise ValueError(f"Checkpoint {field} size mismatch")
    if record.get("checkpoint_check") != []:
        raise ValueError("Checkpoint lock check did not pass")
    draft = record.get("draft")
    if not isinstance(draft, dict):
        raise ValueError("Missing DSpark draft lock")
    if (
        draft.get("sha256") != PINNED_MTP_SHA256
        or draft.get("target_revision") != PINNED_REVISION
        or draft.get("name") != MTP_WEIGHT
        or draft.get("size") != files[MTP_WEIGHT]["size"]
        or draft.get("git_blob") != files[MTP_WEIGHT].get("git_blob")
        or type(draft.get("tensors")) is not int
        or draft["tensors"] <= 0
    ):
        raise ValueError("DSpark draft lock mismatch")
    identity = record.get("identity")
    if not isinstance(identity, str) or HEX64.fullmatch(identity) is None:
        raise ValueError("Missing checkpoint identity digest")
    return {
        "revision": record["revision"],
        "target_sha256": record["target"]["sha256"],
        "mtp_sha256": record["mtp"]["sha256"],
        "identity": identity,
    }


def validate_devices(devices, torch_count=None):
    if not isinstance(devices, list) or len(devices) != EXPECTED_GPU_COUNT:
        raise ValueError(f"Expected {EXPECTED_GPU_COUNT} visible MI210 devices")
    if torch_count is not None and torch_count != EXPECTED_GPU_COUNT:
        raise ValueError(f"Expected {EXPECTED_GPU_COUNT} visible ROCm devices, observed {torch_count}")
    indices = []
    normalized = []
    for device in devices:
        if not isinstance(device, dict):
            raise ValueError("Malformed device record")
        index = device.get("index")
        if type(index) is not int or not 0 <= index < EXPECTED_GPU_COUNT:
            raise ValueError("Malformed device index")
        indices.append(index)
        name = device.get("name")
        if (
            device.get("arch") != "gfx90a"
            or device.get("supported") is not True
            or not isinstance(name, str)
            or "MI210" not in name
            or "MI250" in name
        ):
            raise ValueError("Expected supported MI210 gfx90a devices")
        size = device.get("bytes")
        if type(size) is not int or size <= 0:
            raise ValueError("Expected positive visible memory")
        normalized.append(dict(device))
    if sorted(indices) != list(range(EXPECTED_GPU_COUNT)) or len(set(indices)) != EXPECTED_GPU_COUNT:
        raise ValueError("Expected unique zero-based TP device indices")
    return normalized


def collect_devices(torch):
    from vllm_cdna2.plugin import capability

    devices = capability(torch)
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    return validate_devices(devices, torch_count=count)


def normalize_bdf(value):
    if not isinstance(value, str):
        return None
    normalized = value.strip().lower()
    return normalized if BDF_RE.fullmatch(normalized) else None


def decode_bdf(domain, location_id):
    bus = (location_id >> 8) & 0xFF
    devfn = location_id & 0xFF
    device = (devfn >> 3) & 0x1F
    function = devfn & 0x07
    return f"{domain:04x}:{bus:02x}:{device:02x}.{function}"


def parse_kv(text):
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(None, 1)
        if len(parts) == 2:
            values[parts[0]] = parts[1].split()[0] if parts[1].split() else parts[1]
    return values


def _as_int(value):
    if type(value) is int:
        return value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return int(text, 0) if text.lower().startswith("0x") else int(text, 10)
        except ValueError:
            return None
    return None


def read_kfd_nodes(source=Path("/sys/class/kfd/kfd/topology/nodes")):
    nodes = []
    source = Path(source)
    if not source.is_dir():
        return nodes
    for node_dir in sorted(
        source.iterdir(), key=lambda p: (0, int(p.name)) if p.name.isdigit() else (1, p.name)
    ):
        if not node_dir.is_dir() or not node_dir.name.isdigit():
            continue
        props_path = node_dir / "properties"
        if not props_path.is_file():
            continue
        props = parse_kv(props_path.read_text(encoding="utf-8", errors="replace"))
        gpu_id = _as_int(props.get("gpu_id"))
        if not gpu_id:
            continue
        location_id = _as_int(props.get("location_id"))
        domain = _as_int(props.get("domain", "0"))
        if location_id is None or domain is None:
            raise ValueError("Malformed KFD node location")
        nodes.append(
            {
                "node_id": int(node_dir.name),
                "gpu_id": gpu_id,
                "bdf": decode_bdf(domain, location_id),
                "drm_render_minor": _as_int(props.get("drm_render_minor")),
            }
        )
    return nodes


def read_drm_cards(source=Path("/sys/class/drm")):
    cards = []
    source = Path(source)
    if not source.is_dir():
        return cards
    for entry in sorted(source.iterdir(), key=lambda p: p.name):
        if not re.fullmatch(r"card[0-9]+", entry.name):
            continue
        device_link = entry / "device"
        try:
            if not device_link.exists():
                continue
            resolved = str(device_link.resolve())
        except OSError:
            continue
        matches = BDF_SEARCH.findall(resolved)
        bdf = matches[-1].lower() if matches else None
        unique_id = read_optional_text(device_link / "unique_id", limit=4096)
        cards.append(
            {
                "card": entry.name,
                "device_link": resolved,
                "bdf": bdf,
                "unique_id": unique_id.strip() if unique_id else None,
            }
        )
    return cards


def resolve_device_bdf(kfd_nodes, drm_cards, rank, tp, mask_ids, unique_id=None):
    if unique_id:
        matches = [
            normalize_bdf(card.get("bdf"))
            for card in drm_cards
            if card.get("unique_id")
            and str(card["unique_id"]).strip().lower() == str(unique_id).strip().lower()
        ]
        matches = [value for value in matches if value]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            raise ValueError("Ambiguous BDF for device unique ID")
    if len(mask_ids) != tp or not 0 <= rank < tp:
        raise ValueError("Invalid device placement mask")
    physical = mask_ids[rank]
    if kfd_nodes:
        ordered = sorted(kfd_nodes, key=lambda node: node["node_id"])
        if 0 <= physical < len(ordered):
            bdf = normalize_bdf(ordered[physical].get("bdf"))
            if bdf:
                return bdf
        if len(ordered) == tp and rank < len(ordered):
            bdf = normalize_bdf(ordered[rank].get("bdf"))
            if bdf:
                return bdf
    if drm_cards:
        bdfs = sorted(bdf for bdf in (normalize_bdf(card.get("bdf")) for card in drm_cards) if bdf)
        if 0 <= physical < len(bdfs):
            return bdfs[physical]
        if len(bdfs) == tp and rank < len(bdfs):
            return bdfs[rank]
    raise ValueError("Cannot resolve visible device BDF")


def collect_device_placements(torch, allocation, devices):
    placements = []
    kfd_nodes = read_kfd_nodes()
    drm_cards = read_drm_cards()
    seen_bdfs = set()
    for rank, device in enumerate(devices):
        torch.cuda.set_device(rank)
        props = torch.cuda.get_device_properties(rank)
        raw_uuid = getattr(props, "uuid", None)
        unique_id = str(raw_uuid) if raw_uuid not in (None, "") else None
        bdf = resolve_device_bdf(
            kfd_nodes, drm_cards, rank, EXPECTED_GPU_COUNT, allocation["gpu_ids"], unique_id
        )
        if bdf in seen_bdfs:
            raise ValueError("Duplicate device BDF assigned to TP ranks")
        seen_bdfs.add(bdf)
        relevant_env = {
            key: os.environ[key]
            for key in (*ALLOCATION_KEYS, "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE")
            if key in os.environ
        }
        placements.append(
            {
                "schema_version": SCHEMA_VERSION,
                "tp": TP,
                "rank": rank,
                "index": rank,
                "rocr_index": rank,
                "placement": allocation["gpu_ids"][rank],
                "name": device["name"],
                "arch": device["arch"],
                "bytes": device["bytes"],
                "supported": device["supported"],
                "bdf": bdf,
                "unique_id": unique_id,
                "env": relevant_env,
            }
        )
    return placements


def validate_device_placements(records, allocation, devices):
    if not isinstance(records, list) or len(records) != EXPECTED_GPU_COUNT:
        raise ValueError("Expected two per-rank device placement records")
    seen = set()
    normalized = []
    for rank, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Missing rank-{rank} device placement")
        device = devices[rank]
        bdf = normalize_bdf(record.get("bdf"))
        if bdf is None or bdf in seen:
            raise ValueError(f"Invalid or duplicate rank-{rank} BDF")
        seen.add(bdf)
        if (
            record.get("schema_version") != SCHEMA_VERSION
            or record.get("tp") != TP
            or record.get("rank") != rank
            or record.get("index") != rank
            or record.get("rocr_index") != rank
            or record.get("placement") != allocation["gpu_ids"][rank]
            or record.get("name") != device["name"]
            or record.get("arch") != "gfx90a"
            or record.get("supported") is not True
            or record.get("bytes") != device["bytes"]
        ):
            raise ValueError(f"Rank-{rank} device placement mismatch")
        env = record.get("env")
        if not isinstance(env, dict):
            raise ValueError(f"Rank-{rank} device environment is missing")
        for key in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_JOB_NUM_NODES", "SLURM_GPUS_ON_NODE"):
            if key in allocation["env"] and env.get(key) != allocation["env"].get(key):
                raise ValueError(f"Rank-{rank} device environment differs from allocation")
        if env.get("ROCR_VISIBLE_DEVICES") != allocation["env"].get("ROCR_VISIBLE_DEVICES"):
            raise ValueError(f"Rank-{rank} ROCr visibility differs from allocation")
        normalized.append(
            {
                "rank": rank,
                "gpu_id": allocation["gpu_ids"][rank],
                "bdf": bdf,
                "name": record["name"],
                "bytes": record["bytes"],
                "unique_id": record.get("unique_id"),
            }
        )
    return normalized


# ---------------------------------------------------------------------------
# Exact server commands, environments and configuration records.


def _replace_port(command, port):
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("Invalid isolated loopback port")
    result = list(command)
    if result.count("--port") != 1:
        raise ValueError("Missing server port")
    index = result.index("--port")
    if index + 1 >= len(result):
        raise ValueError("Missing server port value")
    result[index + 1] = str(port)
    return result


def _model_path(model):
    if not isinstance(model, str) or not model or model.strip() != model:
        raise ValueError("Invalid Mini model path")
    return model


def target_command(model="/model", port=18080):
    model = _model_path(model)
    trial = dict(
        runtime="plugin",
        checkpoint=model,
        tp=TP,
        prefix_cache=False,
        api_validation=True,
        mode="decode-graph",
        chunk_budget=512,
        max_seqs=4,
    )
    command = _replace_port(serve.serve_command(trial), port)
    return command + [
        "--generation-config",
        "vllm",
        "--block-size",
        "32",
        "--enable-chunked-prefill",
        "--enable-hybrid-kv-cache-manager",
        "--kv-cache-dtype",
        "bfloat16",
    ]


def dspark_command(sampler, model="/model", port=18080):
    if sampler not in SAMPLERS:
        raise ValueError(f"Unknown Mini DSpark sampler: {sampler!r}")
    model = _model_path(model)
    command = list(serve.mini_dspark_command(sampler, MODEL_LENGTH, bundled=True, tp=TP))
    if model != "/model":
        command[2] = model
        index = command.index("--speculative-config")
        spec = json.loads(command[index + 1])
        spec["model"] = model
        command[index + 1] = json.dumps(spec)
    command = _replace_port(command, port)
    return command + ["--generation-config", "vllm"]


def expected_command(arm, sampler, model="/model", port=18080):
    if arm == "target":
        return target_command(model=model, port=port)
    if arm == "dspark":
        if sampler not in SAMPLERS:
            raise ValueError(f"Unknown Mini DSpark sampler: {sampler!r}")
        return dspark_command(sampler, model=model, port=port)
    raise ValueError(f"Unknown qualification arm: {arm!r}")


def server_env(arm_dir, base=None):
    env = dict(os.environ if base is None else base)
    env.update(PINNED_SERVER_ENV)
    env["VLLM_CDNA2_EVIDENCE_DIR"] = str(Path(arm_dir).resolve())
    for key in FORBIDDEN_SERVER_ENV:
        env.pop(key, None)
    return env


def validate_server_env(env, evidence_dir):
    if not isinstance(env, dict):
        raise ValueError("Missing server environment evidence")
    for key, value in PINNED_SERVER_ENV.items():
        if env.get(key) != value:
            raise ValueError(f"Server environment is not pinned: {key}")
    recorded = env.get("VLLM_CDNA2_EVIDENCE_DIR")
    if not isinstance(recorded, str) or not recorded.strip():
        raise ValueError("Server evidence directory is not set")
    if evidence_dir is not None and Path(recorded).resolve() != Path(evidence_dir).resolve():
        raise ValueError("Server evidence directory mismatch")
    for key in FORBIDDEN_SERVER_ENV:
        if env.get(key) is not None:
            raise ValueError(f"Forbidden server override set: {key}")


def parse_command_port(command):
    if not isinstance(command, list) or not command or any(not isinstance(part, str) for part in command):
        raise ValueError("Malformed server command")
    if command.count("--port") != 1:
        raise ValueError("Missing server port")
    index = command.index("--port")
    try:
        port = int(command[index + 1])
    except (ValueError, IndexError) as exc:
        raise ValueError("Invalid server port") from exc
    if not 1024 <= port <= 65535:
        raise ValueError("Invalid isolated loopback port")
    return port


def parse_server_command(command, arm, sampler, model="/model"):
    if not isinstance(command, list) or not command or any(not isinstance(part, str) for part in command):
        raise ValueError("Malformed server command")
    port = parse_command_port(command)
    expected = expected_command(arm, sampler, model=model, port=port)
    if list(command) != expected:
        raise ValueError(f"{arm} server command differs from the pinned MI210 TP2 4K contract")
    if command[2] != model:
        raise ValueError("Server command model differs from the pinned snapshot path")

    def flag(name):
        if command.count(name) != 1:
            raise ValueError(f"Expected exactly one {name} flag")
        index = command.index(name)
        if index + 1 >= len(command) or command[index + 1].startswith("--"):
            raise ValueError(f"Missing value for {name}")
        return command[index + 1]

    compilation = json.loads(flag("--compilation-config"))
    if (
        flag("--host") != "127.0.0.1"
        or flag("--port") != str(port)
        or flag("--tensor-parallel-size") != "2"
        or flag("--max-model-len") != "4096"
        or flag("--max-num-seqs") != "4"
        or flag("--max-num-batched-tokens") != "512"
        or flag("--kv-cache-dtype") != "bfloat16"
        or flag("--block-size") != "32"
        or flag("--dtype") != "bfloat16"
        or compilation.get("mode") != 0
        or compilation.get("cudagraph_mode") != "FULL_DECODE_ONLY"
        or compilation.get("prefill_cudagraph_capture_token_sizes") not in (None, [])
    ):
        raise ValueError("Unexpected Mini TP2 4K server flags")
    if "--enforce-eager" in command or "--enable-prefix-caching" in command:
        raise ValueError("Unexpected eager or prefix-cache server override")
    if arm == "target":
        if "--speculative-config" in command:
            raise ValueError("Target-only server must not configure DSpark")
        if flag("--generation-config") != "vllm":
            raise ValueError("Unexpected target generation config")
        capture = compilation.get("cudagraph_capture_sizes")
        if capture != [1, 2] or "decode_cudagraph_capture_request_sizes" in compilation:
            raise ValueError("Unexpected target decode-only graph capture")
        speculative = None
    else:
        speculative = json.loads(flag("--speculative-config"))
        expected_spec = dict(
            method="dspark",
            model=model,
            num_speculative_tokens=7,
            draft_sample_method=sampler,
            rejection_sample_method="standard",
            use_local_argmax_reduction=False,
            kv_cache_dtype="bfloat16",
            attention_backend="TRITON_ATTN",
        )
        if speculative != expected_spec:
            raise ValueError("Unexpected Mini DSpark speculative configuration")
        if (
            compilation.get("decode_cudagraph_capture_request_sizes") != [1, 2, 3, 4]
            or compilation.get("prefill_cudagraph_capture_token_sizes") != []
        ):
            raise ValueError("Unexpected DSpark decode-only graph capture")
    return {
        "schema_version": SCHEMA_VERSION,
        "arm": arm,
        "model": model,
        "sampler": None if arm == "target" else sampler,
        "profile": PROFILE,
        "tp": TP,
        "max_model_len": MODEL_LENGTH,
        "host": "127.0.0.1",
        "port": port,
        "prefix_cache": False,
        "kv_cache_dtype": "bfloat16",
        "block_size": 32,
        "chunked_prefill": True,
        "hybrid_kv_cache": True,
        "disable_custom_all_reduce": True,
        "mode": compilation["mode"],
        "cudagraph_mode": compilation["cudagraph_mode"],
        "cudagraph_capture_sizes": compilation.get("cudagraph_capture_sizes"),
        "decode_cudagraph_capture_request_sizes": compilation.get("decode_cudagraph_capture_request_sizes"),
        "prefill_cudagraph_capture_token_sizes": compilation.get("prefill_cudagraph_capture_token_sizes", []),
        "speculative": speculative,
    }


def server_config_record(command, arm, sampler, model, env, evidence_dir=None):
    fields = parse_server_command(command, arm, sampler, model=model)
    validate_server_env(env, evidence_dir)
    fields.update(
        env={key: env.get(key) for key in SELECTED_ENV_KEYS},
        forbidden_env={key: env.get(key) for key in FORBIDDEN_SERVER_ENV},
    )
    return fields


def validate_server_evidence(arm_dir, arm, sampler, model="/model"):
    arm_dir = Path(arm_dir)
    command_path = arm_dir / "server-command.json"
    config_path = arm_dir / "server-config.json"
    startup_path = arm_dir / "startup.json"
    for path in (command_path, config_path, startup_path):
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing {path.name}")
    command = read(command_path)
    expected = parse_server_command(command, arm, sampler, model=model)
    recorded = read(config_path)
    if not isinstance(recorded, dict):
        raise ValueError("Malformed server-config.json")
    env = recorded.get("env")
    if not isinstance(env, dict):
        raise ValueError("Missing server environment evidence")
    validate_server_env(env, arm_dir)
    recomputed = parse_server_command(command, arm, sampler, model=model)
    recomputed.update(
        env={key: env.get(key) for key in SELECTED_ENV_KEYS},
        forbidden_env={key: env.get(key) for key in FORBIDDEN_SERVER_ENV},
    )
    if recorded != recomputed:
        raise ValueError("Server config evidence mismatch")
    for key, value in expected.items():
        if recorded.get(key) != value:
            raise ValueError(f"Server config {key} mismatch")
    forbidden = recorded.get("forbidden_env")
    if (
        not isinstance(forbidden, dict)
        or set(forbidden) != set(FORBIDDEN_SERVER_ENV)
        or any(value is not None for value in forbidden.values())
    ):
        raise ValueError("Fusion, profile or diagnostic override evidence is invalid")
    startup = read(startup_path)
    if (
        not isinstance(startup, dict)
        or type(startup.get("seconds")) not in (int, float)
        or not math.isfinite(startup["seconds"])
        or startup["seconds"] < 0
    ):
        raise ValueError("Malformed startup evidence")
    return expected


# ---------------------------------------------------------------------------
# Deterministic request plan and public request summaries.


def request_plan(sampler):
    if sampler not in SAMPLERS:
        raise ValueError(f"Unknown Mini DSpark sampler: {sampler!r}")
    temperature = 0.0 if sampler == "greedy" else 1.0
    specs = (
        ("c1", "c1", 1, 0, SEEDS["c1"], CAP_LENGTH, temperature),
        ("c2-0", "c2", 2, 0, SEEDS["c2-0"], CAP_LENGTH, temperature),
        ("c2-1", "c2", 2, 1, SEEDS["c2-1"], CAP_LENGTH, temperature),
        ("parity", "parity", 1, 0, SEEDS["parity"], PARITY_CAP, 0.0),
    )
    entries = []
    for case, cohort, concurrency, slot, seed, cap, temp in specs:
        entries.append(
            {
                "case": case,
                "cohort": cohort,
                "concurrency": concurrency,
                "slot": slot,
                "phase": PHASES[cohort],
                "recipe": mini_long.PromptRecipe(seed=seed, length=PROMPT_LENGTH),
                "prompt_tokens": PROMPT_LENGTH,
                "cap": cap,
                "temperature": temp,
                "seed": REQUEST_SEED,
                "ignore_eos": True,
                "stream": True,
            }
        )
    return entries


def plan_public(sampler):
    return [
        {
            "case": entry["case"],
            "cohort": entry["cohort"],
            "concurrency": entry["concurrency"],
            "slot": entry["slot"],
            "phase": entry["phase"],
            "recipe": mini_long.recipe_summary(entry["recipe"]),
            "prompt_tokens": entry["prompt_tokens"],
            "prompt_sha256": mini_long.recipe_digest(entry["recipe"]),
            "cap": entry["cap"],
            "temperature": entry["temperature"],
            "seed": entry["seed"],
            "ignore_eos": entry["ignore_eos"],
            "stream": entry["stream"],
        }
        for entry in request_plan(sampler)
    ]


def _cohort_entries(sampler):
    entries = request_plan(sampler)
    return [["c1"], ["c2-0", "c2-1"], ["parity"]], {entry["case"]: entry for entry in entries}


# ---------------------------------------------------------------------------
# Server process, timing and request execution.


def _process_group_alive(pgid):
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    return True


def stop_process_group(
    process, *, term_timeout=PROCESS_TERM_TIMEOUT_SECONDS, kill_timeout=PROCESS_KILL_TIMEOUT_SECONDS
):
    pgid = process.pid
    for sig, timeout in ((signal.SIGTERM, term_timeout), (signal.SIGKILL, kill_timeout)):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + timeout
        while True:
            process.poll()
            if not _process_group_alive(pgid):
                process.poll()
                return process.returncode
            if time.monotonic() >= deadline:
                break
            time.sleep(0.05)
    process.poll()
    raise RuntimeError(f"Process group {pgid} did not exit after SIGKILL")


def _free_loopback_port():
    while True:
        with socket.socket() as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        if port != 18080:
            return port


def _http_json(base, path, body=None, timeout=120):
    request = urllib.request.Request(
        base + path,
        json.dumps(body).encode("utf-8") if body is not None else None,
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as stream:
        payload = stream.read()
        return json.loads(payload) if payload else None


class _MemorySampler:
    def __init__(self, out):
        self.path = Path(out) / "hbm.jsonl"
        self.stop_event = threading.Event()
        self.thread = None

    def start(self):
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop_event.is_set():
            try:
                append(self.path, dict(time=time.time(), **telemetry.snapshot()))
            except OSError:
                pass
            self.stop_event.wait(1.0)

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=5)


def _completion_request(base, entry, timeout=REQUEST_TIMEOUT_SECONDS):
    prompt = mini_long.recipe_tokens(entry["recipe"])
    body = {
        "model": serve.MODEL,
        "prompt": prompt,
        "max_tokens": entry["cap"],
        "temperature": entry["temperature"],
        "seed": entry["seed"],
        "ignore_eos": entry["ignore_eos"],
        "stream": entry["stream"],
        "add_special_tokens": False,
        "skip_special_tokens": False,
        "return_token_ids": True,
        "stream_options": {"include_usage": True},
    }
    start = time.perf_counter()
    ids = []
    events = []
    times = []
    prompt_ids = usage = finish = None
    done = False
    error = None
    http_status = None
    try:
        request = urllib.request.Request(
            base + "/v1/completions",
            json.dumps(body).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        try:
            response_cm = urllib.request.urlopen(request, timeout=timeout)
        except urllib.error.HTTPError as exc:
            http_status = exc.code
            raise ValueError(f"HTTP {exc.code}: {exc.reason}") from exc
        with response_cm as response:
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
                    if choice.get("prompt_token_ids") is not None:
                        if prompt_ids is not None or choice["prompt_token_ids"] != prompt:
                            raise ValueError("Completion prompt token sequence changed")
                        prompt_ids = choice["prompt_token_ids"]
                    part = choice.get("token_ids") or []
                    if part:
                        now = time.perf_counter()
                        if any(type(token) is not int or not 0 <= token < 200058 for token in part):
                            raise ValueError("Invalid completion token ID")
                        events.append((now, len(part)))
                        times.append(now)
                        ids.extend(part)
                    if choice.get("finish_reason"):
                        finish = choice["finish_reason"]
                if chunk.get("usage"):
                    if not finish or usage is not None:
                        raise ValueError("Premature or repeated completion usage")
                    usage = chunk["usage"]
        if not done:
            raise ValueError("Missing completion stream terminator")
        end = time.perf_counter()
    except Exception as exc:
        end = time.perf_counter()
        error = f"{type(exc).__name__}: {exc}"
    first = times[0] if times else None
    last = times[-1] if times else None
    complete = (
        error is None
        and done
        and prompt_ids == prompt
        and finish == "length"
        and len(ids) == entry["cap"]
        and isinstance(usage, dict)
        and usage.get("prompt_tokens") == len(prompt)
        and usage.get("completion_tokens") == len(ids)
        and bool(events)
        and events[0][1] == 1
    )
    if not complete and error is None:
        error = "Incomplete fixed-cap completion response"
    return {
        "prompt_token_ids": prompt,
        "output_token_ids": ids,
        "cap": entry["cap"],
        "completion_tokens": len(ids),
        "finish_reason": finish,
        "done": done,
        "status": "complete" if complete else "failed",
        "error": error,
        "http_status": http_status,
        "first_event_tokens": events[0][1] if events else 0,
        "token_events": len(events),
        "start": start,
        "first": first if first is not None else start,
        "last": last if last is not None else (first if first is not None else start),
        "end": end,
    }


def public_request_row(entry, raw, phase):
    summary = mini_long.request_summary(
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
    summary.update(
        case=entry["case"],
        cohort=entry["cohort"],
        concurrency=entry["concurrency"],
        slot=entry["slot"],
        phase=phase,
        model=serve.MODEL,
        temperature=entry["temperature"],
        seed=entry["seed"],
        ignore_eos=entry["ignore_eos"],
        stream=entry["stream"],
        output_sha256=digest(raw["output_token_ids"]),
        first_event_tokens=raw["first_event_tokens"],
        token_events=raw["token_events"],
        error=raw["error"],
        http_status=raw["http_status"],
    )
    assert_no_token_arrays(summary, f"request:{entry['case']}")
    return summary


def run_cohort(base, entries, phase):
    barrier = threading.Barrier(len(entries), timeout=60)

    def send(entry):
        barrier.wait()
        raw = _completion_request(base, entry)
        return entry, raw

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(entries)) as pool:
        results = list(pool.map(send, entries))
    raw_rows = [raw for _, raw in results]
    public = [public_request_row(entry, raw, phase) for entry, raw in results]
    return public, raw_rows


def validate_request_row(row, entry, sampler):
    if not isinstance(row, dict):
        raise ValueError("Malformed request record")
    assert_no_token_arrays(row, f"request:{entry['case']}")
    if not set(row) <= REQUEST_ROW_KEYS:
        extra = sorted(set(row) - REQUEST_ROW_KEYS)
        raise ValueError(f"Unexpected request evidence fields: {extra}")
    if (
        row.get("case") != entry["case"]
        or row.get("cohort") != entry["cohort"]
        or row.get("concurrency") != entry["concurrency"]
        or row.get("slot") != entry["slot"]
        or row.get("phase") != entry["phase"]
        or row.get("model") != serve.MODEL
        or row.get("temperature") != entry["temperature"]
        or row.get("seed") != entry["seed"]
        or row.get("ignore_eos") is not True
        or row.get("stream") is not True
        or row.get("status") != "complete"
        or row.get("finish_reason") != "length"
        or row.get("completion_tokens") != entry["cap"]
        or row.get("prompt_tokens") != entry["prompt_tokens"]
        or row.get("prompt_sha256") != mini_long.recipe_digest(entry["recipe"])
        or row.get("recipe") != entry["recipe"].summary()
        or row.get("error") is not None
        or row.get("http_status") != 200
        or row.get("first_event_tokens") != 1
        or type(row.get("token_events")) is not int
        or row["token_events"] < 1
        or not isinstance(row.get("output_sha256"), str)
        or HEX64.fullmatch(row["output_sha256"]) is None
    ):
        raise ValueError(f"Incomplete or mismatched request evidence for {entry['case']}")
    timings = row.get("timings")
    if not isinstance(timings, dict) or set(timings) != TIMING_KEYS:
        raise ValueError("Malformed request timings")
    for key in ("start", "first", "last", "end"):
        value = timings.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError("Invalid request timing")
    start, first, last, end = (timings[key] for key in ("start", "first", "last", "end"))
    if not start <= first <= last <= end:
        raise ValueError("Request timing order mismatch")
    if entry["cap"] > 1 and not first < last:
        raise ValueError("Request stream did not span decode")
    expected_decode_s = last - first
    expected_decode_tps = (
        (entry["cap"] - 1) / expected_decode_s if entry["cap"] > 1 and expected_decode_s > 0 else None
    )
    if (
        timings["ttft_s"] != first - start
        or timings["decode_s"] != expected_decode_s
        or timings["elapsed_s"] != end - start
        or timings["decode_tps"] != expected_decode_tps
    ):
        raise ValueError("Inconsistent request timing summary")
    return row


def validate_request_records(records, sampler, timing_record=None):
    entries = {entry["case"]: entry for entry in request_plan(sampler)}
    if not isinstance(records, list) or len(records) != len(entries):
        raise ValueError("Incomplete request records")
    assert_no_token_arrays(records, "requests")
    seen = {}
    for row in records:
        case = row.get("case") if isinstance(row, dict) else None
        if case not in entries or case in seen:
            raise ValueError("Unknown or duplicate request case")
        seen[case] = validate_request_row(row, entries[case], sampler)
    if [row.get("case") for row in records] != list(entries):
        raise ValueError("Request case order mismatch")
    by_cohort = {}
    for row in records:
        by_cohort.setdefault(row["cohort"], []).append(row)
    c2 = sorted(by_cohort["c2"], key=lambda item: item["slot"])
    if max(row["timings"]["first"] for row in c2) >= min(row["timings"]["last"] for row in c2):
        raise ValueError("C2 concurrent requests lack decode overlap")
    timing = build_timing_summary(records)
    if timing_record is not None and timing_record != timing:
        raise ValueError("Saved timing summary mismatch")
    return timing


def build_timing_summary(records):
    if not isinstance(records, list) or len(records) != len(PLAN_ORDER):
        raise ValueError("Missing request timing records")
    by_case = {row.get("case"): row for row in records if isinstance(row, dict)}
    if list(by_case) != list(PLAN_ORDER):
        raise ValueError("Request cases differ from the pinned plan")
    c1 = by_case["c1"]
    c2 = [row for row in records if row.get("cohort") == "c2"]
    parity = by_case["parity"]
    c2.sort(key=lambda item: item["slot"])

    def decode_tps(row):
        value = row["timings"]["decode_tps"]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError("Missing positive decode tokens/s")
        return value

    c2_span = max(row["timings"]["end"] for row in c2) - min(row["timings"]["start"] for row in c2)
    if c2_span <= 0:
        raise ValueError("Invalid C2 elapsed time")
    c2_tokens = sum(row["completion_tokens"] for row in c2)
    return {
        "schema_version": SCHEMA_VERSION,
        "c1": {
            "requests": 1,
            "decode_tps": decode_tps(c1),
            "aggregate_tps": c1["completion_tokens"] / c1["timings"]["elapsed_s"],
            "first_token_s": c1["timings"]["ttft_s"],
            "elapsed_s": c1["timings"]["elapsed_s"],
            "tokens": c1["completion_tokens"],
            "stops": {"length": 1},
        },
        "c2": {
            "requests": 2,
            "decode_tps": statistics.median(decode_tps(row) for row in c2),
            "aggregate_tps": c2_tokens / c2_span,
            "first_token_s": statistics.median(row["timings"]["ttft_s"] for row in c2),
            "elapsed_s": c2_span,
            "tokens": c2_tokens,
            "stops": {"length": 2},
        },
        "parity": {"output_sha256": parity["output_sha256"], "cap": parity["cap"]},
    }


# ---------------------------------------------------------------------------
# Graph replay, memory telemetry, worker receipts and DSpark draft evidence.

MEMORY_UNAVAILABLE_REASON = "No sysfs HBM telemetry available"


def parse_log_graph_counts(text):
    counts = {}
    for raw, padded, extra, count in re.findall(
        r"\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(?:CUDAGraphMode\.)?FULL\s*\|\s*(\d+)\s*\|", text
    ):
        if int(padded) == int(raw) + int(extra) and int(count) > 0:
            counts[str(int(raw))] = counts.get(str(int(raw)), 0) + int(count)
    return counts


def target_graph_needs(plan):
    # Concurrent requests share one decode graph launch per batch width, so
    # per-width decode replay counts cannot be attributed to individual request
    # entries. Require deterministic proof of at least one FULL replay for
    # every concurrency width present in the plan; DSpark keeps its stricter
    # per-worker draft graph needs.
    needed = {}
    for entry in plan:
        concurrency = entry.get("concurrency") if isinstance(entry, dict) else None
        if type(concurrency) is not int or concurrency <= 0:
            raise ValueError("Invalid target request concurrency in plan")
        needed[str(concurrency)] = 1
    if not needed:
        raise ValueError("Missing target request plan for graph replay evidence")
    return needed


def draft_graph_needs(arm_dir):
    directories = draft_evidence.worker_directories(arm_dir, TP)
    per_rank = []
    for rank_dir in directories:
        path = rank_dir / obs.WORKER
        if not path.is_file():
            raise ValueError("Missing per-rank draft worker log for graph stats")
        needed = {}
        for row in rows(path):
            if row.get("phase") == "startup":
                continue
            slots = row.get("slots") or []
            if slots and all(isinstance(slot, dict) and slot.get("incoming") == 7 for slot in slots):
                width = str(8 * len(slots))
                needed[width] = needed.get(width, 0) + 1
        per_rank.append(needed)
    if not per_rank or any(item != per_rank[0] for item in per_rank[1:]) or not per_rank[0]:
        raise ValueError("Missing or inconsistent per-rank draft graph widths")
    return per_rank[0]


def build_graph_summary(arm_dir, arm, plan):
    arm_dir = Path(arm_dir)
    if arm == "target":
        needed = target_graph_needs(plan)
    elif arm == "dspark":
        needed = draft_graph_needs(arm_dir)
    else:
        raise ValueError(f"Unknown arm: {arm!r}")
    log_path = arm_dir / "logs" / "server.log"
    if not log_path.is_file():
        raise ValueError("Missing server log for graph replay evidence")
    text = log_path.read_text(encoding="utf-8", errors="replace")
    counts = parse_log_graph_counts(text)
    observed = bool(needed) and all(counts.get(width, 0) >= count for width, count in needed.items())
    return {
        "schema_version": SCHEMA_VERSION,
        "arm": arm,
        "full_counts": counts,
        "needed": needed,
        "observed": observed,
        "cudagraph_mode": "FULL_DECODE_ONLY",
    }


def validate_graphs(arm_dir, arm, plan, saved=None):
    expected = build_graph_summary(arm_dir, arm, plan)
    if saved is not None and saved != expected:
        raise ValueError("Graph replay evidence mismatch")
    if expected["observed"] is not True:
        raise ValueError(f"Missing {arm} FULL replay counts")
    return expected


def placement_bdf_map(placements):
    return {str(item["rank"]): item["bdf"] for item in placements}


def build_memory_record(arm_dir, bdf_by_rank):
    arm_dir = Path(arm_dir)
    hbm_path = arm_dir / "hbm.jsonl"
    samples = rows(hbm_path) if hbm_path.is_file() else []
    observed = [
        device
        for sample in samples
        if isinstance(sample, dict)
        for device in (sample.get("hbm_devices") or [])
        if isinstance(device, dict) and isinstance(device.get("used_bytes"), int)
    ]
    if not observed:
        return {
            "schema_version": SCHEMA_VERSION,
            "available": False,
            "reason": MEMORY_UNAVAILABLE_REASON,
            "ranks": {},
            "missing": list(range(EXPECTED_GPU_COUNT)),
            "unmapped_buses": [],
        }
    mapped = telemetry.map_ranks(samples, bdf_by_rank)
    if not mapped["available"]:
        return {
            "schema_version": SCHEMA_VERSION,
            "available": False,
            "reason": MEMORY_UNAVAILABLE_REASON,
            "ranks": {},
            "missing": list(range(EXPECTED_GPU_COUNT)),
            "unmapped_buses": [],
        }
    if mapped["missing"] or mapped["unmapped_buses"]:
        raise ValueError("Incomplete or ambiguous per-rank HBM telemetry")
    ranks = {}
    for rank in range(EXPECTED_GPU_COUNT):
        entry = mapped["ranks"][str(rank)]
        ranks[str(rank)] = {
            "rank": rank,
            "bdf": entry["bdf"],
            "samples": entry["samples"],
            "sampled_peak_bytes": entry["sampled_peak_bytes"],
            "last_bytes": entry["last_bytes"],
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "available": True,
        "reason": None,
        "ranks": ranks,
        "missing": [],
        "unmapped_buses": [],
    }


def validate_memory(arm_dir, record, bdf_by_rank, device_bytes_by_rank):
    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Malformed memory evidence")
    recomputed = build_memory_record(arm_dir, bdf_by_rank)
    if record != recomputed:
        raise ValueError("Memory evidence mismatch or fabricated telemetry")
    if record.get("available") is False:
        if record.get("reason") != MEMORY_UNAVAILABLE_REASON:
            raise ValueError("Unavailable memory evidence lacks an explicit reason")
        if record.get("ranks") not in ({}, None) or record.get("missing") != list(range(EXPECTED_GPU_COUNT)):
            raise ValueError("Unavailable memory evidence contains fabricated ranks")
        return {"available": False, "reason": record["reason"]}
    if record.get("available") is not True or record.get("reason") is not None:
        raise ValueError("Memory availability flag is not boolean")
    if record.get("missing") not in ([], None) or record.get("unmapped_buses") not in ([], None):
        raise ValueError("Available memory evidence is partial or ambiguous")
    ranks = record.get("ranks")
    if not isinstance(ranks, dict) or set(ranks) != {str(rank) for rank in range(EXPECTED_GPU_COUNT)}:
        raise ValueError("Missing per-rank HBM mapping")
    summaries = []
    for rank in range(EXPECTED_GPU_COUNT):
        entry = ranks[str(rank)]
        if not isinstance(entry, dict):
            raise ValueError("Malformed per-rank HBM mapping")
        bdf = bdf_by_rank[str(rank)]
        if entry.get("rank") != rank or normalize_bdf(entry.get("bdf")) != bdf:
            raise ValueError("Per-rank HBM BDF mapping mismatch")
        if (
            type(entry.get("samples")) is not int
            or entry["samples"] <= 0
            or type(entry.get("sampled_peak_bytes")) is not int
            or entry["sampled_peak_bytes"] <= 0
            or entry["sampled_peak_bytes"] > device_bytes_by_rank[rank]
        ):
            raise ValueError("Incomplete or out-of-bounds per-rank HBM samples")
        summaries.append(
            {
                "rank": rank,
                "bdf": bdf,
                "samples": entry["samples"],
                "sampled_peak_bytes": entry["sampled_peak_bytes"],
            }
        )
    return {"available": True, "ranks": summaries, "unmapped_buses": []}


def expected_mini_formats():
    item = catalog.models()[catalog.MINI]
    layers = item["config"]["text_config"]["num_hidden_layers"]
    formats = [None] * layers
    for group in item.get("quant_groups", []):
        compute = group.get("compute")
        if compute not in ("nvfp4", "mxfp8"):
            continue
        first = None
        for name in group.get("examples", []):
            match = re.search(r"\.layers\.(\d+)\.", name)
            if match:
                first = int(match.group(1))
                break
        tensors = group.get("tensors")
        if first is None or type(tensors) is not int or tensors % 2:
            raise ValueError("Malformed Mini quantisation group")
        for layer in range(first, min(first + tensors // 2, layers)):
            if formats[layer] is not None:
                raise ValueError("Overlapping Mini expert format groups")
            formats[layer] = compute
    if any(fmt is None for fmt in formats):
        raise ValueError("Incomplete Mini expert format lock")
    return [fmt for fmt in formats]


def expected_mini_visits():
    from vllm_cdna2.kernels.common.reference.numerics import visits

    cfg = catalog.models()[catalog.MINI]["config"]["text_config"]
    counts = [0] * cfg["num_hidden_layers"]
    for layer, _ in visits(cfg):
        counts[layer] += 1
    return counts


def _joint_receipt_slots(slots=None, profile=None):
    if isinstance(slots, (str, mini_profiles.MiniDSparkProfile)):
        if profile is not None:
            raise ValueError("Conflicting joint receipt profile")
        profile, slots = slots, None
    if profile is not None:
        if isinstance(profile, str):
            profile = mini_profiles.profile(profile)
        if not isinstance(profile, mini_profiles.MiniDSparkProfile):
            raise ValueError("Expected a Mini DSpark profile for joint receipt")
        if profile.name not in ("4k", "256k-shared"):
            raise ValueError("Unsupported Mini DSpark profile for joint receipt")
        expected_slots = profile.slots_for(TP)
        if slots is not None and slots != expected_slots:
            raise ValueError("Joint receipt slots differ from profile geometry")
        slots = expected_slots
    elif slots is None:
        slots = mini_profiles.profile(PROFILE).slots_for(TP)
    if type(slots) is not int or slots not in (2, 4):
        raise ValueError("Unsupported TP2 joint receipt slot count")
    return slots


def expected_joint_receipt(rank, sampler, slots=None, profile=None):
    if sampler not in SAMPLERS:
        raise ValueError("Unexpected sampler")
    slots = _joint_receipt_slots(slots=slots, profile=profile)
    layout = json.loads(json.dumps(joint.layout("bf16", TP)))
    return {
        "target": "bf16",
        "sampler": sampler,
        "rejection": "standard",
        "logits_shape": [slots, 7, 200058] if sampler == "probabilistic" else None,
        "bound": dict(KV_COUNTS),
        "layout": layout,
        "rank": rank,
        "tp": TP,
        "status": "verified",
    }


def validate_joint_receipt(record, rank, sampler, slots=None, profile=None):
    if not isinstance(record, dict):
        raise ValueError(f"Missing rank-{rank}/joint.json")
    expected = expected_joint_receipt(rank, sampler, slots=slots, profile=profile)
    if record != expected:
        raise ValueError(f"Unexpected rank-{rank} joint KV or sampler receipt")
    layout = record.get("layout")
    if not isinstance(layout, dict) or set(layout) != set(KV_COUNTS):
        raise ValueError(f"Missing rank-{rank} KV layout geometry")
    for kind, shape in layout.items():
        if (
            not isinstance(shape, list)
            or len(shape) != 2
            or shape[0] != "bfloat16"
            or not isinstance(shape[1], list)
            or len(shape[1]) != 3
            or shape[1][0] * shape[1][1] * shape[1][2] * 2 != PAGE_BYTES
        ):
            raise ValueError(f"Unexpected rank-{rank} {kind} KV geometry or page size")
    if layout["full"][1] != [4, 32, 256] or layout["conv"][1] != [4, 4, 2048]:
        raise ValueError(f"Unexpected rank-{rank} TP2 attention or conv layout")
    if record.get("bound") != KV_COUNTS:
        raise ValueError(f"Unexpected rank-{rank} cache counts")
    return {
        "rank": rank,
        "target": record["target"],
        "sampler": record["sampler"],
        "rejection": record["rejection"],
        "bound": record["bound"],
        "layout": record["layout"],
        "status": record["status"],
        "tp": TP,
        "page_bytes": PAGE_BYTES,
    }


def ensure_no_draft_evidence(arm_dir):
    arm_dir = Path(arm_dir)
    for name in DRAFT_ROOT_FILES:
        if (arm_dir / name).exists():
            raise ValueError(f"Target-only arm contains unexpected DSpark evidence {name}")
    if list(arm_dir.glob("rank-*")):
        raise ValueError("Target-only arm contains unexpected per-rank DSpark evidence")


def validate_worker_evidence(arm_dir, arm, sampler, identity_summary, slots=None, profile=None):
    arm_dir = Path(arm_dir)
    expected_files = sorted(f"worker-{rank}.json" for rank in range(EXPECTED_GPU_COUNT))
    actual = sorted(path.name for path in arm_dir.glob("worker-*.json"))
    if actual != expected_files:
        raise ValueError("Missing or unexpected per-rank worker evidence")
    formats = expected_mini_formats()
    visits = expected_mini_visits()
    runtime_summary = identity_summary["runtime"]
    devices = identity_summary["devices"]
    allocation = identity_summary["allocation"]
    rocr = allocation["env"].get("ROCR_VISIBLE_DEVICES")
    workers = []
    receipts = []
    directories = None
    if arm == "dspark":
        directories = draft_evidence.worker_directories(arm_dir, TP)
        for name in (
            "draft.json",
            "joint.json",
            "draft-calls.jsonl",
            "draft-worker.jsonl",
            "draft-execution.json",
            "snapshot.json",
            "draft-checkpoint.json",
            "verifier-routes.jsonl",
        ):
            if (arm_dir / name).exists():
                raise ValueError("TP2 DSpark evidence contains unexpected root TP1 file")
    else:
        ensure_no_draft_evidence(arm_dir)
    for rank in range(EXPECTED_GPU_COUNT):
        path = arm_dir / f"worker-{rank}.json"
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing regular worker-{rank}.json")
        record = read(path)
        if not isinstance(record, dict):
            raise ValueError(f"Malformed worker-{rank}.json")
        expected_method = "none" if arm == "target" else "dspark"
        if (
            type(record.get("rank")) is not int
            or record["rank"] != rank
            or record.get("method") != expected_method
            or record.get("model") != "vllm_cdna2.models.inkling2_mini.mini"
            or record.get("experts") != "vllm_cdna2.models.inkling2.backend.moe"
            or record.get("loop_passes") != 3
            or record.get("visits") != visits
            or record.get("formats") != formats
            or record.get("activation") != "nvfp4/mxfp8"
            or record.get("kv") != "bfloat16"
            or record.get("vllm") != runtime_summary["check_version"]
            or record.get("site_sha256") != runtime_summary["site_hash"]
            or record.get("mini_fusion") is not None
            or record.get("fusion_enabled") is not False
            or "dspark_fusion" in record
            or record.get("device_name") != devices[rank]["name"]
            or "MI210" not in str(record.get("device_name"))
            or record.get("rocr") != rocr
        ):
            raise ValueError(f"Unexpected Mini backend, precision or agent on worker {rank}")
        workers.append(
            {
                "rank": rank,
                "device_name": record["device_name"],
                "method": record["method"],
                "vllm": record["vllm"],
                "site_sha256": record["site_sha256"],
            }
        )
        if arm == "dspark":
            rank_dir = directories[rank]
            draft_path = rank_dir / "draft.json"
            joint_path = rank_dir / "joint.json"
            if not draft_path.is_file() or not joint_path.is_file():
                raise ValueError(f"Missing rank-{rank} draft or cache receipt")
            if read(draft_path) != dspark.expected_dispatch():
                raise ValueError(f"Unexpected rank-{rank} draft dispatch")
            receipts.append(
                validate_joint_receipt(read(joint_path), rank, sampler, slots=slots, profile=profile)
            )
            for name in ("draft-calls.jsonl", "draft-worker.jsonl", "draft-execution.json"):
                extra = rank_dir / name
                if not extra.is_file() or extra.is_symlink():
                    raise ValueError(f"Missing rank-{rank} {name}")
    return {"workers": workers, "receipts": receipts}


def validate_draft_evidence(arm_dir, sampler, plan):
    arm_dir = Path(arm_dir)
    marker_path = arm_dir / obs.MARKER
    phase_path = arm_dir / "draft-phase.json"
    schedule_path = arm_dir / obs.SCHEDULE
    for path in (marker_path, phase_path, schedule_path):
        if not path.is_file() or path.is_symlink():
            raise ValueError("Missing DSpark observation evidence")
    marker = read(marker_path)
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
    expected_phases = [PHASES[cohort] for cohort in ("c1", "c2", "parity")]
    if (
        not isinstance(phase_marker, dict)
        or phase_marker.get("start_id") != start_id
        or phase_marker.get("phase") not in expected_phases
        or phase_marker.get("observe_requested_steps") is not True
    ):
        raise ValueError("Stale or incomplete DSpark phase marker")
    schedule = rows(schedule_path)
    if not schedule:
        raise ValueError("Empty DSpark scheduler evidence")
    issued, returned = [], []
    for event in schedule:
        if not isinstance(event, dict) or type(event.get("returned")) is not bool:
            raise ValueError("Malformed DSpark scheduler event")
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
        slots = event.get("slots")
        if not isinstance(slots, list) or not slots:
            raise ValueError("Missing DSpark scheduler slots")
    phases = [event["phase"] for event in issued]
    if phases not in (expected_phases, ["startup", *expected_phases]):
        raise ValueError("Missing or reordered DSpark measurement phases")
    entries = {entry["case"]: entry for entry in plan}
    cohort_cases = {"c1": ["c1"], "c2": ["c2-0", "c2-1"], "parity": ["parity"]}
    phase_cases = {PHASES[cohort]: cases for cohort, cases in cohort_cases.items()}
    returned_by_seq = {event["seq"]: event for event in returned}
    phase_max_slots = {}
    for event in issued:
        phase = event["phase"]
        if event.get("preempted") is not False or event.get("configured_steps") != 7:
            raise ValueError("Unexpected DSpark scheduler preemption or depth")
        if type(event.get("skip_drafts")) is not bool:
            raise ValueError("Missing DSpark scheduler draft-skip evidence")
        slots = event["slots"]
        if phase == "startup":
            cases = []
        else:
            cases = phase_cases[phase]
            if len(slots) > len(cases):
                raise ValueError("DSpark scheduler slot count exceeds request cohort")
            phase_max_slots[phase] = max(phase_max_slots.get(phase, 0), len(slots))
        for slot in slots:
            if not isinstance(slot, dict):
                raise ValueError("Malformed scheduled slot")
            _require_hex(slot.get("owner_sha256"), "scheduled owner")
            for key in ("prompt_tokens", "max_tokens", "output_tokens", "computed", "width", "incoming"):
                if type(slot.get(key)) is not int or slot[key] < 0:
                    raise ValueError(f"Invalid scheduled slot {key}")
            if slot["width"] <= 0 or slot["incoming"] > 7 or slot["prompt_tokens"] <= 0:
                raise ValueError("Invalid scheduled slot geometry")
            for key in ("placeholders", "pending_steps", "minimum"):
                if type(slot.get(key)) is not int or slot[key] < 0:
                    raise ValueError(f"Invalid scheduled slot {key}")
            for key in ("admitted", "unused", "intermediate", "cap_guaranteed"):
                if type(slot.get(key)) is not bool:
                    raise ValueError(f"Invalid scheduled slot {key}")
            if cases and slot["max_tokens"] not in {entries[case]["cap"] for case in cases}:
                raise ValueError("Unexpected DSpark scheduler request cap")
            if cases and slot["prompt_tokens"] not in {entries[case]["prompt_tokens"] for case in cases}:
                raise ValueError("Unexpected DSpark scheduler prompt length")
        ret = returned_by_seq[event["seq"]]
        if ret.get("seq") != event["seq"] or ret.get("phase") != phase:
            raise ValueError("DSpark scheduler return identity mismatch")
        owners = [slot["owner_sha256"] for slot in event["slots"]]
        ret_owners = [slot.get("owner_sha256") for slot in ret["slots"] if isinstance(slot, dict)]
        if len(set(owners)) != len(owners) or sorted(owners) != sorted(ret_owners):
            raise ValueError("DSpark return owners differ from issue")
        for slot in ret["slots"]:
            if not isinstance(slot, dict):
                raise ValueError("Malformed returned slot")
            _require_hex(slot.get("owner_sha256"), "returned owner")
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
            if "computed" in slot and slot["computed"] is not None:
                if type(slot["computed"]) is not int or slot["computed"] < 0:
                    raise ValueError("Invalid returned computed position")
    for phase, cases in phase_cases.items():
        if phase_max_slots.get(phase, 0) != len(cases):
            raise ValueError("DSpark scheduler lacks a full-concurrency decode phase")
    directories = draft_evidence.worker_directories(arm_dir, TP)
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
        if not calls or len(calls) != len(workers) or len(calls) != len(issued):
            raise ValueError(f"Incomplete rank-{rank} DSpark worker calls")
        if [row.get("seq") for row in calls] != list(range(len(calls))):
            raise ValueError(f"Missing or reordered rank-{rank} DSpark calls")
        if [row.get("seq") for row in workers] != list(range(len(workers))):
            raise ValueError(f"Missing or reordered rank-{rank} DSpark workers")
        execution = read(execution_path)
        if execution != dict(speculator="MiniDSparkSpeculator", modes=["decode-graph"], width=8):
            raise ValueError(f"Invalid rank-{rank} DSpark lifetime execution")
        call_signatures, worker_signatures = [], []
        graph_calls = 0
        for seq, (call, worker, issue) in enumerate(zip(calls, workers, issued, strict=True)):
            if not isinstance(call, dict) or not isinstance(worker, dict):
                raise ValueError(f"Malformed rank-{rank} DSpark call")
            phase = issue["phase"]
            if (
                call.get("start_id") != start_id
                or call.get("seq") != seq
                or call.get("phase") != phase
                or call.get("speculator") != "MiniDSparkSpeculator"
                or call.get("query_width") != 8
                or type(call.get("requested_steps")) is not int
                or call["requested_steps"] not in (0, 7)
                or issue.get("skip_drafts") is not (call["requested_steps"] == 0)
            ):
                raise ValueError(f"Invalid rank-{rank} DSpark call identity")
            num_reqs = call.get("num_reqs")
            scheduled = call.get("scheduled")
            prefilling = call.get("is_prefilling")
            if (
                type(num_reqs) is not int
                or num_reqs != len(issue["slots"])
                or num_reqs < 1
                or not isinstance(scheduled, list)
                or len(scheduled) != num_reqs
                or any(type(value) is not int or value <= 0 for value in scheduled)
                or type(call.get("width")) is not int
                or call["width"] != sum(scheduled)
                or type(call.get("padded")) is not int
                or not call["width"] <= call["padded"] <= 512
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
            if phase == "startup":
                kind = "startup"
            elif call["requested_steps"] == 7:
                kind = draft_evidence.classify(call, "decode-graph", 8)
                if kind not in ("prefill", "mixed", "serial", "batched"):
                    raise ValueError(f"Invalid rank-{rank} DSpark decode call")
                if kind in ("prefill", "mixed"):
                    # Prefill/mixed admission can be eager; decode must be a FULL graph.
                    if call["execution"] not in ("eager", "decode-graph"):
                        raise ValueError(f"Invalid rank-{rank} DSpark prefill execution")
            else:
                if call["execution"] is not None:
                    raise ValueError(f"Unexpected rank-{rank} DSpark context-only execution")
                if all(prefilling) and call["draft_tokens"] == 0 and not call["decode_graph_eligible"]:
                    kind = "context"
                else:
                    if (
                        call["has_prefill"]
                        or scheduled != [8] * num_reqs
                        or call["draft_tokens"] != 7 * num_reqs
                        or not call["decode_graph_eligible"]
                    ):
                        raise ValueError(f"Unresolved rank-{rank} DSpark context-only call")
                    kind = "terminal"
            if (
                worker.get("start_sha256") != start_sha
                or worker.get("seq") != seq
                or worker.get("phase") != phase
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
                _require_hex(slot.get("owner_sha256"), "worker owner")
                for key, low, high in (
                    ("slot", 0, 3),
                    ("width", 1, 512),
                    ("incoming", 0, 7),
                    ("computed", 0, 4095),
                    ("prompt_tokens", 1, 4096),
                ):
                    value = slot.get(key)
                    if type(value) is not int or not low <= value <= high:
                        raise ValueError(f"Invalid rank-{rank} DSpark worker slot {key}")
            if (
                [slot["width"] for slot in slots] != scheduled
                or sum(slot["incoming"] for slot in slots) != call["draft_tokens"]
                or len({slot["owner_sha256"] for slot in slots}) != num_reqs
                or sorted(slot["owner_sha256"] for slot in slots)
                != sorted(slot["owner_sha256"] for slot in issue["slots"])
            ):
                raise ValueError(f"Rank-{rank} DSpark worker geometry differs from call")
            if kind in ("serial", "batched"):
                if worker["replays"] != 1 or worker["graph_reqs"] != num_reqs or worker["generations"] != 0:
                    raise ValueError(f"Rank-{rank} DSpark graph replay evidence mismatch")
                if call["execution"] != "decode-graph":
                    raise ValueError(f"Rank-{rank} DSpark decode fell back to eager")
                graph_calls += 1
            elif kind in ("context", "terminal"):
                if worker["replays"] != 0 or worker["graph_reqs"] != 0 or worker["generations"] != 0:
                    raise ValueError(f"Rank-{rank} DSpark context-only execution recorded")
            call_signatures.append(
                (
                    phase,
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
                    phase,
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
        elif first_signatures != (call_signatures, worker_signatures):
            raise ValueError("Inconsistent per-rank DSpark worker streams")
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
    verified = 0
    for event, ret in zip(issued, returned, strict=True):
        for returned_slot in ret["slots"]:
            issue_slot = next(
                slot for slot in event["slots"] if slot["owner_sha256"] == returned_slot["owner_sha256"]
            )
            if returned_slot.get("proposed") is not None and returned_slot.get("verified") is not None:
                if returned_slot["verified"] > returned_slot["proposed"]:
                    raise ValueError("Verified DSpark drafts exceed proposals")
                if returned_slot["proposed"] == returned_slot["verified"] and returned_slot["proposed"] > 0:
                    verified += 1
            if "computed" in returned_slot and returned_slot["computed"] is not None:
                if returned_slot["computed"] > issue_slot["computed"] + issue_slot["width"]:
                    raise ValueError("DSpark computed position advanced past scheduled width")
    if verified < 1:
        raise ValueError("Missing DSpark verification evidence")
    return {
        "schema_version": SCHEMA_VERSION,
        "tp": TP,
        "start_id": start_id,
        "phases": phases,
        "ranks": rank_summaries,
        "scheduler": {
            "schedule_sha256": sha(schedule_path),
            "issues": len(issued),
            "returns": len(returned),
            "verified": verified,
        },
    }


def _require_hex(value, label):
    if not isinstance(value, str) or HEX64.fullmatch(value) is None:
        raise ValueError(f"Invalid {label}")


# ---------------------------------------------------------------------------
# Identity validation, manifests and event lifecycle.


def validate_identity(record):
    if not isinstance(record, dict):
        raise ValueError("Missing identity.json")
    if record.get("schema_version") != SCHEMA_VERSION or record.get("gate") != GATE:
        raise ValueError("Invalid identity schema")
    if record.get("kind") != "runner":
        raise ValueError("Unexpected identity kind")
    if record.get("tp") != TP or record.get("profile") != PROFILE:
        raise ValueError("TP2 4K identity mismatch")
    if record.get("status") != "complete":
        raise ValueError(f"Inventory status is {record.get('status')!r}")
    if record.get("failure") is not None:
        raise ValueError("Complete identity records a failure")
    model = record.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Missing model path identity")
    allocation = record.get("allocation")
    if not isinstance(allocation, dict) or not isinstance(allocation.get("env"), dict):
        raise ValueError("Missing allocation record")
    host = allocation.get("hostname")
    if allocation_error(allocation["env"], host) is not None:
        raise ValueError("Invalid allocation record")
    expected_allocation = validate_allocation(allocation["env"], host)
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
    for field, (_, pattern) in PROVENANCE_KEYS.items():
        value = provenance.get(field)
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise ValueError(f"Invalid provenance {field}")
    memory = validate_memory_entitlement(record.get("memory_entitlement"))
    runtime_summary = validate_runtime(record.get("runtime"))
    if runtime_summary["hostname"] != host:
        raise ValueError("Runtime hostname differs from allocation hostname")
    checkpoint = validate_checkpoint(record.get("checkpoint"))
    if record["checkpoint"].get("path") != model:
        raise ValueError("Checkpoint path differs from identity model path")
    devices = validate_devices(record.get("devices"))
    placements = validate_device_placements(record.get("device_placements"), expected_allocation, devices)
    return {
        "job_id": allocation["job_id"],
        "partition": allocation["partition"],
        "hostname": host,
        "tp": TP,
        "profile": PROFILE,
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


def write_manifest(out, gate=GATE):
    out = Path(out)
    files = {}
    for path in sorted(out.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(out).as_posix()
        if relative in ("manifest.json", "review.json", "comparison.json"):
            continue
        files[relative] = sha(path)
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "gate": gate,
        "algorithm": "sha256",
        "files": files,
    }
    save(out / "manifest.json", manifest)
    return manifest


def validate_manifest(attempt, gate=GATE):
    attempt = Path(attempt)
    path = attempt / "manifest.json"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing manifest.json")
    manifest = read(path)
    if not isinstance(manifest, dict):
        raise ValueError("Malformed manifest.json")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unexpected manifest schema version")
    if manifest.get("gate") != gate:
        raise ValueError("Unexpected manifest gate")
    if manifest.get("algorithm") != "sha256":
        raise ValueError("Unsupported manifest algorithm")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError("Missing manifest file digests")
    for name, file_digest in files.items():
        if not isinstance(name, str) or name.startswith("/") or ".." in Path(name).parts:
            raise ValueError("Invalid manifest path")
        if not isinstance(file_digest, str) or HEX64.fullmatch(file_digest) is None:
            raise ValueError(f"Invalid manifest digest for {name}")
    required = {"identity.json", "events.jsonl"}
    if not required <= set(files):
        raise ValueError("Manifest is missing required evidence files")
    for name, file_digest in files.items():
        path = attempt / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing manifest evidence file {name}")
        if sha(path) != file_digest:
            raise ValueError(f"Manifest digest mismatch for {name}")
    ignored = {
        "manifest.json",
        "review.json",
        "comparison.json",
        "slurm-accounting.json",
        "sacct.json",
        "accounting.json",
    }
    actual = {
        path.relative_to(attempt).as_posix()
        for path in attempt.rglob("*")
        if path.is_file() and path.name not in ignored
    }
    extra = sorted(actual - set(files))
    if extra:
        raise ValueError(f"Unlisted evidence file {extra[0]}")
    return len(files)


def validate_events(attempt, expected_status="complete"):
    path = Path(attempt) / "events.jsonl"
    if not path.is_file() or path.is_symlink():
        raise ValueError("Missing events.jsonl")
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError("Empty event log")
    events = []
    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError("Malformed event line") from exc
        if not isinstance(event, dict) or not isinstance(event.get("event"), str):
            raise ValueError("Malformed event record")
        events.append(event)
    if events[0].get("event") != "start":
        raise ValueError("Missing start event")
    if any(event.get("event") == "start" for event in events[1:]):
        raise ValueError("Repeated start event")
    if any(event.get("event") in ("complete", "failed", "cancelled") for event in events[:-1]):
        raise ValueError("Early terminal event")
    last = events[-1]
    if last.get("event") not in ("complete", "failed", "cancelled"):
        raise ValueError("Missing terminal event")
    if expected_status == "complete":
        if last.get("event") != "complete" or last.get("status") != "complete":
            raise ValueError("Attempt did not complete")
        if any(event.get("event") in ("failed", "cancelled") for event in events):
            raise ValueError("Failed event on complete attempt")
    elif expected_status == "failed":
        if last.get("event") != "failed" or last.get("status") != "failed":
            raise ValueError("Failed attempt lacks failed event")
        if not isinstance(last.get("failure"), str) or not last["failure"].strip():
            raise ValueError("Failed event lacks failure reason")
    else:
        raise ValueError("Unexpected expected event status")
    return [event["event"] for event in events]


def scan_attempt_for_token_arrays(root):
    root = Path(root)
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.suffix in (".json", ".jsonl"):
            assert_no_token_arrays_file(path)
    return True


# ---------------------------------------------------------------------------
# Arm/order execution helpers.


def compare_arm_timings(target_timing, dspark_timing):
    target_c1 = target_timing["c1"]["decode_tps"]
    dspark_c1 = dspark_timing["c1"]["decode_tps"]
    target_c2 = target_timing["c2"]["aggregate_tps"]
    dspark_c2 = dspark_timing["c2"]["aggregate_tps"]
    if any(value <= 0 or not math.isfinite(value) for value in (target_c1, dspark_c1, target_c2, dspark_c2)):
        raise ValueError("Non-positive timing metric")
    speedup_c1 = dspark_c1 / target_c1
    speedup_c2 = dspark_c2 / target_c2
    criteria = {
        "speedup_c1_gt_1_3": speedup_c1 > SPEEDUP_MIN,
        "dspark_c1_decode_gt_50": dspark_c1 > C1_DECODE_MIN_TPS,
        "dspark_c2_aggregate_gt_80": dspark_c2 > C2_AGGREGATE_MIN_TPS,
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "metrics": {
            "target_c1_decode_tps": target_c1,
            "dspark_c1_decode_tps": dspark_c1,
            "target_c2_aggregate_tps": target_c2,
            "dspark_c2_aggregate_tps": dspark_c2,
            "speedup_c1": speedup_c1,
            "speedup_c2": speedup_c2,
        },
        "criteria": criteria,
        "all_passed": all(criteria.values()),
    }


def match_arms(target_rows, dspark_rows, sampler):
    target = {row["case"]: row for row in target_rows}
    dspark = {row["case"]: row for row in dspark_rows}
    if list(target) != list(PLAN_ORDER) or list(dspark) != list(PLAN_ORDER):
        raise ValueError("Arm request cases differ from the pinned plan")
    for case in PLAN_ORDER:
        left, right = target[case], dspark[case]
        for key in (
            "recipe",
            "prompt_tokens",
            "prompt_sha256",
            "cap",
            "temperature",
            "seed",
            "ignore_eos",
            "stream",
        ):
            if left.get(key) != right.get(key):
                raise ValueError(f"Matched arm input differs for {case}: {key}")
        if case == "parity" and left["output_sha256"] != right["output_sha256"]:
            raise ValueError("Greedy parity digest differs between target-only and DSpark")
        if sampler == "greedy" and left["output_sha256"] != right["output_sha256"]:
            raise ValueError(f"Greedy output digest differs between arms for {case}")
    return True


def validate_arm(arm_dir, arm, sampler, model, plan, identity_summary):
    arm_dir = Path(arm_dir)
    validate_server_evidence(arm_dir, arm, sampler, model=model)
    worker_summary = validate_worker_evidence(arm_dir, arm, sampler, identity_summary, profile=PROFILE)
    records_path = arm_dir / "requests.jsonl"
    timing_path = arm_dir / "timing.json"
    if not records_path.is_file() or not timing_path.is_file():
        raise ValueError("Missing request or timing evidence")
    records = rows(records_path)
    saved_timing = read(timing_path)
    timing = validate_request_records(records, sampler, saved_timing)
    graphs_path = arm_dir / "graphs.json"
    memory_path = arm_dir / "memory.json"
    if not graphs_path.is_file() or not memory_path.is_file():
        raise ValueError("Missing graph or memory evidence")
    graphs = validate_graphs(arm_dir, arm, plan, read(graphs_path))
    bdfs = placement_bdf_map(identity_summary["placements"])
    device_bytes = {rank: item["bytes"] for rank, item in enumerate(identity_summary["devices"])}
    memory = validate_memory(arm_dir, read(memory_path), bdfs, device_bytes)
    draft = None
    if arm == "dspark":
        draft_path = arm_dir / "draft-evidence.json"
        if not draft_path.is_file():
            raise ValueError("Missing draft-evidence.json")
        draft = validate_draft_evidence(arm_dir, sampler, plan)
        if read(draft_path) != draft:
            raise ValueError("Draft evidence summary mismatch")
    return {
        "workers": worker_summary["workers"],
        "receipts": worker_summary["receipts"],
        "timing": timing,
        "graphs": graphs,
        "memory": memory,
        "draft": draft,
    }


def validate_order(order_dir, order, sampler, model, identity_summary):
    order_dir = Path(order_dir)
    if order not in ORDERS:
        raise ValueError(f"Unknown launch order: {order!r}")
    pass_path = order_dir / "pass.json"
    if not pass_path.is_file():
        raise ValueError("Missing pass.json")
    plan = request_plan(sampler)
    expected_pass = {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE,
        "order": order,
        "sampler": sampler,
        "model": model,
        "plan": plan_public(sampler),
    }
    if read(pass_path) != expected_pass:
        raise ValueError("Order pass metadata mismatch")
    expected_dirs = {"target", "dspark"}
    actual_dirs = {path.name for path in order_dir.iterdir() if path.is_dir()}
    if actual_dirs != expected_dirs:
        raise ValueError("Missing or unexpected arm directories")
    arms = {}
    warnings = []
    for arm in ("target", "dspark"):
        arm_summary = validate_arm(order_dir / arm, arm, sampler, model, plan, identity_summary)
        arms[arm] = arm_summary
        if arm_summary["memory"]["available"] is False:
            warnings.append(
                f"{order}/{arm} per-rank HBM mapping unavailable: {arm_summary['memory']['reason']}"
            )
    target_records = rows(order_dir / "target" / "requests.jsonl")
    dspark_records = rows(order_dir / "dspark" / "requests.jsonl")
    match_arms(target_records, dspark_records, sampler)
    summary = compare_arm_timings(arms["target"]["timing"], arms["dspark"]["timing"])
    summary_path = order_dir / "summary.json"
    if not summary_path.is_file():
        raise ValueError("Missing order summary.json")
    if read(summary_path) != summary:
        raise ValueError("Order summary mismatch")
    return {
        "order": order,
        "arms": {
            "target": arms["target"]["timing"],
            "dspark": arms["dspark"]["timing"],
        },
        "metrics": summary["metrics"],
        "criteria": summary["criteria"],
        "all_passed": summary["all_passed"],
        "graphs": {
            arm: {"needed": arms[arm]["graphs"]["needed"], "observed": arms[arm]["graphs"]["observed"]}
            for arm in ("target", "dspark")
        },
        "memory": {arm: arms[arm]["memory"]["available"] for arm in ("target", "dspark")},
        "draft": arms["dspark"]["draft"],
        "target_parity_sha256": next(
            row["output_sha256"] for row in target_records if row["case"] == "parity"
        ),
        "warnings": warnings,
    }


def build_rollback_record(parity_sha256, reference_sha256):
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "complete",
        "restart": "fresh-target-server",
        "profile_disabled": True,
        "dspark_opt_in_disabled": True,
        "parity_sha256": parity_sha256,
        "reference_sha256": reference_sha256,
        "matched": parity_sha256 == reference_sha256,
    }


def validate_rollback(rollback_dir, sampler, model, identity_summary, reference_sha256):
    rollback_dir = Path(rollback_dir)
    if not rollback_dir.is_dir():
        raise ValueError("Missing rollback evidence")
    validate_server_evidence(rollback_dir, "target", sampler, model=model)
    validate_worker_evidence(rollback_dir, "target", sampler, identity_summary, profile=PROFILE)
    ensure_no_draft_evidence(rollback_dir)
    requests_path = rollback_dir / "requests.jsonl"
    record_path = rollback_dir / "rollback.json"
    if not requests_path.is_file() or not record_path.is_file():
        raise ValueError("Missing rollback request or summary evidence")
    records = rows(requests_path)
    entry = {item["case"]: item for item in request_plan(sampler)}["parity"]
    if len(records) != 1:
        raise ValueError("Rollback run must contain one parity request")
    validate_request_row(records[0], entry, sampler)
    expected = build_rollback_record(records[0]["output_sha256"], reference_sha256)
    if read(record_path) != expected:
        raise ValueError("Rollback evidence mismatch")
    if expected["matched"] is not True:
        raise ValueError("Rollback parity digest differs from target-only reference")
    return {
        "matched": True,
        "parity_sha256": expected["parity_sha256"],
        "reference_sha256": reference_sha256,
    }


def _prepare_output(out):
    out = Path(out)
    if out.exists():
        if not out.is_dir() or any(out.iterdir()):
            raise FileExistsError(f"Use a fresh output directory: {out}")
    else:
        out.mkdir(parents=True)
    return out


def _mark_phase(directory, start_id, phase):
    save(
        Path(directory) / "draft-phase.json",
        {"start_id": start_id, "phase": phase, "observe_requested_steps": True},
    )


def run_arm(arm_dir, arm, sampler, model, identity_summary, plan, validation_path=None):
    arm_dir = Path(arm_dir)
    if arm_dir.exists():
        raise FileExistsError(f"Use a fresh arm directory: {arm_dir}")
    arm_dir.mkdir(parents=True)
    port = _free_loopback_port()
    command = expected_command(arm, sampler, model=model, port=port)
    env = server_env(arm_dir, os.environ)
    save(arm_dir / "server-command.json", command)
    save(arm_dir / "server-config.json", server_config_record(command, arm, sampler, model, env, arm_dir))
    logs_dir = arm_dir / "logs"
    logs_dir.mkdir()
    log_path = logs_dir / "server.log"
    start_id = uuid.uuid4().hex if arm == "dspark" else None
    if arm == "dspark":
        obs.arm_native(arm_dir, start_id)
        dspark_pair = _mark_phase
        dspark_pair(arm_dir, start_id, "startup")
    process = None
    log_handle = None
    sampler_thread = _MemorySampler(arm_dir)
    public_rows = []
    try:
        log_handle = log_path.open("w", encoding="utf-8")
        sampler_thread.start()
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
                raise RuntimeError("Mini exited during startup; see logs/server.log")
            try:
                _http_json(base, "/health", timeout=2)
                break
            except (OSError, ValueError):
                if time.monotonic() - started > STARTUP_TIMEOUT_SECONDS:
                    raise TimeoutError("Mini startup deadline") from None
                time.sleep(2)
        save(arm_dir / "startup.json", {"seconds": time.monotonic() - started})
        phase_groups = [("c1", ["c1"]), ("c2", ["c2-0", "c2-1"]), ("parity", ["parity"])]
        entries = {entry["case"]: entry for entry in request_plan(sampler)}
        for cohort, cases in phase_groups:
            phase = PHASES[cohort]
            if arm == "dspark":
                _mark_phase(arm_dir, start_id, phase)
            group = [entries[case] for case in cases]
            public, raw_rows = run_cohort(base, group, phase)
            public_rows.extend(public)
            save_rows(arm_dir / "requests.jsonl", public_rows)
            if any(row["status"] != "complete" for row in public):
                raise ValueError(f"Incomplete request stream in {cohort}")
            if arm == "dspark":
                obs.wait_for_returns(arm_dir, phase, timeout=60, native_size=len(group))
            if (
                cohort == "c1"
                and arm == "dspark"
                and sampler == "probabilistic"
                and validation_path is not None
            ):
                validation = run_request_validation(base, PROFILE, sampler, schedule_dir=arm_dir)
                save(validation_path, validation)
                if validation["status"] != "pass":
                    raise ValueError("Live probabilistic request-validation gate failed")
        time.sleep(GRAPH_DRAIN_SECONDS)
    finally:
        try:
            if process is not None:
                stop_process_group(process)
        finally:
            if log_handle is not None:
                log_handle.close()
            sampler_thread.stop()
    validate_server_evidence(arm_dir, arm, sampler, model=model)
    workers = validate_worker_evidence(arm_dir, arm, sampler, identity_summary, profile=PROFILE)
    timing = validate_request_records(public_rows, sampler)
    save(arm_dir / "timing.json", timing)
    graphs = build_graph_summary(arm_dir, arm, plan)
    save(arm_dir / "graphs.json", graphs)
    validate_graphs(arm_dir, arm, plan, graphs)
    bdfs = placement_bdf_map(identity_summary["placements"])
    memory = build_memory_record(arm_dir, bdfs)
    device_bytes = {rank: item["bytes"] for rank, item in enumerate(identity_summary["devices"])}
    validate_memory(arm_dir, memory, bdfs, device_bytes)
    save(arm_dir / "memory.json", memory)
    if arm == "dspark":
        draft = validate_draft_evidence(arm_dir, sampler, plan)
        save(arm_dir / "draft-evidence.json", draft)
    return {"timing": timing, "graphs": graphs, "memory": memory, "workers": workers}


def run_order(order_dir, order, sampler, model, identity_summary, validation_path=None):
    order_dir = Path(order_dir)
    order_dir.mkdir(parents=True)
    plan = request_plan(sampler)
    save(
        order_dir / "pass.json",
        {
            "schema_version": SCHEMA_VERSION,
            "gate": GATE,
            "order": order,
            "sampler": sampler,
            "model": model,
            "plan": plan_public(sampler),
        },
    )
    arms = {}
    for arm in ORDERS[order]:
        arms[arm] = run_arm(
            order_dir / arm,
            arm,
            sampler,
            model,
            identity_summary,
            plan,
            validation_path=validation_path,
        )
    summary = compare_arm_timings(arms["target"]["timing"], arms["dspark"]["timing"])
    save(order_dir / "summary.json", summary)
    return summary


def run_rollback(rollback_dir, sampler, model, identity_summary, reference_sha256):
    rollback_dir = Path(rollback_dir)
    if rollback_dir.exists():
        raise FileExistsError(f"Use a fresh rollback directory: {rollback_dir}")
    rollback_dir.mkdir(parents=True)
    port = _free_loopback_port()
    command = expected_command("target", sampler, model=model, port=port)
    env = server_env(rollback_dir, os.environ)
    save(rollback_dir / "server-command.json", command)
    save(
        rollback_dir / "server-config.json",
        server_config_record(command, "target", sampler, model, env, rollback_dir),
    )
    logs_dir = rollback_dir / "logs"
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
                raise RuntimeError("Rollback Mini exited during startup")
            try:
                _http_json(base, "/health", timeout=2)
                break
            except (OSError, ValueError):
                if time.monotonic() - started > STARTUP_TIMEOUT_SECONDS:
                    raise TimeoutError("Rollback startup deadline") from None
                time.sleep(2)
        save(rollback_dir / "startup.json", {"seconds": time.monotonic() - started})
        entry = {item["case"]: item for item in request_plan(sampler)}["parity"]
        public, _ = run_cohort(base, [entry], entry["phase"])
        save_rows(rollback_dir / "requests.jsonl", public)
        if public[0]["status"] != "complete":
            raise ValueError("Incomplete rollback parity request")
    finally:
        try:
            if process is not None:
                stop_process_group(process)
        finally:
            if log_handle is not None:
                log_handle.close()
    validate_server_evidence(rollback_dir, "target", sampler, model=model)
    validate_worker_evidence(rollback_dir, "target", sampler, identity_summary, profile=PROFILE)
    expected = build_rollback_record(public[0]["output_sha256"], reference_sha256)
    save(rollback_dir / "rollback.json", expected)
    if expected["matched"] is not True:
        raise ValueError("Rollback parity digest differs from target-only reference")


def run_qualification(sampler, order, model, output):
    if sampler not in SAMPLERS:
        raise ValueError(f"Unknown Mini DSpark sampler: {sampler!r}")
    if order not in (*ORDERS, "both"):
        raise ValueError("Expected launch order ab, ba or both")
    out = _prepare_output(output)
    events = out / "events.jsonl"
    identity = {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE,
        "kind": "runner",
        "tp": TP,
        "profile": PROFILE,
        "model": model,
        "status": "failed",
        "failure": None,
    }
    append(events, {"event": "start", "gate": GATE, "sampler": sampler, "order": order})
    stage = "allocation"
    try:
        allocation = validate_allocation(os.environ)
        export_effective_rocr(os.environ, allocation)
        identity["allocation"] = allocation
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "provenance"
        identity["provenance"] = validate_provenance(os.environ)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "memory"
        identity["memory_entitlement"] = collect_memory_entitlement()
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "runtime"
        host_metadata = collect_host_metadata()
        import torch

        identity["runtime"] = collect_runtime_identity(torch, host_metadata)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "checkpoint"
        identity["checkpoint"] = verify_checkpoint(model)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        stage = "devices"
        identity["devices"] = collect_devices(torch)
        identity["device_placements"] = collect_device_placements(torch, allocation, identity["devices"])
        probe = dict(identity, status="complete", failure=None)
        identity_summary = validate_identity(probe)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        selected_orders = list(ORDERS) if order == "both" else [order]
        orders_dir = out / "orders"
        orders_dir.mkdir()
        target_parities = {}
        for selected in selected_orders:
            stage = f"order-{selected}"
            kwargs = (
                {"validation_path": out / "request-validation.json"} if sampler == "probabilistic" else {}
            )
            summary = run_order(
                orders_dir / selected,
                selected,
                sampler,
                model,
                identity_summary,
                **kwargs,
            )
            target_parities[selected] = next(
                row["output_sha256"]
                for row in rows(orders_dir / selected / "target" / "requests.jsonl")
                if row["case"] == "parity"
            )
            append(
                events,
                {"event": "progress", "gate": GATE, "stage": stage, "all_passed": summary["all_passed"]},
            )
        if len(set(target_parities.values())) != 1:
            raise ValueError("Target parity reference differs across launch orders")
        stage = "rollback"
        reference = next(iter(target_parities.values()))
        run_rollback(out / "rollback", sampler, model, identity_summary, reference)
        append(events, {"event": "progress", "gate": GATE, "stage": stage})
        # Re-validate the complete evidence tree before declaring success.
        validated_identity = validate_identity(dict(identity, status="complete", failure=None))
        for selected in selected_orders:
            validate_order(orders_dir / selected, selected, sampler, model, validated_identity)
        validate_rollback(out / "rollback", sampler, model, validated_identity, reference)
        if sampler == "probabilistic":
            validation_path = out / "request-validation.json"
            if not validation_path.is_file() or validation_path.is_symlink():
                raise ValueError("Missing live request-validation evidence")
            validate_request_validation_record(read(validation_path), PROFILE, sampler)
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
        print(f"MI210 TP2 qualification failed at {stage}: {failure}", file=sys.stderr)
        rc = 1
    save(out / "identity.json", identity)
    write_manifest(out)
    return rc


# ---------------------------------------------------------------------------
# Offline fail-closed review and comparison.


def resolve_evidence(attempt):
    attempt = Path(attempt)
    if (attempt / "identity.json").is_file():
        return attempt, attempt
    nested = attempt / "evidence"
    if (nested / "identity.json").is_file():
        return nested, attempt
    return attempt, attempt


def _order_summary_public(summary):
    return {
        "metrics": summary["metrics"],
        "criteria": summary["criteria"],
        "all_passed": summary["all_passed"],
        "graphs": summary["graphs"],
        "memory": summary["memory"],
        "target_parity_sha256": summary["target_parity_sha256"],
    }


def _combined_metrics(orders):
    speedups_c1 = [entry["metrics"]["speedup_c1"] for entry in orders.values()]
    speedups_c2 = [entry["metrics"]["speedup_c2"] for entry in orders.values()]
    c1_tps = [entry["metrics"]["dspark_c1_decode_tps"] for entry in orders.values()]
    c2_tps = [entry["metrics"]["dspark_c2_aggregate_tps"] for entry in orders.values()]
    return {
        "order_count": len(orders),
        "speedup_c1_min": min(speedups_c1),
        "speedup_c1_median": statistics.median(speedups_c1),
        "speedup_c1_max": max(speedups_c1),
        "speedup_c2_min": min(speedups_c2),
        "speedup_c2_median": statistics.median(speedups_c2),
        "speedup_c2_max": max(speedups_c2),
        "dspark_c1_decode_tps_min": min(c1_tps),
        "dspark_c2_aggregate_tps_min": min(c2_tps),
        "all_passed": len(orders) == len(ORDERS) and all(entry["all_passed"] for entry in orders.values()),
    }


def review_attempts(attempt_refs, sampler=None):
    if sampler is not None and sampler not in SAMPLERS:
        raise ValueError(f"Unknown Mini DSpark sampler: {sampler!r}")
    failures = []
    warnings = []
    attempts = []
    orders = {}
    order_samplers = {}
    parities = []
    for index, ref in enumerate(attempt_refs):
        evidence, _ = resolve_evidence(ref)
        prefix = f"attempt {index}: "
        info = {"index": index}
        try:
            info["manifest_files"] = validate_manifest(evidence)
        except Exception as exc:
            failures.append(prefix + str(exc))
        try:
            scan_attempt_for_token_arrays(evidence)
        except Exception as exc:
            failures.append(prefix + str(exc))
        identity_summary = None
        identity = None
        try:
            identity_path = evidence / "identity.json"
            if not identity_path.is_file():
                raise ValueError("Missing identity.json")
            identity = read(identity_path)
            identity_summary = validate_identity(identity)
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
            info["events"] = validate_events(evidence, identity.get("status"))
        except Exception as exc:
            failures.append(prefix + str(exc))
        model = identity_summary["model"] if identity_summary is not None else None
        attempt_orders = {}
        attempt_sampler = None
        if identity_summary is not None:
            try:
                orders_dir = evidence / "orders"
                if not orders_dir.is_dir():
                    raise ValueError("Missing orders directory")
                order_names = sorted(path.name for path in orders_dir.iterdir() if path.is_dir())
                if not order_names:
                    raise ValueError("Missing launch order evidence")
                for order in order_names:
                    if order not in ORDERS:
                        raise ValueError(f"Unknown launch order directory {order!r}")
                    if order in orders:
                        raise ValueError(f"Duplicate launch order {order!r} across attempts")
                    pass_path = orders_dir / order / "pass.json"
                    if not pass_path.is_file():
                        raise ValueError(f"Missing {order}/pass.json")
                    pass_data = read(pass_path)
                    order_sampler = pass_data.get("sampler") if isinstance(pass_data, dict) else None
                    if order_sampler not in SAMPLERS:
                        raise ValueError(f"Invalid sampler in {order}/pass.json")
                    if sampler is not None and order_sampler != sampler:
                        raise ValueError(f"Order {order} sampler {order_sampler!r} differs from requested")
                    if attempt_sampler is None:
                        attempt_sampler = order_sampler
                    elif order_sampler != attempt_sampler:
                        raise ValueError("Mixed samplers within one attempt")
                    summary = validate_order(
                        orders_dir / order, order, order_sampler, model, identity_summary
                    )
                    orders[order] = summary
                    order_samplers[order] = order_sampler
                    attempt_orders[order] = _order_summary_public(summary)
                    warnings.extend(summary["warnings"])
                    parities.append(summary["target_parity_sha256"])
            except Exception as exc:
                failures.append(prefix + str(exc))
            if attempt_orders:
                info["orders"] = attempt_orders
                try:
                    if attempt_sampler is None:
                        raise ValueError("Missing sampler for rollback validation")
                    rollback = validate_rollback(
                        evidence / "rollback",
                        attempt_sampler,
                        model,
                        identity_summary,
                        next(iter({entry["target_parity_sha256"] for entry in attempt_orders.values()})),
                    )
                    info["rollback"] = rollback
                except Exception as exc:
                    failures.append(prefix + str(exc))
                if attempt_sampler == "probabilistic":
                    try:
                        validation_path = evidence / "request-validation.json"
                        if not validation_path.is_file() or validation_path.is_symlink():
                            raise ValueError("Missing request-validation.json")
                        validation = validate_request_validation_record(
                            read(validation_path), PROFILE, "probabilistic"
                        )
                        info["request_validation"] = {
                            "status": validation["status"],
                            "profile": validation["profile"],
                            "sampler": validation["sampler"],
                            "case_count": validation["case_count"],
                        }
                    except Exception as exc:
                        failures.append(prefix + str(exc))
            else:
                failures.append(prefix + "Cannot validate rollback without orders")
        attempts.append(info)
    if order_samplers and len(set(order_samplers.values())) != 1:
        failures.append("Launch orders use different samplers")
    inferred_sampler = next(iter(set(order_samplers.values()))) if order_samplers else None
    if sampler is not None and inferred_sampler is not None and inferred_sampler != sampler:
        failures.append("Order samplers differ from requested review sampler")
    missing_orders = sorted(set(ORDERS) - set(orders))
    if missing_orders:
        failures.append("Missing launch order(s): " + ", ".join(missing_orders))
    if parities and len(set(parities)) != 1:
        failures.append("Target parity reference differs across launch orders or attempts")
    for order in sorted(orders):
        summary = orders[order]
        if summary["all_passed"] is not True:
            failed = sorted(key for key, value in summary["criteria"].items() if not value)
            failures.append(f"Order {order} performance criteria failed: {', '.join(failed)}")
    combined = _combined_metrics({order: orders[order] for order in sorted(orders)}) if orders else None
    passed = not failures and len(orders) == len(ORDERS) and combined is not None and combined["all_passed"]
    result = {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE,
        "status": "pass" if passed else "fail",
        "action": "qualify-4k-tp2" if passed else "reject",
        "sampler": inferred_sampler,
        "summary": {
            "attempts": attempts,
            "orders": {order: _order_summary_public(orders[order]) for order in sorted(orders)},
            "combined": combined,
        },
        "warnings": sorted(set(warnings)),
        "non_results": list(NON_RESULTS),
        "failures": failures,
    }
    return result


# ---------------------------------------------------------------------------
# TP1 regression controls on one MI210 GPU.


TP1_GATE = "mi210-tp1-regression"


def tp1_allocation_error(environment, hostname=None):
    if hostname is None:
        hostname = socket.gethostname().split(".")[0]
    if not re.fullmatch(r"[1-9][0-9]*", str(environment.get("SLURM_JOB_ID", ""))):
        return "Expected allocated Slurm job ID"
    if environment.get("SLURM_JOB_PARTITION") != PARTITION:
        return "Expected an allocated MI210 partition"
    if "SLURM_JOB_NUM_NODES" not in environment and "SLURM_NNODES" not in environment:
        return "Expected one allocated node"
    for key in ("SLURM_JOB_NUM_NODES", "SLURM_NNODES"):
        if key in environment and environment[key] != "1":
            return "Expected one allocated node"
    for key in MEMORY_REQUEST_KEYS:
        if key in environment:
            return "Do not request --mem; record observed memory instead"
    if environment.get("SLURM_GPUS_ON_NODE") != "1":
        return "Expected one allocated MI210 GPU"
    mask = environment.get("SLURM_JOB_GPUS")
    try:
        ids = parse_gpu_mask(mask, 1)
    except ValueError:
        return "Expected one-GPU Slurm job mask"
    for key in OPTIONAL_MASK_KEYS:
        if key in environment:
            try:
                optional = parse_gpu_mask(environment[key], 1)
            except ValueError:
                return f"Ambiguous or narrowed {key} mask"
            if optional != ids:
                return f"Ambiguous or narrowed {key} mask"
    if not isinstance(hostname, str) or not hostname.strip():
        return "Missing allocated node hostname"
    slurm_node = environment.get("SLURMD_NODENAME")
    if slurm_node is not None and slurm_node.split(".")[0] != hostname:
        return "Node hostname differs from SLURMD_NODENAME"
    return None


def validate_tp1_allocation(environment, hostname=None):
    if hostname is None:
        hostname = socket.gethostname().split(".")[0]
    error = tp1_allocation_error(environment, hostname)
    if error:
        raise ValueError(error)
    env = allocation_environment(environment)
    ids = parse_gpu_mask(env["SLURM_JOB_GPUS"], 1)
    return {
        "job_id": env["SLURM_JOB_ID"],
        "partition": env["SLURM_JOB_PARTITION"],
        "hostname": hostname,
        "tp": 1,
        "gpu_count": 1,
        "gpu_mask": env["SLURM_JOB_GPUS"],
        "gpu_ids": list(ids),
        "placement": [{"rank": 0, "gpu_id": ids[0]}],
        "env": env,
    }


def tp1_regression_plan():
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": TP1_GATE,
        "partition": PARTITION,
        "tp": 1,
        "length": MODEL_LENGTH,
        "teacher_gap_limit": TEACHER_GAP_LIMIT,
        "teacher_prompt_tokens": list(range(2, 130)),
        "checks": ["teacher_gap_lt_0.02_nat", "4k_greedy_single_vs_batch_parity"],
        "greedy_parity_prompts": [{"length": 512, "token": 151 + index} for index in range(3)],
        "greedy_parity_cap": 8,
    }


def strip_teacher_result(result):
    generated = result["generated"]
    stream = result["stream"]
    prompt = list(range(2, 130))
    ids = generated["token_ids"]
    checks = []
    for row in result["checks"]:
        checks.append(
            {
                "position": row["position"],
                "token": row["token"],
                "teacher_top": row["teacher_top"],
                "teacher_logprob": row["teacher_logprob"],
                "decode_logprob": row["decode_logprob"],
                "difference": row["difference"],
                "passed": row["passed"],
            }
        )
    record = {
        "schema_version": SCHEMA_VERSION,
        "prompt_tokens": len(prompt),
        "prompt_sha256": digest(prompt),
        "ids_sha256": digest(ids),
        "logprobs_sha256": digest(generated["logprobs"]),
        "stream_status": stream["status"],
        "stream_output_sha256": digest(stream["output_token_ids"]),
        "stream_match": result["stream_match"],
        "max_difference": result["max_difference"],
        "checks": checks,
    }
    validate_teacher_record(record)
    return record


def validate_teacher_record(record):
    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Malformed TP1 teacher record")
    assert_no_token_arrays(record, "teacher")
    checks = record.get("checks")
    if not isinstance(checks, list) or len(checks) != 16:
        raise ValueError("Incomplete TP1 teacher checks")
    if (
        record.get("prompt_tokens") != 128
        or not isinstance(record.get("prompt_sha256"), str)
        or HEX64.fullmatch(record["prompt_sha256"]) is None
        or not isinstance(record.get("ids_sha256"), str)
        or HEX64.fullmatch(record["ids_sha256"]) is None
        or not isinstance(record.get("logprobs_sha256"), str)
        or HEX64.fullmatch(record["logprobs_sha256"]) is None
        or record.get("stream_status") != "pass"
        or not isinstance(record.get("stream_output_sha256"), str)
        or HEX64.fullmatch(record["stream_output_sha256"]) is None
        or record.get("stream_match") is not True
    ):
        raise ValueError("Incomplete TP1 teacher stream identity")
    differences = []
    for index, check in enumerate(checks, 1):
        if not isinstance(check, dict):
            raise ValueError("Malformed TP1 teacher check")
        for key in ("teacher_logprob", "decode_logprob", "difference"):
            value = check.get(key)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ValueError("Invalid TP1 teacher logprob")
        if (
            check.get("position") != index
            or type(check.get("token")) is not int
            or check.get("teacher_top") != check.get("token")
            or not math.isclose(
                check["difference"],
                abs(check["teacher_logprob"] - check["decode_logprob"]),
                rel_tol=0.0,
                abs_tol=1e-12,
            )
            or check.get("passed") is not (check["difference"] < TEACHER_GAP_LIMIT)
        ):
            raise ValueError("Invalid TP1 teacher comparison")
        if check["difference"] >= TEACHER_GAP_LIMIT or not check["passed"]:
            raise ValueError("TP1 teacher gap exceeds 0.02 nat")
        differences.append(check["difference"])
    if not math.isclose(record.get("max_difference"), max(differences), rel_tol=0.0, abs_tol=1e-12):
        raise ValueError("TP1 teacher max difference mismatch")
    if record["stream_output_sha256"] != record["ids_sha256"]:
        raise ValueError("TP1 teacher stream mismatch")
    return {
        "max_difference": record["max_difference"],
        "teacher_gap_limit": TEACHER_GAP_LIMIT,
        "checks": len(checks),
        "stream_match": True,
    }


def build_parity_record(prompt_specs, singles, batches):
    rows = []
    for spec in prompt_specs:
        prompt = [spec["token"]] * spec["length"]
        prompt_sha = digest(prompt)
        single_ids = singles[spec["token"]]
        if len(single_ids) != tp1_regression_plan()["greedy_parity_cap"]:
            raise ValueError("Incomplete TP1 greedy single response")
        matches = []
        for order, batch in batches:
            index = order.index(spec["token"])
            observed = batch[index]["token_ids"]
            matches.append(
                {
                    "order": list(order),
                    "single_sha256": digest(single_ids),
                    "observed_sha256": digest(observed),
                    "matched": digest(single_ids) == digest(observed),
                }
            )
        rows.append(
            {
                "length": spec["length"],
                "token": spec["token"],
                "prompt_sha256": prompt_sha,
                "single_sha256": digest(single_ids),
                "matches": matches,
            }
        )
    record = {"schema_version": SCHEMA_VERSION, "cap": 8, "cases": rows}
    validate_parity_record(record)
    return record


def validate_parity_record(record):
    if not isinstance(record, dict) or record.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Malformed TP1 greedy parity record")
    assert_no_token_arrays(record, "parity")
    if record.get("cap") != 8:
        raise ValueError("Wrong TP1 greedy parity cap")
    cases = record.get("cases")
    specs = tp1_regression_plan()["greedy_parity_prompts"]
    if not isinstance(cases, list) or len(cases) != len(specs):
        raise ValueError("Incomplete TP1 greedy parity cases")
    for case, spec in zip(cases, specs, strict=True):
        if (
            not isinstance(case, dict)
            or case.get("length") != spec["length"]
            or case.get("token") != spec["token"]
            or not isinstance(case.get("prompt_sha256"), str)
            or HEX64.fullmatch(case["prompt_sha256"]) is None
            or not isinstance(case.get("single_sha256"), str)
            or HEX64.fullmatch(case["single_sha256"]) is None
        ):
            raise ValueError("Invalid TP1 greedy parity case")
        matches = case.get("matches")
        if not isinstance(matches, list) or len(matches) != 2:
            raise ValueError("Missing TP1 greedy parity batch order")
        orders = [entry.get("order") if isinstance(entry, dict) else None for entry in matches]
        if sorted(orders, key=str) != [[151, 152, 153], [153, 152, 151]]:
            raise ValueError("Unexpected TP1 greedy parity batch orders")
        for entry in matches:
            if (
                not isinstance(entry, dict)
                or entry.get("single_sha256") != case["single_sha256"]
                or not isinstance(entry.get("observed_sha256"), str)
                or HEX64.fullmatch(entry["observed_sha256"]) is None
                or entry.get("matched") is not (entry["observed_sha256"] == case["single_sha256"])
            ):
                raise ValueError("Invalid TP1 greedy parity entry")
            if entry["matched"] is not True:
                raise ValueError("TP1 greedy batch parity mismatch")
    return {"cases": len(cases), "matched": True}


def run_tp1_regression(model, output):
    out = _prepare_output(output)
    events = out / "events.jsonl"
    identity = {
        "schema_version": SCHEMA_VERSION,
        "gate": TP1_GATE,
        "kind": "tp1-regression",
        "tp": 1,
        "position": 0,
        "model": _model_path(str(model)),
        "status": "failed",
        "failure": None,
    }
    append(events, {"event": "start", "gate": TP1_GATE})
    stage = "allocation"
    try:
        allocation = validate_tp1_allocation(os.environ)
        export_effective_rocr(os.environ, allocation)
        identity["allocation"] = allocation
        identity["memory_entitlement"] = collect_memory_entitlement()
        stage = "runtime"
        host_metadata = collect_host_metadata()
        import torch

        identity["runtime"] = collect_runtime_identity(torch, host_metadata)
        if runtime.build_identity() != expected_build_identity(runtime.site_hash()):
            raise ValueError("Unexpected TP1 runtime build profile")
        stage = "checkpoint"
        identity["checkpoint"] = verify_checkpoint(identity["model"])
        stage = "device"
        from vllm_cdna2.plugin import capability

        devices = capability(torch)
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if (
            count != 1
            or len(devices) != 1
            or devices[0].get("arch") != "gfx90a"
            or devices[0].get("supported") is not True
            or "MI210" not in str(devices[0].get("name"))
            or "MI250" in str(devices[0].get("name"))
            or type(devices[0].get("bytes")) is not int
            or devices[0]["bytes"] <= 0
        ):
            raise ValueError("Expected one pinned MI210 gfx90a GPU")
        identity["devices"] = devices
        stage = "teacher"
        from vllm_cdna2.models.mistral5_nano import mini_4k

        private_dir = out / "private-teacher"
        if private_dir.exists():
            raise FileExistsError("Unexpected existing private teacher directory")
        try:
            with serve.serving(mini_4k.trial(Path(identity["model"])), private_dir):
                result = serve.decode_consistency(private_dir, list(range(2, 130)))
            teacher = strip_teacher_result(result)
            save(out / "teacher.json", teacher)
        finally:
            # Remove private raw token arrays after digesting them.
            shutil.rmtree(private_dir, ignore_errors=True)
        stage = "parity"
        plan = tp1_regression_plan()
        prompts = [[spec["token"]] * spec["length"] for spec in plan["greedy_parity_prompts"]]
        with serve.serving(mini_4k.trial(Path(identity["model"])), out / "parity-server"):
            singles = {
                spec["token"]: serve.greedy_batch([[spec["token"]] * spec["length"]], max_tokens=8)[0][
                    "token_ids"
                ]
                for spec in plan["greedy_parity_prompts"]
            }
            batches = [
                ([151, 152, 153], serve.greedy_batch(prompts, max_tokens=8)),
                ([153, 152, 151], serve.greedy_batch(prompts[::-1], max_tokens=8)),
            ]
        parity = build_parity_record(plan["greedy_parity_prompts"], singles, batches)
        save(out / "parity.json", parity)
        summary = {
            "schema_version": SCHEMA_VERSION,
            "status": "complete",
            "teacher_gap_limit": TEACHER_GAP_LIMIT,
            "max_difference": teacher["max_difference"],
            "teacher_checks": len(teacher["checks"]),
            "parity_cases": len(parity["cases"]),
            "parity_matched": True,
        }
        save(out / "tp1-summary.json", summary)
        identity["status"] = "complete"
        identity["failure"] = None
        append(events, {"event": "complete", "status": "complete"})
        rc = 0
    except Exception as exc:
        failure = f"{type(exc).__name__}: {exc}"
        identity["status"] = "failed"
        identity["failure"] = failure
        append(events, {"event": "failed", "status": "failed", "stage": stage, "failure": failure})
        print(f"MI210 TP1 regression failed at {stage}: {failure}", file=sys.stderr)
        rc = 1
    save(out / "identity.json", identity)
    write_manifest(out, TP1_GATE)
    return rc


def validate_tp1_identity(record):
    if not isinstance(record, dict):
        raise ValueError("Missing TP1 identity.json")
    if (
        record.get("schema_version") != SCHEMA_VERSION
        or record.get("gate") != TP1_GATE
        or record.get("kind") != "tp1-regression"
        or record.get("tp") != 1
        or record.get("position") != 0
        or record.get("status") != "complete"
        or record.get("failure") is not None
    ):
        raise ValueError("Invalid or incomplete TP1 identity")
    model = _model_path(record.get("model"))
    allocation = record.get("allocation")
    if not isinstance(allocation, dict) or not isinstance(allocation.get("env"), dict):
        raise ValueError("Missing TP1 allocation record")
    host = allocation.get("hostname")
    if tp1_allocation_error(allocation["env"], host) is not None:
        raise ValueError("Invalid TP1 allocation")
    expected_allocation = validate_tp1_allocation(allocation["env"], host)
    for key in ("job_id", "partition", "hostname", "tp", "gpu_count", "gpu_mask", "gpu_ids", "placement"):
        if allocation.get(key) != expected_allocation.get(key):
            raise ValueError(f"TP1 allocation {key} mismatch")
    memory = validate_memory_entitlement(record.get("memory_entitlement"))
    runtime_summary = validate_runtime(record.get("runtime"))
    if runtime_summary["hostname"] != host:
        raise ValueError("TP1 runtime hostname mismatch")
    checkpoint = validate_checkpoint(record.get("checkpoint"))
    if record["checkpoint"].get("path") != model:
        raise ValueError("TP1 checkpoint path differs from identity model path")
    devices = record.get("devices")
    if (
        not isinstance(devices, list)
        or len(devices) != 1
        or not isinstance(devices[0], dict)
        or devices[0].get("index") != 0
        or devices[0].get("arch") != "gfx90a"
        or devices[0].get("supported") is not True
        or "MI210" not in str(devices[0].get("name"))
        or "MI250" in str(devices[0].get("name"))
        or type(devices[0].get("bytes")) is not int
        or devices[0]["bytes"] <= 0
    ):
        raise ValueError("Invalid TP1 MI210 device record")
    return {
        "job_id": allocation["job_id"],
        "hostname": host,
        "partition": allocation["partition"],
        "model": model,
        "checkpoint": checkpoint,
        "runtime": runtime_summary,
        "site_hash": runtime_summary["site_hash"],
        "memory_entitlement": memory,
        "allocated_gpu_id": expected_allocation["gpu_ids"][0],
    }


def review_tp1_regression(attempt):
    evidence, _ = resolve_evidence(attempt)
    failures = []
    warnings = []
    summary = {}
    try:
        summary["manifest_files"] = validate_manifest(evidence, TP1_GATE)
    except Exception as exc:
        failures.append(str(exc))
    try:
        scan_attempt_for_token_arrays(evidence)
    except Exception as exc:
        failures.append(str(exc))
    identity = None
    try:
        path = evidence / "identity.json"
        if not path.is_file():
            raise ValueError("Missing identity.json")
        identity = read(path)
        summary.update(validate_tp1_identity(identity))
    except Exception as exc:
        failures.append(str(exc))
    try:
        summary["events"] = validate_events(
            evidence, identity.get("status") if isinstance(identity, dict) else None
        )
    except Exception as exc:
        failures.append(str(exc))
    teacher = None
    try:
        path = evidence / "teacher.json"
        if not path.is_file():
            raise ValueError("Missing teacher.json")
        teacher = validate_teacher_record(read(path))
        summary["teacher"] = teacher
    except Exception as exc:
        failures.append(str(exc))
    parity = None
    try:
        path = evidence / "parity.json"
        if not path.is_file():
            raise ValueError("Missing parity.json")
        parity = validate_parity_record(read(path))
        summary["parity"] = parity
    except Exception as exc:
        failures.append(str(exc))
    if teacher is not None and parity is not None:
        try:
            expected = {
                "schema_version": SCHEMA_VERSION,
                "status": "complete",
                "teacher_gap_limit": TEACHER_GAP_LIMIT,
                "max_difference": teacher["max_difference"],
                "teacher_checks": teacher["checks"],
                "parity_cases": parity["cases"],
                "parity_matched": True,
            }
            path = evidence / "tp1-summary.json"
            if not path.is_file() or read(path) != expected:
                raise ValueError("TP1 regression summary mismatch")
            summary["tp1_summary"] = expected
        except Exception as exc:
            failures.append(str(exc))
    else:
        failures.append("Cannot validate TP1 regression summary without raw teacher and parity evidence")
    passed = not failures
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": TP1_GATE,
        "status": "pass" if passed else "fail",
        "action": "tp1-regression-pass" if passed else "reject",
        "summary": summary,
        "warnings": sorted(set(warnings)),
        "non_results": list(TP1_NON_RESULTS),
        "failures": failures,
    }


def review_attempt(attempt, sampler=None):
    return review_attempts([attempt], sampler=sampler)


def compare_attempts(attempt_refs, sampler=None):
    """Combine launch-order attempts into one deterministic comparison result."""
    return dict(review_attempts(attempt_refs, sampler=sampler), command="compare")


# ---------------------------------------------------------------------------
# CLI.


def _emit(result, target=None):
    text = json.dumps(result, indent=2, sort_keys=True, allow_nan=False)
    if target is not None:
        target = Path(target)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if result["status"] == "pass" else 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run one MI210 TP2 4K qualification attempt on an allocation")
    run.add_argument("--sampler", choices=SAMPLERS, required=True)
    run.add_argument("--order", choices=("ab", "ba", "both"), default="ab")
    run.add_argument("--model", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    review = sub.add_parser("review", help="Review one or two attempts offline without torch or vLLM")
    review.add_argument("--attempt", type=Path, action="append", required=True)
    review.add_argument("--sampler", choices=SAMPLERS)
    review.add_argument("--output", type=Path)
    compare = sub.add_parser("compare", help="Compare two launch-order attempts offline")
    compare.add_argument("--attempt", type=Path, action="append", required=True)
    compare.add_argument("--sampler", choices=SAMPLERS)
    compare.add_argument("--output", type=Path)
    tp1_run = sub.add_parser("tp1-run", help="Run single-MI210-GPU TP1 regression controls")
    tp1_run.add_argument("--model", type=Path, required=True)
    tp1_run.add_argument("--output", type=Path, required=True)
    tp1_review = sub.add_parser("tp1-review", help="Review TP1 regression evidence offline")
    tp1_review.add_argument("--attempt", type=Path, required=True)
    tp1_review.add_argument("--output", type=Path)
    run_long = sub.add_parser("run-long", help="Run one MI210 TP2 256K shared-profile long-context attempt")
    run_long.add_argument("--profile", choices=("256k-shared",), default="256k-shared")
    run_long.add_argument("--sampler", choices=SAMPLERS, required=True)
    run_long.add_argument("--tp", type=int, choices=(2,), default=2)
    run_long.add_argument("--model", type=Path, required=True)
    run_long.add_argument("--output", type=Path, required=True)
    review_long = sub.add_parser(
        "review-long", help="Review a 256K shared-profile TP2 attempt offline without torch or vLLM"
    )
    review_long.add_argument("--profile", choices=("256k-shared",), default="256k-shared")
    review_long.add_argument("--sampler", choices=SAMPLERS)
    review_long.add_argument("--tp", type=int, choices=(2,), default=2)
    review_long.add_argument("--attempt", type=Path, action="append", required=True)
    review_long.add_argument("--output", type=Path)
    run_paired = sub.add_parser(
        "run-paired", help="Run one MI210 TP2 paired greedy-vs-probabilistic qualification attempt"
    )
    run_paired.add_argument("--profile", choices=("4k", "256k-shared"), required=True)
    run_paired.add_argument("--order", choices=("ab", "ba", "both"), default="ab")
    run_paired.add_argument("--model", type=Path, required=True)
    run_paired.add_argument("--applications", type=Path)
    run_paired.add_argument("--output", type=Path, required=True)
    review_paired = sub.add_parser(
        "review-paired",
        help="Review paired MI210 TP2 probabilistic attempts offline without torch or vLLM",
    )
    review_paired.add_argument("--profile", choices=("4k", "256k-shared"), required=True)
    review_paired.add_argument("--attempt", type=Path, action="append", required=True)
    review_paired.add_argument("--owner-waiver", type=Path)
    review_paired.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    if args.command in ("run-paired", "review-paired"):
        from scripts import mini_mi210_tp2_probabilistic as paired_gate

        if args.command == "run-paired":
            return paired_gate.run_paired_qualification(
                args.profile,
                args.order,
                str(args.model),
                args.output,
                applications=args.applications,
            )
        result = paired_gate.review_paired_attempts(
            args.attempt, args.profile, owner_waiver=args.owner_waiver
        )
        target = args.output
        if target is None and len(args.attempt) == 1:
            _, attempt_root = resolve_evidence(args.attempt[0])
            target = attempt_root / "review.json"
        return _emit(result, target)
    if args.command == "run-long":
        from scripts import mini_mi210_tp2_long as long_gate

        return long_gate.run_long(args.profile, args.sampler, args.tp, str(args.model), args.output)
    if args.command == "review-long":
        if len(args.attempt) != 1:
            parser.error("review-long accepts exactly one attempt")
        from scripts import mini_mi210_tp2_long as long_gate

        result = long_gate.review_long_attempt(
            args.attempt[0],
            sampler=args.sampler,
            profile_name=args.profile,
            tp=args.tp,
        )
        target = args.output
        if target is None:
            _, attempt_root = resolve_evidence(args.attempt[0])
            target = attempt_root / "review.json"
        return _emit(result, target)
    if args.command == "run":
        return run_qualification(args.sampler, args.order, str(args.model), args.output)
    if args.command in ("review", "compare"):
        if args.command == "compare":
            result = compare_attempts(args.attempt, sampler=args.sampler)
        else:
            result = review_attempts(args.attempt, sampler=args.sampler)
        target = args.output
        if target is None and len(args.attempt) == 1:
            evidence, attempt_root = resolve_evidence(args.attempt[0])
            target = attempt_root / ("comparison.json" if args.command == "compare" else "review.json")
        return _emit(result, target)
    if args.command == "tp1-run":
        return run_tp1_regression(args.model, args.output)
    result = review_tp1_regression(args.attempt)
    target = args.output
    if target is None:
        _, attempt_root = resolve_evidence(args.attempt)
        target = attempt_root / "review.json"
    return _emit(result, target)


if __name__ == "__main__":
    sys.exit(main())
