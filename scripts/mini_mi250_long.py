"""Fail-closed MI250 Phase 2 long-context runner and offline reviewer.

This module is import-light: ``--help`` and ``review`` never import torch, vLLM
or transformers. ``run`` lazily imports torch only while collecting device
identity and validating runtime pins. No device result is claimed by the
offline contracts or by a review alone.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from functools import lru_cache
from pathlib import Path

from scripts import mini_mi250 as inv
from vllm_cdna2.io import append, read, rows, save, save_rows, sha
from vllm_cdna2.models.inkling2_mini import mini_long, mini_profiles

SCHEMA_VERSION = 1
GATE = "long"
TP_SIZES = (2, 4, 8)
CAP_LENGTH = 32
NEGATIVE_CAP_LENGTH = 1
PRODUCER_SEED = 20261226
NEGATIVE_SEED = PRODUCER_SEED + 1
SEED = 7
STARTUP_TIMEOUT_SECONDS = 900.0
REQUEST_TIMEOUT_SECONDS = 1800.0
GRAPH_DRAIN_SECONDS = 12.0
SLO_TTFT_SECONDS = {
    262928: 180.0,
    525072: 360.0,
    1048576: 720.0,
}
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
    }
)
TIMING_KEYS = frozenset({"start", "first", "last", "end", "ttft_s", "decode_s", "elapsed_s", "decode_tps"})
LONG_NON_RESULTS = [
    "Offline review checks recorded evidence only; no capacity, throughput or long-context "
    "device qualification beyond this attempt is implied.",
    "Candidate long-context profiles remain unqualified serving candidates; no serving default "
    "or configs/ change is established by this attempt.",
]


@lru_cache(maxsize=256)
def _cached_recipe_summary(recipe):
    return json.dumps(mini_long.recipe_summary(recipe), sort_keys=True)


def recipe_summary(recipe):
    """Cached copy of the exact mini_long.recipe_summary contract."""
    return json.loads(_cached_recipe_summary(recipe))


@lru_cache(maxsize=1024)
def _cached_request_summary(recipe, cap, start, first, last, end, output_tokens, finish_reason, status):
    summary = mini_long.request_summary(
        recipe,
        cap=cap,
        start=start,
        first=first,
        last=last,
        end=end,
        output_tokens=output_tokens,
        finish_reason=finish_reason,
        status=status,
    )
    return json.dumps(summary, sort_keys=True)


def request_summary(
    recipe, *, cap, start, first, last, end, output_tokens, finish_reason=None, status="complete"
):
    """Cached copy of the exact mini_long.request_summary contract."""
    return json.loads(
        _cached_request_summary(recipe, cap, start, first, last, end, output_tokens, finish_reason, status)
    )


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


def validate_selection(profile_name, sampler, tp):
    if type(tp) is not int or tp not in TP_SIZES:
        raise ValueError("Expected TP2, TP4 or TP8")
    if not isinstance(sampler, str) or sampler not in mini_long.SAMPLERS:
        raise ValueError(f"Unknown Mini DSpark sampler: {sampler!r}")
    profile = mini_profiles.profile(profile_name)
    if profile.max_model_len <= 4096 or profile.name not in mini_long.LONG_PROFILES:
        raise ValueError("Expected an explicit long-context Mini DSpark profile")
    mini_long.serve_command(profile.name, tp, sampler, 24000)
    return profile


def is_shared_profile(profile):
    return profile.scheduler_cls is not None and profile.replay_boundary is not None


def slo_seconds(profile):
    value = SLO_TTFT_SECONDS.get(profile.max_model_len)
    if value is None:
        raise ValueError(f"Missing cold-prefill SLO for {profile.name}")
    return value


def cache_hit_alignment(tp):
    layout = mini_long.kv_layout_geometry(tp)
    return math.lcm(mini_long.BLOCK_SIZE, layout["full"]["block_tokens"])


def expected_reader_cached(profile, tp):
    if not isinstance(profile, mini_profiles.MiniDSparkProfile):
        profile = mini_profiles.profile(profile)
    alignment = cache_hit_alignment(tp)
    return (profile.input_tokens // alignment) * alignment


def producer_recipe(profile):
    return mini_long.PromptRecipe(
        seed=PRODUCER_SEED,
        length=profile.input_tokens + profile.suffix_tokens,
    )


def reader_recipe(profile):
    if not is_shared_profile(profile):
        raise ValueError(f"Profile {profile.name} has no shared warm reader plan")
    return mini_long.PromptRecipe(
        seed=PRODUCER_SEED,
        length=profile.input_tokens + mini_long.READER_SUFFIX_TOKENS,
        markers=((profile.input_tokens, 0),),
    )


def negative_recipe(profile):
    if profile.max_model_len != mini_profiles.POSITION_LIMIT:
        raise ValueError(f"Profile {profile.name} has no 1M over-limit negative request")
    return mini_long.PromptRecipe(seed=NEGATIVE_SEED, length=mini_profiles.POSITION_LIMIT)


def planned_phases(profile):
    phases = ["measured-0"]
    if is_shared_profile(profile):
        phases.append("measured-1")
    return phases


def plan_entries(profile, tp):
    if type(tp) is not int or tp not in TP_SIZES:
        raise ValueError("Expected TP2, TP4 or TP8")
    if profile.max_model_len not in SLO_TTFT_SECONDS:
        raise ValueError(f"Unsupported long-context profile {profile.name}")
    entries = [
        {
            "case": "cold-producer",
            "role": "producer",
            "phase": "measured-0",
            "recipe": producer_recipe(profile),
            "cap": CAP_LENGTH,
            "expected_cached_tokens": 0,
            "draft_replay_boundary": None,
        }
    ]
    geometry = mini_long.validate_request_geometry(
        profile.name,
        prompt_tokens=entries[0]["recipe"].length,
        reply_tokens=CAP_LENGTH,
        role="producer",
    )
    if geometry["prompt_tokens"] != profile.input_tokens + profile.suffix_tokens:
        raise ValueError("Producer prompt geometry mismatch")
    if is_shared_profile(profile):
        reader = {
            "case": "warm-reader",
            "role": "reader",
            "phase": "measured-1",
            "recipe": reader_recipe(profile),
            "cap": CAP_LENGTH,
            "expected_cached_tokens": expected_reader_cached(profile, tp),
            "draft_replay_boundary": profile.replay_boundary,
        }
        geometry = mini_long.validate_request_geometry(
            profile.name,
            prompt_tokens=reader["recipe"].length,
            reply_tokens=CAP_LENGTH,
            role="reader",
        )
        if geometry["prompt_tokens"] != profile.input_tokens + mini_long.READER_SUFFIX_TOKENS:
            raise ValueError("Reader prompt geometry mismatch")
        entries.append(reader)
    if profile.max_model_len == mini_profiles.POSITION_LIMIT:
        try:
            mini_long.validate_request_geometry(
                profile.name,
                input_tokens=mini_profiles.POSITION_LIMIT,
                suffix_tokens=0,
                reply_tokens=NEGATIVE_CAP_LENGTH,
            )
        except ValueError as exc:
            if "position-extension qualification" not in str(exc):
                raise
        else:
            raise ValueError("1M over-limit request must not be admitted by request geometry")
        entries.append(
            {
                "case": "over-limit-negative",
                "role": "negative",
                "phase": f"measured-{len(planned_phases(profile))}",
                "recipe": negative_recipe(profile),
                "cap": NEGATIVE_CAP_LENGTH,
                "expected_cached_tokens": None,
                "draft_replay_boundary": None,
            }
        )
    return entries


def canonical_http_error(error):
    code = getattr(error, "code", None)
    detail = ""
    try:
        raw = error.read(65536)
        detail = raw.decode("utf-8", "replace").strip()
    except Exception:
        detail = ""
    if detail:
        try:
            doc = json.loads(detail)
        except json.JSONDecodeError:
            doc = None
        if isinstance(doc, dict):
            nested = doc.get("error")
            if isinstance(nested, dict) and isinstance(nested.get("message"), str):
                detail = nested["message"]
            elif isinstance(nested, str):
                detail = nested
            elif isinstance(doc.get("detail"), str):
                detail = doc["detail"]
        detail = detail[:512]
    if not detail:
        return f"HTTP {code}"
    if str(code) in detail:
        return detail
    return f"HTTP {code}: {detail}"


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


def _long_completion_request(
    base,
    recipe,
    cap,
    *,
    timeout,
    sampler,
    case,
    role,
    phase,
    expected_cached_tokens,
    draft_replay_boundary,
    expect_rejection=False,
):
    prompt = mini_long.recipe_tokens(recipe)
    temperature = 0 if sampler == "greedy" else 1.0
    body = {
        "model": mini_long.MODEL_NAME,
        "prompt": prompt,
        "max_tokens": cap,
        "seed": SEED,
        "ignore_eos": True,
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
    token_count = 0
    token_events = 0
    finish = None
    usage = None
    done = False
    error = None
    http_status = None
    prompt_matches = False

    def finish_row(status, output_tokens):
        end = time.perf_counter()
        first_time = first if first is not None else start
        last_time = last if last is not None else first_time
        row = request_summary(
            recipe,
            cap=cap,
            start=start,
            first=first_time,
            last=last_time,
            end=end,
            output_tokens=output_tokens,
            finish_reason=finish,
            status=status,
        )
        row.update(
            case=case,
            role=role,
            phase=phase,
            cached_tokens=extract_cached_tokens(usage),
            expected_cached_tokens=expected_cached_tokens,
            draft_replay_boundary=draft_replay_boundary,
            error=error,
            http_status=http_status,
            temperature=temperature,
            seed=SEED,
            ignore_eos=True,
            stream=True,
        )
        return row

    try:
        request = urllib.request.Request(
            base + "/v1/completions",
            json.dumps(body).encode("utf-8"),
            {"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            http_status = getattr(response, "status", 200)
            if expect_rejection:
                error = f"Over-limit request was accepted (HTTP {http_status})"
                return finish_row("failed", 0)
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
                        token_count += len(part)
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
        detail = canonical_http_error(exc)
        if expect_rejection and 400 <= exc.code < 500:
            error = detail
            return finish_row("rejected", 0)
        error = detail
        return finish_row("failed", min(token_count, cap))
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        if token_count > cap:
            error = f"{error}; completion exceeded fixed cap"
        return finish_row("failed", min(token_count, cap))

    if token_count > cap:
        error = f"Completion exceeded fixed cap ({token_count} > {cap})"
    complete = (
        error is None
        and done
        and prompt_matches
        and finish == "length"
        and token_count == cap
        and isinstance(usage, dict)
        and usage.get("prompt_tokens") == recipe.length
        and usage.get("completion_tokens") == token_count
        and token_events > 0
    )
    if not complete and error is None:
        error = "Incomplete fixed-cap completion response"
    return finish_row("complete" if complete else "failed", min(token_count, cap))


def validate_request_record(row, entry, profile, sampler):
    if not isinstance(row, dict):
        raise ValueError("Malformed long request record")
    assert_no_token_arrays(row)
    if set(row) != REQUEST_RECORD_KEYS:
        missing = sorted(REQUEST_RECORD_KEYS - set(row))
        extra = sorted(set(row) - REQUEST_RECORD_KEYS)
        raise ValueError(f"Long request schema mismatch: missing={missing}, extra={extra}")
    recipe = entry["recipe"]
    expected_summary = recipe_summary(recipe)
    if row.get("case") != entry["case"] or row.get("role") != entry["role"]:
        raise ValueError(f"Unexpected long request identity for {entry['case']}")
    if row.get("phase") != entry["phase"]:
        raise ValueError(f"Unexpected long request phase for {entry['case']}")
    if (
        row.get("recipe") != recipe.summary()
        or row.get("prompt_tokens") != recipe.length
        or row.get("prompt_sha256") != expected_summary["prompt_sha256"]
        or row.get("cap") != entry["cap"]
    ):
        raise ValueError(f"Long request recipe mismatch for {entry['case']}")
    if row.get("expected_cached_tokens") != entry["expected_cached_tokens"]:
        raise ValueError(f"Long request expected cached_tokens mismatch for {entry['case']}")
    if row.get("draft_replay_boundary") != entry["draft_replay_boundary"]:
        raise ValueError(f"Long request replay boundary mismatch for {entry['case']}")
    cached = row.get("cached_tokens")
    if cached is not None and (type(cached) is not int or cached < 0 or cached > row["prompt_tokens"]):
        raise ValueError(f"Invalid cached_tokens evidence for {entry['case']}")
    error = row.get("error")
    if error is not None and (not isinstance(error, str) or not error.strip()):
        raise ValueError(f"Invalid request error field for {entry['case']}")
    http_status = row.get("http_status")
    if http_status is not None and (type(http_status) is not int or not 100 <= http_status <= 599):
        raise ValueError(f"Invalid request HTTP status for {entry['case']}")
    expected_temperature = 0 if sampler == "greedy" else 1.0
    if type(row.get("temperature")) is bool or row.get("temperature") != expected_temperature:
        raise ValueError(f"Unexpected request temperature for {entry['case']}")
    if (
        type(row.get("seed")) is not int
        or row.get("seed") != SEED
        or row.get("ignore_eos") is not True
        or row.get("stream") is not True
    ):
        raise ValueError(f"Unexpected request sampling controls for {entry['case']}")
    timings = row.get("timings")
    if not isinstance(timings, dict) or set(timings) != TIMING_KEYS:
        raise ValueError(f"Malformed request timings for {entry['case']}")
    recomputed = request_summary(
        recipe,
        cap=row["cap"],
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
    return entry


def completion_summary(records, profile, sampler, tp):
    entries = plan_entries(profile, tp)
    if not isinstance(records, list) or len(records) != len(entries):
        raise ValueError("Unexpected long request plan length")
    for row, entry in zip(records, entries, strict=True):
        validate_request_record(row, entry, profile, sampler)
    cases = {}
    for row, entry in zip(records, entries, strict=True):
        cases[entry["case"]] = {
            "role": entry["role"],
            "status": row["status"],
            "prompt_tokens": row["prompt_tokens"],
            "prompt_sha256": row["prompt_sha256"],
            "cap": row["cap"],
            "completion_tokens": row["completion_tokens"],
            "finish_reason": row["finish_reason"],
            "cached_tokens": row["cached_tokens"],
            "error": row["error"],
            "http_status": row["http_status"],
        }
    failures = []
    producer = records[0]
    if (
        producer["status"] != "complete"
        or producer["finish_reason"] != "length"
        or producer["completion_tokens"] != CAP_LENGTH
        or producer["error"] is not None
    ):
        failures.append("Cold producer request did not complete with the fixed 32-token cap")
    if producer["cached_tokens"] != 0:
        failures.append(f"Cold producer cached_tokens {producer['cached_tokens']!r} != expected 0")
    ttft = producer["timings"]["ttft_s"]
    limit = slo_seconds(profile)
    slo_passed = ttft <= limit
    if not slo_passed:
        failures.append(f"Cold prefill TTFT {ttft:.3f}s exceeds {profile.name} SLO {limit:.1f}s")
    cold_prefill = {
        "case": "cold-producer",
        "ttft_s": ttft,
        "limit_s": limit,
        "passed": slo_passed,
    }
    shared_prefix = None
    if is_shared_profile(profile):
        reader = records[1]
        if (
            reader["status"] != "complete"
            or reader["finish_reason"] != "length"
            or reader["completion_tokens"] != CAP_LENGTH
            or reader["error"] is not None
        ):
            failures.append("Warm reader request did not complete with the fixed 32-token cap")
        alignment = cache_hit_alignment(tp)
        expected = expected_reader_cached(profile, tp)
        observed = reader["cached_tokens"]
        exact = observed == expected
        if not exact:
            failures.append(
                f"Warm reader cached_tokens {observed!r} != expected {expected} (alignment {alignment})"
            )
        shared_prefix = {
            "case": "warm-reader",
            "prompt_tokens": reader["prompt_tokens"],
            "alignment": alignment,
            "expected_cached_tokens": expected,
            "observed_cached_tokens": observed,
            "exact": exact,
            "draft_replay_boundary": profile.replay_boundary,
        }
    over_limit = None
    if profile.max_model_len == mini_profiles.POSITION_LIMIT:
        negative = records[-1]
        rejected = (
            negative["status"] == "rejected"
            and type(negative["http_status"]) is int
            and 400 <= negative["http_status"] < 500
            and negative["completion_tokens"] == 0
            and negative["finish_reason"] is None
            and isinstance(negative["error"], str)
            and bool(negative["error"].strip())
            and negative["cached_tokens"] is None
        )
        if not rejected:
            failures.append("1M over-limit request was not rejected with no completion")
        over_limit = {
            "case": "over-limit-negative",
            "prompt_tokens": negative["prompt_tokens"],
            "cap": NEGATIVE_CAP_LENGTH,
            "status": negative["status"],
            "http_status": negative["http_status"],
            "completion_tokens": negative["completion_tokens"],
            "rejected": rejected,
            "error": negative["error"],
        }
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile.name,
        "sampler": sampler,
        "tp": tp,
        "status": "pass" if not failures else "fail",
        "failures": failures,
        "cases": cases,
        "cold_prefill": cold_prefill,
        "shared_prefix": shared_prefix,
        "over_limit": over_limit,
        "replay_boundary": profile.replay_boundary,
    }


def validate_long_joint_receipt(record, tp, rank, sampler):
    if not isinstance(record, dict):
        raise ValueError(f"Missing rank-{rank}/joint.json")
    assert_no_token_arrays(record)
    expected = inv.expected_joint_receipt(tp, rank, sampler)
    if record != expected:
        raise ValueError(f"Unexpected rank-{rank} joint receipt")
    return {
        "rank": rank,
        "target": record["target"],
        "sampler": record["sampler"],
        "rejection": record["rejection"],
        "bound": record["bound"],
        "layout": record["layout"],
        "status": record["status"],
        "tp": tp,
    }


def validate_long_identity(record, profile, sampler, tp):
    gate = f"tp{tp}"
    if not isinstance(record, dict):
        raise ValueError("Missing identity.json")
    assert_no_token_arrays(record)
    if record.get("schema_version") != SCHEMA_VERSION or record.get("gate") != gate:
        raise ValueError("Invalid long identity schema")
    if record.get("kind") != "long":
        raise ValueError("Unexpected long identity kind")
    if record.get("profile") != profile.name or record.get("sampler") != sampler:
        raise ValueError("Long identity profile or sampler mismatch")
    if record.get("tp") != tp:
        raise ValueError("Long identity TP mismatch")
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
    if inv.allocation_error(allocation["env"], host, gate=gate) is not None:
        raise ValueError("Invalid allocation record")
    expected_allocation = inv.validate_allocation(allocation["env"], host, gate=gate)
    for key in (
        "job_id",
        "partition",
        "hostname",
        "gate",
        "tp",
        "gpu_count",
        "gpu_mask",
        "gpu_ids",
        "placement",
    ):
        if allocation.get(key) != expected_allocation.get(key):
            raise ValueError(f"Allocation {key} mismatch")
    if allocation.get("partition") != inv.EXPECTED_PARTITION or host != inv.EXPECTED_HOSTNAME:
        raise ValueError("Allocation host or partition mismatch")
    provenance = record.get("provenance")
    if not isinstance(provenance, dict):
        raise ValueError("Missing provenance pins")
    for field, (_, pattern) in inv.PROVENANCE_KEYS.items():
        value = provenance.get(field)
        if not isinstance(value, str) or pattern.fullmatch(value) is None:
            raise ValueError(f"Invalid provenance {field}")
    raw_checkpoint = record.get("checkpoint")
    if not isinstance(raw_checkpoint, dict) or raw_checkpoint.get("path") != model:
        raise ValueError("Checkpoint path differs from long identity model path")
    checkpoint = inv.validate_checkpoint(raw_checkpoint)
    runtime_summary = inv.validate_runtime(record.get("runtime"))
    devices = inv.validate_tp_devices(record.get("devices"), tp)
    return {
        "job_id": allocation["job_id"],
        "partition": allocation["partition"],
        "hostname": host,
        "gate": gate,
        "kind": "long",
        "profile": profile.name,
        "sampler": sampler,
        "tp": tp,
        "model": model,
        "head_sha": provenance["head_sha"],
        "source_sha256": provenance["source_sha256"],
        "sif_sha256": provenance["sif_sha256"],
        "wheel_sha256": provenance["wheel_sha256"],
        "checkpoint": checkpoint,
        "runtime": runtime_summary,
        "site_hash": record["runtime"]["site_hash"],
        "devices": devices,
        "allocation": {
            "gpu_count": allocation["gpu_count"],
            "gpu_mask": allocation["gpu_mask"],
            "gpu_ids": allocation["gpu_ids"],
            "placement": allocation["placement"],
            "env": dict(allocation["env"]),
        },
    }


def validate_long_server_evidence(evidence_dir, profile, sampler, tp, model):
    evidence_dir = Path(evidence_dir)
    command_path = evidence_dir / "server-command.json"
    config_path = evidence_dir / "server-config.json"
    startup_path = evidence_dir / "startup.json"
    if not command_path.is_file():
        raise ValueError("Missing server-command.json")
    if not config_path.is_file():
        raise ValueError("Missing server-config.json")
    command = read(command_path)
    assert_no_token_arrays(command, "server-command.json")
    if not isinstance(command, list) or not command or any(not isinstance(part, str) for part in command):
        raise ValueError("Malformed server command")
    recorded = read(config_path)
    assert_no_token_arrays(recorded, "server-config.json")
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
    expected = mini_long.validate_serve_contract(
        command,
        dict(env_record),
        profile_name=profile.name,
        tp=tp,
        sampler=sampler,
        model=model,
        evidence_dir=evidence_value,
    )
    if recorded != expected:
        raise ValueError("Server config differs from the pinned long-context contract")
    if not startup_path.is_file():
        raise ValueError("Missing startup.json")
    startup = read(startup_path)
    assert_no_token_arrays(startup, "startup.json")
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
    }


def validate_long_worker_files(evidence_dir, identity_summary, tp):
    evidence_dir = Path(evidence_dir)
    worker_files = sorted(path.name for path in evidence_dir.glob("worker-*.json"))
    expected_files = sorted(f"worker-{rank}.json" for rank in range(tp))
    if worker_files != expected_files:
        raise ValueError("Missing or unexpected per-rank worker evidence")
    formats = list(inv.expected_mini_formats())
    visits = inv.expected_mini_visits()
    expected_version = identity_summary["runtime"]["check_version"]
    site_hash = identity_summary.get("site_hash")
    allocation_env = identity_summary.get("allocation", {}).get("env", {})
    workers = []
    for rank in range(tp):
        path = evidence_dir / f"worker-{rank}.json"
        if path.is_symlink():
            raise ValueError(f"Symlinked worker-{rank}.json")
        record = read(path)
        assert_no_token_arrays(record, f"worker-{rank}.json")
        if not isinstance(record, dict):
            raise ValueError(f"Malformed worker-{rank}.json")
        if (
            type(record.get("rank")) is not int
            or record["rank"] != rank
            or record.get("method") != "dspark"
            or record.get("model") != "vllm_cdna2.models.inkling2_mini.mini"
            or record.get("experts") != "vllm_cdna2.models.inkling2.backend.moe"
            or record.get("loop_passes") != 3
            or record.get("visits") != visits
            or record.get("formats") != formats
            or record.get("activation") != "nvfp4/mxfp8"
            or record.get("kv") != "bfloat16"
            or record.get("vllm") != expected_version
            or record.get("site_sha256") != site_hash
            or record.get("mini_fusion") is not None
            or record.get("fusion_enabled") is not False
            or "dspark_fusion" in record
            or not isinstance(record.get("device_name"), str)
            or "MI250" not in record["device_name"]
            or record["device_name"] != identity_summary["devices"][rank]["name"]
        ):
            raise ValueError(f"Unexpected Mini backend, precision or agent on worker {rank}")
        if (
            "ROCR_VISIBLE_DEVICES" in allocation_env
            and record.get("rocr") != allocation_env["ROCR_VISIBLE_DEVICES"]
        ):
            raise ValueError(f"Worker {rank} ROCr visibility mismatch")
        workers.append({"rank": rank, "device_name": record["device_name"], "method": record["method"]})
    return workers


def validate_long_receipts(evidence_dir, sampler, tp, identity_summary):
    from vllm_cdna2.models.inkling2 import dspark

    evidence_dir = Path(evidence_dir)
    workers = validate_long_worker_files(evidence_dir, identity_summary, tp)
    rank_dir_names = sorted(
        path.name
        for path in evidence_dir.iterdir()
        if path.is_dir() and re.fullmatch(r"rank-[0-9]+", path.name)
    )
    if rank_dir_names != sorted(f"rank-{rank}" for rank in range(tp)):
        raise ValueError("Missing or unexpected per-rank DSpark evidence directories")
    for name in inv.draft_evidence_root_files():
        if (evidence_dir / name).exists():
            raise ValueError("Long evidence contains unexpected root TP1 worker file")
    receipts = []
    for rank in range(tp):
        rank_dir = evidence_dir / f"rank-{rank}"
        draft_path = rank_dir / "draft.json"
        joint_path = rank_dir / "joint.json"
        if not draft_path.is_file() or not joint_path.is_file():
            raise ValueError(f"Missing rank-{rank} draft or cache receipt")
        draft_record = read(draft_path)
        assert_no_token_arrays(draft_record, f"rank-{rank}/draft.json")
        if draft_record != dspark.expected_dispatch():
            raise ValueError(f"Unexpected rank-{rank} draft dispatch")
        joint_record = read(joint_path)
        receipts.append(validate_long_joint_receipt(joint_record, tp, rank, sampler))
        for name in ("draft-calls.jsonl", "draft-worker.jsonl", "draft-execution.json"):
            path = rank_dir / name
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Missing rank-{rank} {name}")
    return {"workers": workers, "receipts": receipts}


def analyze_long_draft_evidence(evidence_dir, profile, tp):
    from vllm_cdna2.models.inkling2_mini import draft_evidence

    evidence_dir = Path(evidence_dir)
    if tp not in TP_SIZES:
        raise ValueError("Expected TP2, TP4 or TP8")
    expected_phases = planned_phases(profile)
    expected_prompt = {
        "measured-0": profile.input_tokens + profile.suffix_tokens,
    }
    if is_shared_profile(profile):
        expected_prompt["measured-1"] = profile.input_tokens + mini_long.READER_SUFFIX_TOKENS
    marker_path = evidence_dir / "draft-observe.json"
    phase_path = evidence_dir / "draft-phase.json"
    schedule_path = evidence_dir / "draft-schedule.jsonl"
    if not marker_path.is_file() or not phase_path.is_file() or not schedule_path.is_file():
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
        assert_no_token_arrays(event, "draft-schedule.jsonl")
        if "preempted" in event and event["preempted"] is not False:
            raise ValueError("Unexpected DSpark scheduler preemption")
        (returned if event["returned"] else issued).append(event)
    if not issued or len(issued) != len(returned):
        raise ValueError("Incomplete DSpark scheduler events")
    if [event.get("seq") for event in issued] != list(range(len(issued))):
        raise ValueError("Missing or reordered DSpark scheduler issues")
    if [event.get("seq") for event in returned] != list(range(len(returned))):
        raise ValueError("Missing or reordered DSpark scheduler returns")
    start_sha = inv.digest(start_id)
    phases_seen = []
    admitted_by_phase = {}
    for event in schedule:
        if event.get("start_sha256") != start_sha:
            raise ValueError("Stale DSpark scheduler start")
        if not isinstance(event.get("phase"), str) or not event["phase"]:
            raise ValueError("Missing DSpark scheduler phase")
        slots = event.get("slots")
        if not isinstance(slots, list) or not slots:
            raise ValueError("Missing DSpark scheduler slots")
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
        for slot in event["slots"]:
            if not isinstance(slot, dict):
                raise ValueError("Malformed scheduled slot")
            inv._require_hex(slot.get("owner_sha256"), "scheduled owner")
            for key in ("prompt_tokens", "max_tokens", "output_tokens", "computed", "width", "incoming"):
                if type(slot.get(key)) is not int or slot[key] < 0:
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
                raise ValueError("Invalid long scheduled slot geometry")
            for key in ("placeholders", "pending_steps", "minimum"):
                if type(slot.get(key)) is not int or slot[key] < 0:
                    raise ValueError(f"Invalid scheduled slot {key}")
            for key in ("admitted", "unused", "intermediate", "cap_guaranteed"):
                if type(slot.get(key)) is not bool:
                    raise ValueError(f"Invalid scheduled slot {key}")
            if slot["admitted"]:
                if slot["max_tokens"] != CAP_LENGTH:
                    raise ValueError("Admitted long request cap mismatch")
                admitted_by_phase.setdefault(phase, []).append(
                    (slot["owner_sha256"], slot["prompt_tokens"], slot["max_tokens"])
                )
    if phases_seen != expected_phases:
        raise ValueError(f"Unexpected DSpark scheduler phases: {phases_seen!r}")
    for phase, prompt_tokens in expected_prompt.items():
        admitted = admitted_by_phase.get(phase, [])
        if len(admitted) != 1 or admitted[0][1] != prompt_tokens or admitted[0][2] != CAP_LENGTH:
            raise ValueError(f"Unexpected admitted long request in {phase}")
    for event in returned:
        for slot in event["slots"]:
            if not isinstance(slot, dict):
                raise ValueError("Malformed returned slot")
            inv._require_hex(slot.get("owner_sha256"), "returned owner")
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

    directories = draft_evidence.worker_directories(evidence_dir, tp)
    rank_summaries = []
    first_signatures = None
    issue_phases = [event["phase"] for event in issued]
    for rank, rank_dir in enumerate(directories):
        calls_path = rank_dir / "draft-calls.jsonl"
        workers_path = rank_dir / "draft-worker.jsonl"
        execution_path = rank_dir / "draft-execution.json"
        for path in (calls_path, workers_path, execution_path):
            if not path.is_file():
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
            assert_no_token_arrays(call, f"rank-{rank}/draft-calls.jsonl")
            assert_no_token_arrays(worker, f"rank-{rank}/draft-worker.jsonl")
            if (
                call.get("start_id") != start_id
                or call.get("seq") != seq
                or not isinstance(call.get("phase"), str)
                or not call["phase"]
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
                inv._require_hex(slot.get("owner_sha256"), "worker owner")
                for key, low, high in (
                    ("slot", 0, 15),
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
            if call["execution"] == "decode-graph" and call["requested_steps"] > 0:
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
        elif first_signatures != (call_signatures, worker_signatures):
            raise ValueError("Inconsistent per-rank DSpark worker streams")
        nonstartup_phases = [call["phase"] for call in calls if call["phase"] != "startup"]
        if nonstartup_phases != issue_phases:
            raise ValueError(f"Rank-{rank} DSpark phases differ from scheduler")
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
    if rejected < 1:
        raise ValueError("No DSpark draft rejection evidence observed")
    if rollback_positions < 1 or rollback_events < 1:
        raise ValueError("No DSpark rollback evidence observed")
    return {
        "schema_version": SCHEMA_VERSION,
        "profile": profile.name,
        "tp": tp,
        "start_id": start_id,
        "phases": expected_phases,
        "preemption_observed": False,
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
        },
        "rejection_observed": True,
        "rollback_observed": True,
    }


def scan_evidence_for_token_arrays(evidence_dir):
    evidence_dir = Path(evidence_dir)
    for path in sorted(evidence_dir.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(evidence_dir).as_posix()
        if relative.startswith("logs/"):
            continue
        if path.suffix == ".json":
            assert_no_token_arrays(read(path), relative)
        elif path.suffix == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    assert_no_token_arrays(json.loads(line), relative)
    return True


def required_long_files(tp):
    names = {
        "identity.json",
        "events.jsonl",
        "requests.jsonl",
        "completion-gate.json",
        "draft-evidence.json",
        "draft-observe.json",
        "draft-phase.json",
        "draft-schedule.jsonl",
        "server-command.json",
        "server-config.json",
        "startup.json",
        "logs/server.log",
        "graphs.json",
        "memory.json",
    }
    for rank in range(tp):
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
    return names


def run(profile_name, sampler, tp, model, output):
    profile = validate_selection(profile_name, sampler, tp)
    model = os.fspath(model)
    mini_long.serve_command(profile.name, tp, sampler, 24000, model=model)
    model = str(Path(model))
    out = Path(output)
    inv._prepare_tp_output(out, tp)
    gate = f"tp{tp}"
    events = out / "events.jsonl"
    identity = {
        "schema_version": SCHEMA_VERSION,
        "gate": gate,
        "kind": "long",
        "profile": profile.name,
        "sampler": sampler,
        "tp": tp,
        "model": model,
        "status": "failed",
        "failure": None,
    }
    append(
        events,
        {"event": "start", "gate": gate, "profile": profile.name, "sampler": sampler, "tp": tp},
    )
    stage = "allocation"
    try:
        allocation = inv.validate_allocation(os.environ, gate=gate)
        inv.export_effective_rocr(os.environ, allocation)
        identity["allocation"] = allocation
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "provenance"
        identity["provenance"] = inv.validate_provenance(os.environ)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "runtime"
        host_metadata = inv.collect_host_metadata()
        import torch

        identity["runtime"] = inv.collect_runtime_identity(torch, host_metadata)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "checkpoint"
        identity["checkpoint"] = inv.verify_checkpoint(model)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "devices"
        identity["devices"] = inv.collect_tp_devices(torch, tp)
        probe = dict(identity, status="complete", failure=None)
        identity_summary = validate_long_identity(probe, profile, sampler, tp)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "worker"
        worker_summary = inv.validate_worker_phase(
            out / "worker",
            gate,
            root_provenance=identity["provenance"],
            root_runtime=identity_summary["runtime"],
            root_devices=identity_summary["devices"],
        )
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "server"
        from vllm_cdna2.models.inkling2_mini import dspark_observe as obs

        start_id = uuid.uuid4().hex
        obs.arm_native(out, start_id)
        inv._mark_phase(out, start_id, "startup")
        port = inv._free_loopback_port()
        command = mini_long.serve_command(profile.name, tp, sampler, port, model=model)
        save(out / "server-command.json", command)
        env = mini_long.serve_env(profile.name, os.environ, evidence_dir=out.resolve())
        config = mini_long.server_config_record(profile.name, tp, sampler, port, model=model, env=env)
        save(out / "server-config.json", config)
        logs_dir = out / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / "server.log"
        base = f"http://127.0.0.1:{port}"
        process = None
        log_handle = None
        memory_sampler = inv._MemorySampler(out)
        entries = plan_entries(profile, tp)
        phases = planned_phases(profile)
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
                    inv._http_json(base, "/health", timeout=2)
                except (OSError, ValueError):
                    if time.monotonic() - started > STARTUP_TIMEOUT_SECONDS:
                        raise TimeoutError("Mini long-context startup deadline") from None
                    time.sleep(2)
                else:
                    break
            save(out / "startup.json", {"seconds": time.monotonic() - started})
            append(events, {"event": "progress", "gate": gate, "stage": "server_ready"})
            stage = "requests"
            collected = []
            for entry in entries:
                inv._mark_phase(out, start_id, entry["phase"])
                row = _long_completion_request(
                    base,
                    entry["recipe"],
                    entry["cap"],
                    timeout=REQUEST_TIMEOUT_SECONDS,
                    sampler=sampler,
                    case=entry["case"],
                    role=entry["role"],
                    phase=entry["phase"],
                    expected_cached_tokens=entry["expected_cached_tokens"],
                    draft_replay_boundary=entry["draft_replay_boundary"],
                    expect_rejection=entry["role"] == "negative",
                )
                collected.append(row)
                save_rows(out / "requests.jsonl", collected)
                if entry["role"] == "negative":
                    inv._mark_phase(out, start_id, phases[-1])
                else:
                    obs.wait_for_returns(out, entry["phase"], timeout=60, native_size=1)
            append(events, {"event": "progress", "gate": gate, "stage": stage})
            time.sleep(GRAPH_DRAIN_SECONDS)
        finally:
            try:
                if process is not None:
                    inv.stop_process_group(process)
            finally:
                if log_handle is not None:
                    log_handle.close()
                memory_sampler.stop()
        stage = "receipts"
        validate_long_receipts(out, sampler, tp, identity_summary)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "draft"
        draft_summary = analyze_long_draft_evidence(out, profile, tp)
        save(out / "draft-evidence.json", draft_summary)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "completion"
        records = rows(out / "requests.jsonl")
        summary = completion_summary(records, profile, sampler, tp)
        save(out / "completion-gate.json", summary)
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "graphs"
        graphs = inv.build_graph_summary(out, tp)
        save(out / "graphs.json", graphs)
        if not graphs["observed"]:
            raise ValueError("Missing target FULL replay counts")
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "memory"
        memory = inv.build_memory_record(out, worker_summary)
        save(out / "memory.json", memory)
        if memory.get("available") and memory.get("missing"):
            raise ValueError("Incomplete per-rank HBM mapping")
        append(events, {"event": "progress", "gate": gate, "stage": stage})
        stage = "validation"
        validate_long_server_evidence(out, profile, sampler, tp, model)
        validate_long_receipts(out, sampler, tp, identity_summary)
        validate_long_worker_files(out, identity_summary, tp)
        if analyze_long_draft_evidence(out, profile, tp) != draft_summary:
            raise ValueError("Draft evidence changed during validation")
        if completion_summary(records, profile, sampler, tp) != summary:
            raise ValueError("Completion evidence changed during validation")
        if summary["status"] != "pass":
            raise ValueError("Completion gate failed: " + "; ".join(summary["failures"]))
        inv.validate_graphs(out, tp)
        inv.validate_memory(out, gate, worker_summary)
        probe = dict(identity, status="complete", failure=None)
        validate_long_identity(probe, profile, sampler, tp)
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
        print(f"Long-context {profile.name} gate failed at {stage}: {failure}", file=sys.stderr)
        rc = 1
    save(out / "identity.json", identity)
    inv._write_manifest(out, gate)
    return rc


def review_attempt(attempt, profile_name, sampler, tp):
    profile = validate_selection(profile_name, sampler, tp)
    gate = f"tp{tp}"
    evidence_dir, attempt_root = inv.resolve_evidence(attempt)
    failures = []
    warnings = []
    summary = {
        "gate": gate,
        "kind": "long",
        "profile": profile.name,
        "sampler": sampler,
        "tp": tp,
    }
    try:
        manifest_count = inv.validate_manifest(evidence_dir, gate)
        manifest = read(evidence_dir / "manifest.json")
        files = manifest.get("files")
        if not isinstance(files, dict):
            raise ValueError("Missing manifest file digests")
        required = required_long_files(tp)
        missing = sorted(required - set(files))
        if missing:
            raise ValueError(f"Manifest is missing required long evidence files: {missing[0]}")
        summary["manifest_files"] = manifest_count
    except Exception as exc:
        failures.append(str(exc))
    try:
        scan_evidence_for_token_arrays(evidence_dir)
    except Exception as exc:
        failures.append(str(exc))
    identity = None
    identity_summary = None
    try:
        identity_path = evidence_dir / "identity.json"
        if not identity_path.is_file():
            raise ValueError("Missing identity.json")
        identity = read(identity_path)
        identity_summary = validate_long_identity(identity, profile, sampler, tp)
        summary.update(identity_summary)
    except Exception as exc:
        failures.append(str(exc))
    expected_status = identity.get("status") if isinstance(identity, dict) else None
    try:
        event_names = inv.validate_events(evidence_dir, expected_status)
        summary["events"] = event_names
    except Exception as exc:
        failures.append(str(exc))
    worker_summary = None
    if identity_summary is not None:
        model = identity_summary["model"]
        try:
            worker_summary = inv.validate_worker_phase(
                evidence_dir / "worker",
                gate,
                root_provenance=identity.get("provenance"),
                root_runtime=identity_summary["runtime"],
                root_devices=identity_summary["devices"],
            )
            summary["worker_phase"] = worker_summary
        except Exception as exc:
            failures.append(str(exc))
        try:
            server = validate_long_server_evidence(evidence_dir, profile, sampler, tp, model)
            summary["server"] = server
        except Exception as exc:
            failures.append(str(exc))
        try:
            receipts = validate_long_receipts(evidence_dir, sampler, tp, identity_summary)
            summary["engine_workers"] = receipts["workers"]
            summary["receipts"] = receipts["receipts"]
        except Exception as exc:
            failures.append(str(exc))
        try:
            draft = analyze_long_draft_evidence(evidence_dir, profile, tp)
            draft_path = evidence_dir / "draft-evidence.json"
            if not draft_path.is_file():
                raise ValueError("Missing draft-evidence.json")
            if read(draft_path) != draft:
                raise ValueError("Draft evidence summary mismatch")
            summary["draft"] = draft
        except Exception as exc:
            failures.append(str(exc))
        records = None
        try:
            requests_path = evidence_dir / "requests.jsonl"
            if not requests_path.is_file():
                raise ValueError("Missing requests.jsonl")
            records = rows(requests_path)
            completion = completion_summary(records, profile, sampler, tp)
            completion_path = evidence_dir / "completion-gate.json"
            if not completion_path.is_file():
                raise ValueError("Missing completion-gate.json")
            saved_completion = read(completion_path)
            if saved_completion != completion:
                raise ValueError("Completion gate summary mismatch")
            if completion["status"] != "pass":
                raise ValueError("Completion gate failed: " + "; ".join(completion["failures"]))
            summary["requests"] = len(records)
            summary["completion"] = completion
        except Exception as exc:
            failures.append(str(exc))
        try:
            graphs = inv.validate_graphs(evidence_dir, tp)
            summary["graphs"] = graphs
        except Exception as exc:
            failures.append(str(exc))
        if worker_summary is not None:
            try:
                memory = inv.validate_memory(evidence_dir, gate, worker_summary)
                summary["memory"] = memory
                if not memory["available"]:
                    warnings.append(f"per-rank HBM mapping unavailable: {memory['reason']}")
            except Exception as exc:
                failures.append(str(exc))
    try:
        accounting = inv._validate_accounting(evidence_dir, attempt_root, summary)
        summary["slurm_accounting"] = accounting
        covered = (
            accounting is not None
            and accounting.get("location") == "evidence"
            and inv.sha_manifest_contains(evidence_dir, accounting["file"])
        )
        if accounting is not None and not covered:
            warnings.append("Slurm accounting evidence is not covered by manifest")
    except Exception as exc:
        failures.append(str(exc))
    passed = not failures
    return {
        "schema_version": SCHEMA_VERSION,
        "gate": GATE,
        "profile": profile.name,
        "sampler": sampler,
        "tp": tp,
        "status": "pass" if passed else "fail",
        "action": f"long-{profile.name}-qualified" if passed else f"long-{profile.name}-rejected",
        "summary": summary,
        "warnings": sorted(set(warnings)),
        "non_results": list(LONG_NON_RESULTS),
        "failures": failures,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser(
        "run", help="Run one fail-closed long-context gate on an allocated MI250 job"
    )
    run_parser.add_argument("--profile", choices=mini_long.LONG_PROFILES, required=True)
    run_parser.add_argument("--sampler", choices=mini_long.SAMPLERS, required=True)
    run_parser.add_argument("--tp", type=int, choices=TP_SIZES, required=True)
    run_parser.add_argument("--model", type=Path, required=True)
    run_parser.add_argument("--output", type=Path, required=True)
    review_parser = subparsers.add_parser(
        "review", help="Review a long-context attempt offline without torch or vLLM"
    )
    review_parser.add_argument("--profile", choices=mini_long.LONG_PROFILES, required=True)
    review_parser.add_argument("--sampler", choices=mini_long.SAMPLERS, required=True)
    review_parser.add_argument("--tp", type=int, choices=TP_SIZES, required=True)
    review_parser.add_argument("--attempt", type=Path, required=True)
    review_parser.add_argument("--output", type=Path)
    args = parser.parse_args(argv)
    try:
        validate_selection(args.profile, args.sampler, args.tp)
    except ValueError as exc:
        parser.error(str(exc))
    if args.command == "run":
        return run(args.profile, args.sampler, args.tp, os.fspath(args.model), args.output)
    result = review_attempt(args.attempt, args.profile, args.sampler, args.tp)
    target = args.output if args.output is not None else args.attempt / "review.json"
    save(target, result)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "pass" else 1


if __name__ == "__main__":
    sys.exit(main())
