"""Offline MI210 TP2 256K shared-profile long-context runner/review and wrapper contracts."""

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import mini_mi210_tp2 as core
from scripts import mini_mi210_tp2_long as lr
from vllm_cdna2 import runtime
from vllm_cdna2.io import digest, read, rows, save, save_rows
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2_mini import mini_long, mini_profiles

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "mini-mi210-tp2-long.sh"
DEVICE_BYTES = 68_702_699_520
BDFS = ("0000:03:00.0", "0000:04:00.0")
PROFILE_CASES = (
    ("256k-shared", "greedy", 2),
    ("256k-shared", "probabilistic", 2),
)


def allocation_env(**overrides):
    env = {
        "SLURM_JOB_ID": "12345",
        "SLURM_JOB_PARTITION": "MI210",
        "SLURM_JOB_NUM_NODES": "1",
        "SLURM_NNODES": "1",
        "SLURMD_NODENAME": "mi210-node",
        "SLURM_GPUS_ON_NODE": "2",
        "SLURM_JOB_GPUS": "0,1",
        "ROCR_VISIBLE_DEVICES": "0,1",
    }
    env.update(overrides)
    return env


def memory_entitlement():
    return {
        "schema_version": 1,
        "meminfo": {
            "source": "/proc/meminfo",
            "MemTotal": 512 << 30,
            "MemFree": 256 << 30,
            "MemAvailable": 384 << 30,
        },
        "cgroup": {
            "version": 2,
            "path": "/sys/fs/cgroup",
            "limit": 256 << 30,
            "limit_bytes": 256 << 30,
            "usage_bytes": 1 << 30,
        },
        "slurm_memory_recorded": False,
    }


def runtime_record(hostname="mi210-node"):
    lock = runtime.runtime()
    site = runtime.site_hash()
    build = runtime.rocm_build()
    return {
        "lock": lock,
        "check_version": build,
        "rocm_build": build,
        "match": True,
        "site_hash": site,
        "build_identity": core.expected_build_identity(site),
        "torch_version": "2.10.0+rocm10.1",
        "hip_version": "7.0.0",
        "host": {
            "hostname": hostname,
            "kernel_release": "6.1.0",
            "uname": {
                "sysname": "Linux",
                "nodename": hostname,
                "release": "6.1.0",
                "version": "#1",
                "machine": "x86_64",
            },
        },
        "hardware": {
            "cpu_model": "AMD EPYC 7763",
            "cpu_count": 128,
            "amdgpu_driver_version": "6.10.5",
            "rocm_version": "10.1.0",
        },
    }


def checkpoint_record(model="/model"):
    _, files = core._model_assets()
    target = files[core.TARGET_WEIGHT]
    mtp = files[core.MTP_WEIGHT]
    draft = dspark.draft_lock("original")
    return {
        "path": model,
        "revision": core.PINNED_REVISION,
        "target": {"name": target["name"], "sha256": target["sha256"], "size": target["size"]},
        "mtp": {"name": mtp["name"], "sha256": mtp["sha256"], "size": mtp["size"]},
        "checkpoint_check": [],
        "draft": {
            "name": draft["name"],
            "size": draft["size"],
            "sha256": draft["sha256"],
            "git_blob": draft.get("git_blob"),
            "target_revision": draft["target_revision"],
            "tensors": draft["tensors"],
        },
        "identity": "c" * 64,
    }


def devices_record(bytes_value=DEVICE_BYTES):
    return [
        {
            "index": rank,
            "arch": "gfx90a",
            "name": "AMD Instinct MI210",
            "bytes": bytes_value,
            "supported": True,
        }
        for rank in range(2)
    ]


def placements_record(allocation, bytes_value=DEVICE_BYTES):
    return [
        {
            "schema_version": 1,
            "tp": 2,
            "rank": rank,
            "index": rank,
            "rocr_index": rank,
            "placement": allocation["gpu_ids"][rank],
            "name": "AMD Instinct MI210",
            "arch": "gfx90a",
            "bytes": bytes_value,
            "supported": True,
            "bdf": BDFS[rank],
            "unique_id": f"UID-{rank}",
            "env": {
                "SLURM_JOB_ID": allocation["job_id"],
                "SLURM_JOB_PARTITION": "MI210",
                "SLURM_JOB_NUM_NODES": "1",
                "SLURM_GPUS_ON_NODE": "2",
                "SLURM_JOB_GPUS": "0,1",
                "ROCR_VISIBLE_DEVICES": "0,1",
            },
        }
        for rank in range(2)
    ]


def identity_record(
    env=None, hostname="mi210-node", model="/model", sampler="greedy", bytes_value=DEVICE_BYTES
):
    env = allocation_env() if env is None else env
    allocation = core.validate_allocation(env, hostname)
    return {
        "schema_version": 1,
        "gate": lr.GATE,
        "kind": lr.KIND,
        "profile": "256k-shared",
        "sampler": sampler,
        "tp": 2,
        "model": model,
        "status": "complete",
        "failure": None,
        "allocation": allocation,
        "provenance": {
            "head_sha": "a" * 40,
            "source_sha256": "b" * 64,
            "sif_sha256": "d" * 64,
            "wheel_sha256": "e" * 64,
        },
        "memory_entitlement": memory_entitlement(),
        "runtime": runtime_record(hostname),
        "checkpoint": checkpoint_record(model),
        "devices": devices_record(bytes_value),
        "device_placements": placements_record(allocation, bytes_value),
    }


def worker_record(arm, rank, identity):
    return {
        "rank": rank,
        "method": "none" if arm == "target" else "dspark",
        "model": "vllm_cdna2.models.inkling2_mini.mini",
        "experts": "vllm_cdna2.models.inkling2.backend.moe",
        "loop_passes": 3,
        "visits": core.expected_mini_visits(),
        "formats": core.expected_mini_formats(),
        "activation": "nvfp4/mxfp8",
        "kv": "bfloat16",
        "vllm": identity["runtime"]["check_version"],
        "site_sha256": identity["runtime"]["site_hash"],
        "mini_fusion": None,
        "fusion_enabled": False,
        "device_name": identity["devices"][rank]["name"],
        "rocr": "0,1",
    }


def request_raw(
    entry,
    *,
    status=None,
    finish_reason=None,
    completion_tokens=None,
    cached_tokens="auto",
    error=None,
    http_status=200,
    ttft=10.0,
    output_token_ids=None,
):
    cap = entry["cap"]
    role = entry["role"]
    if status is None:
        status = "cancelled" if role == "cancellation" else "complete"
    if finish_reason is None and status == "complete":
        if role == "natural-stop":
            finish_reason = "stop"
        else:
            finish_reason = "length"
    if completion_tokens is None:
        if role == "cancellation":
            completion_tokens = lr.CANCEL_ABORT_TOKENS
        elif role == "natural-stop" and finish_reason == "stop":
            completion_tokens = 7
        else:
            completion_tokens = cap
    if role == "cancellation" and error is None:
        error = lr.CANCEL_ERROR
    if role == "natural-stop" and finish_reason == "length":
        completion_tokens = cap
    start = 10.0
    first = start + ttft
    if completion_tokens > 1:
        last = first + (completion_tokens - 1) / 100.0
    else:
        last = first
    end = last + 0.05
    if cached_tokens == "auto":
        if role == "cancellation":
            cached_tokens = None
        elif role == "natural-stop":
            cached_tokens = None
        else:
            cached_tokens = entry["expected_cached_tokens"]
    if output_token_ids is None:
        output_token_ids = [100 + (index % 17) for index in range(cap)]
    return {
        "start": start,
        "first": first,
        "last": last,
        "end": end,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "status": status,
        "error": error,
        "http_status": http_status,
        "cached_tokens": cached_tokens,
        "output_token_ids": output_token_ids,
    }


def request_records(
    profile,
    sampler,
    *,
    producer_ttft=10.0,
    reader_cached=None,
    edit_cached=None,
    cold_cached=0,
    natural_finish="stop",
    cancel_status="cancelled",
):
    records = []
    for entry in lr.plan_entries(profile):
        overrides = {}
        if entry["role"] == "producer":
            overrides.update(ttft=producer_ttft, cached_tokens=cold_cached)
        elif entry["case"] == "warm-reader":
            expected = lr.expected_reader_cached(profile, 2)
            overrides.update(cached_tokens=expected if reader_cached is None else reader_cached)
        elif entry["case"] == "branch-reader":
            overrides.update(cached_tokens=lr.expected_reader_cached(profile, 2))
        elif entry["case"] == "edit-reader":
            overrides.update(cached_tokens=lr.expected_edit_cached() if edit_cached is None else edit_cached)
        elif entry["case"] == "cancel-recovery":
            overrides.update(cached_tokens=lr.expected_reader_cached(profile, 2))
        elif entry["role"] == "cancellation":
            if cancel_status == "complete":
                overrides.update(
                    status="complete", finish_reason="length", completion_tokens=entry["cap"], error=None
                )
            else:
                overrides.update(
                    status="cancelled",
                    finish_reason=None,
                    completion_tokens=lr.CANCEL_ABORT_TOKENS,
                    error=lr.CANCEL_ERROR,
                )
        elif entry["role"] == "natural-stop":
            if natural_finish == "length":
                overrides.update(finish_reason="length", completion_tokens=entry["cap"])
            elif natural_finish == "stop":
                overrides.update(finish_reason="stop", completion_tokens=7)
            else:
                overrides.update(finish_reason=natural_finish, completion_tokens=7)
        raw = request_raw(entry, **overrides)
        records.append(lr.build_request_row(entry, raw, sampler))
    return records


def abort_records(profile, sampler, records):
    entries = {entry["case"]: entry for entry in lr.plan_entries(profile)}
    cancel_entry = entries["cancel-stream"]
    recovery_entry = entries["cancel-recovery"]
    cancel = next(row for row in records if row["case"] == "cancel-stream")
    recovery = next(row for row in records if row["case"] == "cancel-recovery")
    return [
        {
            "event": "start",
            "case": "cancel-stream",
            "prompt_sha256": lr.recipe_digest(cancel_entry["recipe"]),
            "cap": cancel_entry["cap"],
            "seed": lr.SEED,
            "temperature": lr.entry_temperature(sampler),
        },
        {"event": "first-token", "completion_tokens": 1},
        {
            "event": "abort",
            "case": "cancel-stream",
            "tokens_received": cancel["completion_tokens"],
            "method": "client-close",
        },
        {"event": "health", "http_status": 200, "ok": True},
        {"event": "stale-slots", "active_slots": 0},
        {
            "event": "recovery",
            "case": "cancel-recovery",
            "prompt_sha256": lr.recipe_digest(recovery_entry["recipe"]),
            "status": recovery["status"],
            "output_sha256": recovery["output_sha256"],
            "http_status": recovery["http_status"],
        },
    ]


def quality_rows(profile, sampler, *, leak=False, retry=False, attempts_override=None):
    output = []
    for entry in lr.quality_entries(profile):
        attempts = entry["max_attempts"] if (retry and entry["case"] == "quality") else 1
        if attempts_override is not None:
            attempts = attempts_override
        for attempt in range(1, attempts + 1):
            passed = attempt == attempts and not leak
            if leak and entry["case"] == "retrieval":
                answer = "leaked MINI-256K-DEC0Y answer"
            elif passed:
                answer = f"answer {entry['expected_code']}"
            else:
                answer = "no code yet"
            raw = {
                "start": 30.0,
                "first": 30.1,
                "last": 30.5,
                "end": 30.6,
                "completion_tokens": 6,
                "finish_reason": "stop",
                "status": "complete",
                "error": None,
                "http_status": 200,
                "answer_text": answer,
                "output_token_ids": [101, 102, 103, 104, 105, 106],
            }
            output.append(lr.build_quality_row(entry, sampler, attempt, raw))
    return output


def request_validation_record(profile="256k-shared", sampler="probabilistic"):
    outcomes = [
        {
            "http_status": 400,
            "completion_token_events": 0,
            "rejected": True,
            "error_category": case["field"],
            "error_sha256": "f" * 64,
        }
        for case in core.request_validation_cases()
    ]
    return core.build_request_validation_record(
        profile,
        sampler,
        outcomes,
        health_http_status=200,
        slot_admissions_during_validation=0,
    )


def write_default_4k_control(directory, sampler, model, identity, output_sha="p" * 64, port=23457):
    directory.mkdir(parents=True)
    command = core.expected_command("target", sampler, model=model, port=port)
    env = core.server_env(directory, {"ROCR_VISIBLE_DEVICES": "0,1"})
    save(directory / "server-command.json", command)
    save(
        directory / "server-config.json",
        core.server_config_record(command, "target", sampler, model, env, directory),
    )
    save(directory / "startup.json", {"seconds": 3.0})
    for rank in range(2):
        save(directory / f"worker-{rank}.json", worker_record("target", rank, identity))
    entry = next(item for item in core.request_plan(sampler) if item["case"] == "parity")
    start, first = 20.0, 20.1
    last = first + (entry["cap"] - 1) / 100.0
    end = last + 0.05
    raw = {
        "start": start,
        "first": first,
        "last": last,
        "end": end,
        "completion_tokens": entry["cap"],
        "finish_reason": "length",
        "status": "complete",
        "error": None,
        "http_status": 200,
        "output_token_ids": [100 + (i % 17) for i in range(entry["cap"])],
        "first_event_tokens": 1,
        "token_events": entry["cap"],
    }
    row = core.public_request_row(entry, raw, entry["phase"])
    save_rows(directory / "requests.jsonl", [row])
    (directory / "logs").mkdir()
    (directory / "logs" / "server.log").write_text("", encoding="utf-8")
    return row


def draft_worker_evidence(evidence, profile, sampler, start_id="start-342"):
    evidence = Path(evidence)
    lr.obs.arm_native(evidence, start_id)
    plan = lr.plan_entries(profile)
    phases = lr.planned_phases(plan)
    grouped = lr.phase_entries(plan)
    core._mark_phase(evidence, start_id, phases[-1])
    schedule = []
    calls = []
    workers = []
    for seq, phase in enumerate(phases):
        phase_group = grouped[phase]
        owners = [digest(f"{phase}-{index}-owner") for index in range(len(phase_group))]
        prompt_tokens = [entry["recipe"].length for entry in phase_group]
        caps = [entry["cap"] for entry in phase_group]
        issue_slots = [
            {
                "owner_sha256": owner,
                "admitted": True,
                "prompt_tokens": prompt_tokens[index],
                "max_tokens": caps[index],
                "output_tokens": 0,
                "computed": 0,
                "width": 8,
                "incoming": 7,
                "placeholders": 0,
                "pending_steps": 1,
                "minimum": 0,
                "unused": False,
                "intermediate": False,
                "cap_guaranteed": False,
            }
            for index, owner in enumerate(owners)
        ]
        schedule.append(
            {
                "start_sha256": digest(start_id),
                "seq": seq,
                "phase": phase,
                "returned": False,
                "preempted": False,
                "configured_steps": 7,
                "skip_drafts": False,
                "slots": issue_slots,
            }
        )
        finish = (
            "abort"
            if phase_group[0]["role"] == "cancellation"
            else ("stop" if phase_group[0]["role"] == "natural-stop" else "length")
        )
        schedule.append(
            {
                "start_sha256": digest(start_id),
                "seq": seq,
                "phase": phase,
                "returned": True,
                "slots": [
                    {
                        "owner_sha256": owner,
                        "retired": False,
                        "sampled": 2,
                        "proposed": 7,
                        "verified": 7,
                        "computed": 1,
                        "output_tokens": 1,
                        "finish": finish,
                    }
                    for owner in owners
                ],
            }
        )
        num_reqs = len(phase_group)
        calls.append(
            {
                "start_id": start_id,
                "seq": seq,
                "phase": phase,
                "speculator": "MiniDSparkSpeculator",
                "query_width": 8,
                "requested_steps": 7,
                "num_reqs": num_reqs,
                "scheduled": [8] * num_reqs,
                "is_prefilling": [False] * num_reqs,
                "has_prefill": False,
                "draft_tokens": 7 * num_reqs,
                "width": 8 * num_reqs,
                "padded": 8 * num_reqs,
                "decode_graph_eligible": True,
                "execution": "decode-graph",
            }
        )
        workers.append(
            {
                "start_sha256": digest(start_id),
                "seq": seq,
                "phase": phase,
                "execution": "decode-graph",
                "requested_steps": 7,
                "replays": 1,
                "graph_reqs": num_reqs,
                "generations": 0,
                "storage": [],
                "slots": [
                    {
                        "owner_sha256": owner,
                        "slot": index,
                        "width": 8,
                        "incoming": 7,
                        "computed": 0,
                        "prompt_tokens": prompt_tokens[index],
                    }
                    for index, owner in enumerate(owners)
                ],
            }
        )
    save_rows(evidence / "draft-schedule.jsonl", schedule)
    for rank in range(2):
        rank_dir = evidence / f"rank-{rank}"
        rank_dir.mkdir()
        save(rank_dir / "draft.json", dspark.expected_dispatch())
        save(rank_dir / "joint.json", core.expected_joint_receipt(rank, sampler, profile=profile))
        save(
            rank_dir / "draft-execution.json",
            {"speculator": "MiniDSparkSpeculator", "modes": ["decode-graph"], "width": 8},
        )
        save_rows(rank_dir / "draft-calls.jsonl", calls)
        save_rows(rank_dir / "draft-worker.jsonl", workers)
    return lr.analyze_long_draft_evidence(evidence, profile, plan, sampler=sampler)


def build_long_evidence(
    evidence,
    profile_name="256k-shared",
    sampler="greedy",
    tp=2,
    *,
    producer_ttft=10.0,
    reader_cached=None,
    edit_cached=None,
    cold_cached=0,
    natural_finish="stop",
    cancel_status="cancelled",
    memory_available=True,
    model="/model",
    bytes_value=DEVICE_BYTES,
    memory_buses=None,
    output_sha="p" * 64,
):
    evidence = Path(evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    profile = mini_profiles.profile(profile_name)
    identity = identity_record(sampler=sampler, model=model, bytes_value=bytes_value)
    save(evidence / "identity.json", identity)
    events = [
        {"event": "start", "gate": lr.GATE, "profile": profile_name, "sampler": sampler, "tp": tp},
        {"event": "progress", "gate": lr.GATE, "stage": "allocation"},
        {"event": "progress", "gate": lr.GATE, "stage": "requests"},
        {"event": "complete", "status": "complete"},
    ]
    (evidence / "events.jsonl").write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events), encoding="utf-8"
    )
    save(evidence / "protocol.json", lr.build_protocol_record(profile, sampler, model))

    port = 23456
    command = mini_long.serve_command(profile_name, 2, sampler, port, model=model)
    save(evidence / "server-command.json", command)
    env = mini_long.serve_env(profile_name, evidence_dir="/evidence")
    config = mini_long.server_config_record(profile_name, 2, sampler, port, model=model, env=env)
    save(evidence / "server-config.json", config)
    save(evidence / "startup.json", {"seconds": 12.5})

    for rank in range(2):
        save(evidence / f"worker-{rank}.json", worker_record("dspark", rank, identity))

    draft_summary = draft_worker_evidence(evidence, profile, sampler)
    save(evidence / "draft-evidence.json", draft_summary)

    records = request_records(
        profile,
        sampler,
        producer_ttft=producer_ttft,
        reader_cached=reader_cached,
        edit_cached=edit_cached,
        cold_cached=cold_cached,
        natural_finish=natural_finish,
        cancel_status=cancel_status,
    )
    save_rows(evidence / "requests.jsonl", records)
    completion = lr.completion_summary(records, sampler, profile)
    save(evidence / "completion-gate.json", completion)
    abort = abort_records(profile, sampler, records)
    save_rows(evidence / "abort.jsonl", abort)
    save(evidence / "cancellation-gate.json", lr.build_cancellation_summary(abort, records, sampler, profile))
    q_rows = quality_rows(profile, sampler)
    save_rows(evidence / "quality.jsonl", q_rows)
    save(evidence / "quality-gate.json", lr.quality_summary(q_rows, sampler, profile))

    logs = evidence / "logs"
    logs.mkdir()
    (logs / "server.log").write_text(
        "| 1 | 1 | 0 | FULL | 200 |\n| 2 | 2 | 0 | FULL | 200 |\n"
        "| 8 | 8 | 0 | FULL | 20 |\n| 16 | 16 | 0 | FULL | 20 |\n",
        encoding="utf-8",
    )
    graphs = lr.build_long_graph_summary(evidence, profile, lr.plan_entries(profile), draft_summary)
    save(evidence / "graphs.json", graphs)

    if memory_available:
        buses = BDFS if memory_buses is None else memory_buses
        samples = [
            {
                "time": float(value),
                "hbm_devices": [
                    {"bus": buses[rank], "used_bytes": value * 1000 + rank * 100}
                    for rank in range(len(buses))
                ],
            }
            for value in (1, 2)
        ]
        save_rows(evidence / "hbm.jsonl", samples)
    bdfs = core.placement_bdf_map(identity["device_placements"])
    memory = core.build_memory_record(evidence, bdfs)
    save(evidence / "memory.json", memory)
    identity_summary = lr.validate_long_identity(identity, sampler=sampler)
    memory_summary = core.validate_memory(evidence, memory, bdfs, {0: bytes_value, 1: bytes_value})
    capacity = lr.build_capacity_record(identity_summary, memory_summary, draft_summary, profile)
    save(evidence / "capacity.json", capacity)

    if sampler == "probabilistic":
        save(evidence / "request-validation.json", request_validation_record())
    rollback = evidence / "rollback"
    rollback.mkdir()
    baseline = write_default_4k_control(rollback / "baseline", sampler, model, identity, output_sha, 23457)
    restarted = write_default_4k_control(rollback / "restarted", sampler, model, identity, output_sha, 23458)
    save(
        rollback / "rollback.json",
        lr.build_long_rollback_record(baseline["output_sha256"], restarted["output_sha256"]),
    )
    core.write_manifest(evidence, lr.GATE)
    return evidence


def rewrite_manifest(evidence):
    core.write_manifest(Path(evidence), lr.GATE)


def mutate_json(path, mutator):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    mutator(data)
    save(path, data)


def mutate_rows(path, mutator):
    data = rows(path)
    mutator(data)
    save_rows(path, data)


@pytest.mark.parametrize("profile_name,sampler,tp", PROFILE_CASES)
def test_review_accepts_valid_long_attempt(tmp_path, profile_name, sampler, tp):
    evidence = build_long_evidence(tmp_path / "attempt", profile_name=profile_name, sampler=sampler, tp=tp)
    result = lr.review_long_attempt(evidence, sampler=sampler)
    assert result["status"] == "pass", result["failures"]
    assert result["action"] == "qualify-256k-shared-tp2"
    assert result["device_result"]["qualified"] is True
    assert result["failures"] == []
    assert result["gate"] == lr.GATE
    assert result["profile"] == profile_name
    assert result["sampler"] == sampler
    assert result["tp"] == 2
    assert result["warnings"] == []
    assert any("no capacity" in line for line in result["non_results"])
    summary = result["summary"]
    assert summary["completion"]["status"] == "pass"
    assert summary["completion"]["cold_prefill"]["passed"] is True
    assert summary["completion"]["shared_prefix"]["expected_cached_tokens"] == 262144
    assert summary["completion"]["shared_prefix"]["observed_cached_tokens"] == 262144
    assert summary["completion"]["shared_prefix"]["exact"] is True
    assert summary["completion"]["shared_prefix"]["alignment"] == 32
    assert summary["completion"]["branch_edit"]["branch"]["exact"] is True
    assert summary["completion"]["branch_edit"]["edit"]["expected_cached_tokens"] == 262112
    assert summary["completion"]["branch_edit"]["edit"]["exact"] is True
    assert summary["completion"]["natural_stop"]["honest"] is True
    assert summary["cancellation"]["status"] == "pass"
    assert summary["cancellation"]["stale_slots"] == 0
    assert summary["quality"]["status"] == "pass"
    assert summary["draft"]["preemption_observed"] is False
    assert summary["draft"]["eviction_observed"] is False
    assert summary["draft"]["max_active_slots"] == 2
    assert summary["draft"]["scheduler"]["rejected"] > 0
    assert summary["graphs"]["observed"] is True
    assert summary["graphs"]["decode_cudagraph_capture_request_sizes"] == [1, 2]
    assert summary["memory"]["available"] is True
    assert summary["capacity"]["fits_budget"] is True
    assert summary["capacity"]["zero_preemption"] is True
    assert summary["capacity"]["zero_eviction"] is True
    assert summary["rollback"]["matched"] is True
    assert summary["receipts"][0]["layout"]["full"] == ["bfloat16", [4, 32, 256]]
    assert summary["receipts"][0]["page_bytes"] == 65536
    lr.assert_no_token_arrays(rows(evidence / "requests.jsonl"))
    assert lr.review_long_attempt(evidence, sampler=sampler) == result


@pytest.mark.parametrize(
    "profile_name,sampler,tp",
    [
        ("256k-chat", "probabilistic", 2),
        ("512k-shared", "greedy", 2),
        ("1m-shared", "greedy", 2),
        ("4k", "greedy", 2),
        ("256k-shared", "beam", 2),
        ("256k-shared", "greedy", 1),
        ("256k-shared", "greedy", 4),
        ("256k-shared", "greedy", True),
        ("256k-shared", "greedy", None),
    ],
)
def test_selection_rejects_invalid_combinations(profile_name, sampler, tp):
    with pytest.raises(ValueError):
        lr.validate_selection(profile_name, sampler, tp)


def test_plan_geometry_contract_and_slo():
    profile = mini_profiles.profile("256k-shared")
    assert lr.SLO_TTFT_SECONDS == 180.0
    assert lr.REQUEST_TIMEOUT_SECONDS > lr.SLO_TTFT_SECONDS
    assert lr.cache_hit_alignment(2) == 32
    assert lr.expected_reader_cached(profile, 2) == 262144
    assert lr.expected_edit_cached() == 262112
    entries = lr.plan_entries(profile)
    by_case = {entry["case"]: entry for entry in entries}
    producer = by_case["cold-producer"]
    assert producer["recipe"].length == 262656
    assert producer["recipe"].markers == ()
    assert producer["cap"] == 32 and producer["ignore_eos"] is True
    assert producer["expected_cached_tokens"] == 0
    reader = by_case["warm-reader"]
    assert reader["recipe"].length == 262176
    assert reader["recipe"].seed == producer["recipe"].seed
    assert reader["recipe"].markers == ((262144, 0),)
    assert reader["expected_cached_tokens"] == 262144
    assert reader["draft_replay_boundary"] == 262144
    branch = by_case["branch-reader"]
    assert branch["recipe"].markers == ((262144, 1),)
    assert branch["expected_cached_tokens"] == 262144
    edit = by_case["edit-reader"]
    assert edit["recipe"].markers == ((262112, 1), (262144, 0))
    assert edit["expected_cached_tokens"] == 262112
    cancel = by_case["cancel-stream"]
    assert cancel["recipe"].markers == ((262144, 2),)
    assert cancel["abort_after_tokens"] == 2
    natural = by_case["natural-stop"]
    assert natural["ignore_eos"] is False
    assert natural["cap"] == lr.NATURAL_STOP_CAP
    assert lr.planned_phases(entries) == [f"measured-{i}" for i in range(6)]
    assert len(lr.phase_entries(entries)["measured-2"]) == 2
    assert [entry["case"] for entry in lr.quality_entries(profile)] == ["retrieval", "quality"]
    assert lr.quality_plan_public()[0]["expected_code"] == "MINI-256K-7F3A"
    assert lr.QUALITY_MAX_ATTEMPTS == 2


def test_reader_branch_edit_share_prefix_until_branch_or_edit():
    profile = mini_profiles.profile("256k-shared")
    entries = {entry["case"]: entry for entry in lr.plan_entries(profile)}
    producer = entries["cold-producer"]["recipe"]
    reader = entries["warm-reader"]["recipe"]
    branch = entries["branch-reader"]["recipe"]
    edit = entries["edit-reader"]["recipe"]
    p = mini_long.iter_recipe_tokens(producer)
    r = mini_long.iter_recipe_tokens(reader)
    b = mini_long.iter_recipe_tokens(branch)
    e = mini_long.iter_recipe_tokens(edit)
    for index in range(262112):
        pv = next(p)
        assert next(r) == pv
        assert next(b) == pv
        assert next(e) == pv
    assert next(e) == 1
    edit_changed = next(p)
    assert next(r) == edit_changed and next(b) == edit_changed
    for _ in range(262144 - 262112 - 1):
        assert next(p) == next(r) == next(b) == next(e)
    boundary_producer = next(p)
    assert next(e) == 0
    assert next(r) == 0 and next(b) == 1
    assert 100 <= boundary_producer < mini_long.VOCAB_SIZE
    assert lr.recipe_digest(reader) != lr.recipe_digest(branch)
    assert lr.recipe_digest(reader) != lr.recipe_digest(edit)


def test_completion_summary_slo_boundary_and_failures():
    profile = mini_profiles.profile("256k-shared")
    records = request_records(profile, "greedy", producer_ttft=180.0)
    assert lr.completion_summary(records, "greedy", profile)["status"] == "pass"
    over = request_records(profile, "greedy", producer_ttft=180.001)
    summary = lr.completion_summary(over, "greedy", profile)
    assert summary["status"] == "fail"
    assert summary["cold_prefill"]["passed"] is False
    assert any("SLO" in item for item in summary["failures"])
    cold = request_records(profile, "greedy", cold_cached=32)
    assert any("cached_tokens" in item for item in lr.completion_summary(cold, "greedy", profile)["failures"])
    reader = request_records(profile, "greedy", reader_cached=262143)
    summary = lr.completion_summary(reader, "greedy", profile)
    assert summary["shared_prefix"]["exact"] is False
    assert any("Warm reader cached_tokens" in item for item in summary["failures"])
    edit = request_records(profile, "greedy", edit_cached=262144)
    summary = lr.completion_summary(edit, "greedy", profile)
    assert summary["branch_edit"]["edit"]["exact"] is False
    assert any("edit-reader cached_tokens" in item for item in summary["failures"])
    natural_bad = request_records(profile, "greedy", natural_finish="length")
    # Force an inconsistent length finish with fewer tokens than cap.
    fake = copy.deepcopy(natural_bad)
    natural_row = next(row for row in fake if row["case"] == "natural-stop")
    natural_row["completion_tokens"] = 7
    natural_row["timings"] = lr.request_summary(
        next(e for e in lr.plan_entries(profile) if e["case"] == "natural-stop")["recipe"],
        cap=natural_row["cap"],
        start=natural_row["timings"]["start"],
        first=natural_row["timings"]["first"],
        last=natural_row["timings"]["last"],
        end=natural_row["timings"]["end"],
        output_tokens=7,
        finish_reason="length",
        status="complete",
    )["timings"]
    summary = lr.completion_summary(fake, "greedy", profile)
    assert summary["natural_stop"]["honest"] is False
    cancelled = request_records(profile, "greedy", cancel_status="complete")
    summary = lr.completion_summary(cancelled, "greedy", profile)
    assert summary["cancellation_request"]["cancelled"] is False


def test_cancellation_and_quality_gates_retry_and_leak(tmp_path):
    profile = mini_profiles.profile("256k-shared")
    records = request_records(profile, "greedy")
    abort = abort_records(profile, "greedy", records)
    good = lr.build_cancellation_summary(abort, records, "greedy", profile)
    assert good["status"] == "pass"
    bad = copy.deepcopy(abort)
    bad[4]["active_slots"] = 1
    summary = lr.build_cancellation_summary(bad, records, "greedy", profile)
    assert summary["status"] == "fail" and any("Stale slots" in item for item in summary["failures"])
    bad = copy.deepcopy(abort)
    bad[3] = {"event": "health", "http_status": 500, "ok": False}
    assert lr.build_cancellation_summary(bad, records, "greedy", profile)["status"] == "fail"

    retry_rows = quality_rows(profile, "greedy", retry=True)
    summary = lr.quality_summary(retry_rows, "greedy", profile)
    assert summary["status"] == "pass"
    assert summary["cases"]["quality"]["attempts"] == 2
    assert summary["cases"]["retrieval"]["attempts"] == 1
    too_many = [copy.deepcopy(row) for row in retry_rows]
    extra = copy.deepcopy(next(row for row in retry_rows if row["case"] == "quality" and row["attempt"] == 2))
    extra["attempt"] = 3
    extra["seed"] = extra["seed"] + 1
    too_many.append(extra)
    with pytest.raises(ValueError):
        lr.quality_summary(too_many, "greedy", profile)
    leaked = quality_rows(profile, "greedy", leak=True)
    summary = lr.quality_summary(leaked, "greedy", profile)
    assert summary["status"] == "fail"
    assert any("Foreign-code leakage" in item or "did not pass" in item for item in summary["failures"])
    row = leaked[0]
    assert row["foreign_codes_found"] == ["MINI-256K-DEC0Y"]


def test_quality_after_pass_retry_and_digest_rejected():
    profile = mini_profiles.profile("256k-shared")
    good = quality_rows(profile, "greedy")
    duplicate = copy.deepcopy(good[0])
    duplicate["attempt"] = 2
    duplicate["seed"] = duplicate["seed"] + 1
    bad = [good[0], duplicate, good[1]]
    with pytest.raises(ValueError):
        lr.quality_summary(bad, "greedy", profile)
    tampered = copy.deepcopy(good)
    tampered[0]["answer_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="answer digest"):
        lr.quality_summary(tampered, "greedy", profile)
    wrong_seed = copy.deepcopy(good)
    wrong_seed[0]["seed"] = 999
    with pytest.raises(ValueError):
        lr.quality_summary(wrong_seed, "greedy", profile)


def test_command_env_contract_and_overrides_rejected(tmp_path):
    for sampler in ("greedy", "probabilistic"):
        command = mini_long.serve_command("256k-shared", 2, sampler, 23456, model="/model")
        env = mini_long.serve_env(
            "256k-shared", {"PATH": "/bin", "VLLM_CDNA2_DSPARK_FUSION": "A"}, evidence_dir="/evidence"
        )
        assert env[mini_long.PROFILE_ENV] == "256k-shared"
        assert env["VLLM_CDNA2_EVIDENCE_DIR"] == "/evidence"
        assert "VLLM_CDNA2_DSPARK_FUSION" not in env

        def flag(name):
            return command[command.index(name) + 1]

        assert flag("--tensor-parallel-size") == "2"
        assert flag("--max-num-seqs") == "2"
        assert flag("--max-num-batched-tokens") == "4096"
        assert flag("--kv-cache-dtype") == "bfloat16"
        assert flag("--block-size") == "32"
        assert flag("--gpu-memory-utilization") == "0.92"
        assert flag("--prefix-cache-retention-interval") == "16384"
        assert flag("--scheduler-cls") == mini_profiles.SHARED_SCHEDULER
        assert json.loads(flag("--compilation-config"))["decode_cudagraph_capture_request_sizes"] == [1, 2]
        assert json.loads(flag("--speculative-config"))["draft_sample_method"] == sampler
        config = mini_long.server_config_record("256k-shared", 2, sampler, 23456, model="/model", env=env)
        assert config["slots"] == 2 and config["retention_interval"] == 16384
        assert config["forbidden_env"] == dict.fromkeys(mini_long.FORBIDDEN_SERVER_ENV)
        with pytest.raises(ValueError):
            polluted = dict(env, VLLM_CDNA2_MINI_PROFILE="256k-chat")
            mini_long.validate_serve_contract(command, polluted, evidence_dir="/evidence")
    # Reviewer rejects even a consistently manifest-rewritten wrong mapping.
    command = mini_long.serve_command("256k-shared", 2, "greedy", 23456)
    for env_key in (
        "VLLM_CDNA2_MINI_PROFILE",
        "VLLM_CDNA2_DSPARK_FUSION",
        "VLLM_CDNA2_SLOT_DIAGNOSTIC",
        "VLLM_BATCH_INVARIANT",
    ):
        bad_env = mini_long.serve_env("256k-shared", evidence_dir="/evidence")
        bad_env[env_key] = "256k-chat" if env_key == "VLLM_CDNA2_MINI_PROFILE" else "1"
        with pytest.raises(ValueError):
            mini_long.validate_serve_contract(command, bad_env)


def test_review_rejects_wrong_sampler_and_profile_identity(tmp_path):
    evidence = build_long_evidence(tmp_path / "sampler", sampler="greedy")
    result = lr.review_long_attempt(evidence, sampler="probabilistic")
    assert result["status"] == "fail"
    assert result["action"] == "reject"
    assert any("sampler" in item.lower() for item in result["failures"])
    evidence = build_long_evidence(tmp_path / "profile", sampler="greedy")
    mutate_json(evidence / "identity.json", lambda d: d.__setitem__("profile", "256k-chat"))
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence)["status"] == "fail"
    evidence = build_long_evidence(tmp_path / "tp", sampler="greedy")
    mutate_json(evidence / "identity.json", lambda d: d.__setitem__("tp", 4))
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence)["status"] == "fail"
    with pytest.raises(ValueError):
        lr.review_long_attempt(evidence, sampler="beam")
    with pytest.raises(ValueError):
        lr.review_long_attempt(evidence, profile_name="256k-chat")
    with pytest.raises(ValueError):
        lr.review_long_attempt(evidence, tp=4)


@pytest.mark.parametrize(
    "path,mutator",
    [
        ("identity.json", lambda d: d.__setitem__("status", "failed")),
        ("identity.json", lambda d: d.__setitem__("failure", "late")),
        ("identity.json", lambda d: d.__setitem__("gate", "mi210-tp2-4k")),
        ("identity.json", lambda d: d.__setitem__("kind", "runner")),
        ("identity.json", lambda d: d.__setitem__("sampler", "probabilistic")),
        ("identity.json", lambda d: d["allocation"]["env"].__setitem__("SLURM_JOB_PARTITION", "MI250")),
        ("identity.json", lambda d: d["allocation"]["env"].__setitem__("SLURM_MEM_PER_NODE", "1")),
        ("identity.json", lambda d: d["provenance"].__setitem__("head_sha", "bad")),
        ("identity.json", lambda d: d["memory_entitlement"]["cgroup"].__setitem__("usage_bytes", -1)),
        ("identity.json", lambda d: d["runtime"].__setitem__("site_hash", "0" * 64)),
        ("identity.json", lambda d: d["checkpoint"]["target"].__setitem__("sha256", "0" * 64)),
        ("identity.json", lambda d: d["devices"][0].__setitem__("name", "AMD Instinct MI250")),
        ("identity.json", lambda d: d["device_placements"][1].__setitem__("bdf", BDFS[0])),
    ],
)
def test_identity_mutations_rejected(tmp_path, path, mutator):
    evidence = build_long_evidence(tmp_path / "identity")
    mutate_json(evidence / path, mutator)
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"
    assert result["failures"]


@pytest.mark.parametrize(
    "path,mutator",
    [
        (
            "server-command.json",
            lambda d: d.__setitem__(
                d.index("--max-model-len") + 1,
                str(int(d[d.index("--max-model-len") + 1]) + 32),
            ),
        ),
        (
            "server-command.json",
            lambda d: d.__setitem__(
                d.index("--max-num-seqs") + 1, str(int(d[d.index("--max-num-seqs") + 1]) + 1)
            ),
        ),
        ("server-command.json", lambda d: d.append("--enforce-eager")),
        ("server-command.json", lambda d: d.remove("--disable-custom-all-reduce")),
        (
            "server-command.json",
            lambda d: d.__setitem__(d.index("--port") + 1, "23457"),
        ),
        (
            "server-command.json",
            lambda d: d.__setitem__(
                d.index("--speculative-config") + 1,
                json.dumps(
                    {
                        **json.loads(d[d.index("--speculative-config") + 1]),
                        "draft_sample_method": "probabilistic",
                    }
                ),
            ),
        ),
        (
            "server-config.json",
            lambda d: d["env"].__setitem__("HF_HUB_OFFLINE", "0"),
        ),
        (
            "server-config.json",
            lambda d: d["env"].__setitem__("VLLM_CDNA2_MINI_PROFILE", "256k-chat"),
        ),
        (
            "server-config.json",
            lambda d: d["env"].__setitem__("VLLM_CDNA2_DSPARK_FUSION", "A"),
        ),
        (
            "server-config.json",
            lambda d: d["env"].__setitem__("VLLM_CDNA2_SLOT_DIAGNOSTIC", "1"),
        ),
        (
            "server-config.json",
            lambda d: d["forbidden_env"].__setitem__("VLLM_CDNA2_FUSION", "A"),
        ),
        ("server-config.json", lambda d: d.__setitem__("cudagraph_mode", "FULL")),
        ("server-config.json", lambda d: d.__setitem__("gpu_memory_utilization", 0.8)),
        ("server-config.json", lambda d: d.__setitem__("retention_interval", 0)),
        ("server-config.json", lambda d: d.__setitem__("scheduler_cls", None)),
        ("startup.json", lambda d: d.__setitem__("seconds", -1)),
        ("startup.json", lambda d: d.__setitem__("seconds", "12")),
    ],
)
def test_server_contract_mutations_rejected(tmp_path, path, mutator):
    evidence = build_long_evidence(tmp_path / "server")
    mutate_json(evidence / path, mutator)
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"


@pytest.mark.parametrize(
    "events",
    [
        lambda e: e[1:],
        lambda e: e[:-1],
        lambda e: e + [{"event": "failed", "status": "failed", "failure": "late"}],
        lambda e: e[:-1] + [{"event": "complete", "status": "failed"}],
        lambda e: e[:-1] + [{"event": "cancelled", "status": "cancelled"}],
    ],
)
def test_event_lifecycle_mutations_rejected(tmp_path, events):
    evidence = build_long_evidence(tmp_path / "events")
    path = evidence / "events.jsonl"
    data = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    data = events(data)
    path.write_text("".join(json.dumps(event) + "\n" for event in data), encoding="utf-8")
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"
    assert result["action"] == "reject"


def test_failed_cancelled_and_tampered_attempts_reject(tmp_path):
    evidence = build_long_evidence(tmp_path / "failed")
    failure = "ValueError: Completion gate failed: Cold prefill SLO"
    mutate_json(evidence / "identity.json", lambda d: d.update(status="failed", failure=failure))
    (evidence / "events.jsonl").write_text(
        json.dumps({"event": "start", "gate": lr.GATE})
        + "\n"
        + json.dumps({"event": "failed", "status": "failed", "failure": failure})
        + "\n",
        encoding="utf-8",
    )
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"
    assert result["action"] == "reject"
    assert any("status is 'failed'" in item for item in result["failures"])

    evidence = build_long_evidence(tmp_path / "partial")
    (evidence / "requests.jsonl").unlink()
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"

    evidence = build_long_evidence(tmp_path / "tamper")
    path = evidence / "requests.jsonl"
    data = rows(path)
    data[0]["completion_tokens"] = 31
    save_rows(path, data)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"
    assert any("Manifest digest mismatch" in item for item in result["failures"])
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"

    evidence = build_long_evidence(tmp_path / "no-manifest")
    (evidence / "manifest.json").unlink()
    assert any(
        "manifest.json" in item for item in lr.review_long_attempt(evidence, sampler="greedy")["failures"]
    )
    evidence = build_long_evidence(tmp_path / "extra")
    (evidence / "extra.txt").write_text("unlisted\n", encoding="utf-8")
    assert any("Unlisted" in item for item in lr.review_long_attempt(evidence, sampler="greedy")["failures"])


@pytest.mark.parametrize(
    "path,mutator",
    [
        ("worker-1.json", lambda d: d.__setitem__("rank", 0)),
        ("worker-0.json", lambda d: d.__setitem__("kv", "int8")),
        ("worker-1.json", lambda d: d.__setitem__("method", "none")),
        ("worker-0.json", lambda d: d.__setitem__("rocr", "0")),
        ("worker-0.json", lambda d: d.__setitem__("device_name", "AMD Instinct MI250")),
    ],
)
def test_worker_mutations_rejected(tmp_path, path, mutator):
    evidence = build_long_evidence(tmp_path / "worker")
    mutate_json(evidence / path, mutator)
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d["layout"]["conv"].__setitem__(1, [4, 8, 1024]),
        lambda d: d["layout"]["full"].__setitem__(1, [8, 32, 128]),
        lambda d: d.__setitem__("sampler", "probabilistic"),
        lambda d: d["bound"].__setitem__("full", 7),
        lambda d: d.__setitem__("tp", 4),
        lambda d: d.__setitem__("status", "pending"),
    ],
)
def test_joint_receipt_mutations_rejected(tmp_path, mutator):
    evidence = build_long_evidence(tmp_path / "joint")
    mutate_json(evidence / "rank-1/joint.json", mutator)
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"


def test_missing_rank_geometry_and_root_mix_rejected(tmp_path):
    evidence = build_long_evidence(tmp_path / "missing-rank")
    (evidence / "rank-1" / "joint.json").unlink()
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"
    evidence = build_long_evidence(tmp_path / "missing-worker")
    (evidence / "worker-1.json").unlink()
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"
    evidence = build_long_evidence(tmp_path / "rootmix")
    save(evidence / "joint.json", core.expected_joint_receipt(0, "greedy", profile=lr.PROFILE_NAME))
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"
    evidence = build_long_evidence(tmp_path / "draftrank")
    mutate_json(evidence / "rank-0/draft.json", lambda d: d.__setitem__("steps", 6))
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"


@pytest.mark.parametrize(
    "path,mutator",
    [
        ("draft-schedule.jsonl", lambda data: data[0].__setitem__("preempted", True)),
        ("draft-schedule.jsonl", lambda data: data[0].__setitem__("evicted", True)),
        ("draft-schedule.jsonl", lambda data: data[0]["slots"][0].__setitem__("evicted", True)),
        ("draft-schedule.jsonl", lambda data: data[0]["slots"][0].__setitem__("max_tokens", 8)),
        ("draft-schedule.jsonl", lambda data: data[0]["slots"][0].__setitem__("width", 0)),
        ("draft-schedule.jsonl", lambda data: data.pop(1)),
        ("rank-0/draft-calls.jsonl", lambda data: data[0].__setitem__("execution", "eager")),
        ("rank-1/draft-worker.jsonl", lambda data: data[0].__setitem__("replays", 2)),
        ("rank-0/draft-execution.json", lambda data: data.__setitem__("modes", ["eager"])),
    ],
)
def test_draft_evidence_mutations_rejected(tmp_path, path, mutator):
    evidence = build_long_evidence(tmp_path / "draft")
    full = evidence / path
    if full.suffix == ".jsonl":
        data = rows(full)
        mutator(data)
        save_rows(full, data)
    else:
        mutate_json(full, lambda d: mutator(d))
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"


def test_draft_summary_tamper_and_missing_phase_rejected(tmp_path):
    evidence = build_long_evidence(tmp_path / "draft-summary")
    mutate_json(evidence / "draft-evidence.json", lambda d: d["scheduler"].__setitem__("verified", 0))
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"
    evidence = build_long_evidence(tmp_path / "draft-phase")
    mutate_json(evidence / "draft-phase.json", lambda d: d.__setitem__("phase", "measured-1"))
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"


def test_draft_zero_rejection_or_rollback_rejected(tmp_path):
    evidence = build_long_evidence(tmp_path / "no-reject", sampler="probabilistic")

    def zero_reject(data):
        for event in data:
            if event.get("returned"):
                for slot in event["slots"]:
                    slot["sampled"] = 8

    path = evidence / "draft-schedule.jsonl"
    data = rows(path)
    zero_reject(data)
    save_rows(path, data)
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="probabilistic")
    assert result["status"] == "fail"
    assert any("rejection" in item.lower() for item in result["failures"])
    evidence = build_long_evidence(tmp_path / "no-rollback", sampler="probabilistic")

    def no_rollback(data):
        for event in data:
            if event.get("returned"):
                for slot in event["slots"]:
                    slot["computed"] = 8

    path = evidence / "draft-schedule.jsonl"
    data = rows(path)
    no_rollback(data)
    save_rows(path, data)
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="probabilistic")
    assert result["status"] == "fail"
    assert any("rollback" in item.lower() for item in result["failures"])


def test_greedy_all_accepted_draft_evidence_passes_review(tmp_path):
    evidence = build_long_evidence(tmp_path / "greedy-all-accepted", sampler="greedy")
    path = evidence / "draft-schedule.jsonl"
    data = rows(path)
    for event in data:
        if event.get("returned"):
            for slot in event["slots"]:
                slot["sampled"] = 8
                slot["computed"] = 8
    save_rows(path, data)
    profile = mini_profiles.profile("256k-shared")
    draft_summary = lr.analyze_long_draft_evidence(
        evidence, profile, lr.plan_entries(profile), sampler="greedy"
    )
    assert draft_summary["scheduler"]["rejected"] == 0
    assert draft_summary["scheduler"]["accepted"] == draft_summary["scheduler"]["proposed"]
    assert draft_summary["scheduler"]["rollback_positions"] == 0
    assert draft_summary["rejection_observed"] is False
    assert draft_summary["rollback_observed"] is False
    save(evidence / "draft-evidence.json", draft_summary)
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "pass", result["failures"]
    assert result["summary"]["draft"]["scheduler"]["rejected"] == 0
    assert result["summary"]["draft"]["scheduler"]["rollback_positions"] == 0


def test_joint_receipt_profile_slots_and_cross_shape_rejected(tmp_path):
    for sampler in ("greedy", "probabilistic"):
        evidence = build_long_evidence(tmp_path / f"slots-{sampler}", sampler=sampler)
        for rank in range(2):
            receipt = read(evidence / f"rank-{rank}" / "joint.json")
            expected_shape = [2, 7, 200058] if sampler == "probabilistic" else None
            assert receipt["logits_shape"] == expected_shape
        result = lr.review_long_attempt(evidence, sampler=sampler)
        assert result["status"] == "pass", result["failures"]

        wrong_shape = [4, 7, 200058] if sampler == "probabilistic" else [2, 7, 200058]
        mutate_json(
            evidence / "rank-0" / "joint.json",
            lambda d, shape=wrong_shape: d.__setitem__("logits_shape", shape),
        )
        rewrite_manifest(evidence)
        assert lr.review_long_attempt(evidence, sampler=sampler)["status"] == "fail"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda data: data[0].__setitem__("completion_tokens", 64),
        lambda data: data[0].__setitem__("status", "failed"),
        lambda data: data[0].__setitem__("finish_reason", "stop"),
        lambda data: data[0].__setitem__("prompt_sha256", "0" * 64),
        lambda data: data[0].__setitem__("seed", 8),
        lambda data: data[0].__setitem__("temperature", 1.0),
        lambda data: data[0].__setitem__("cached_tokens", 32),
        lambda data: data[1].__setitem__("cached_tokens", 262143),
        lambda data: data[3].__setitem__("cached_tokens", 262144),
        lambda data: data[4].__setitem__("status", "complete"),
        lambda data: data[6].__setitem__("finish_reason", "length"),
    ],
)
def test_request_mutations_rejected(tmp_path, mutator):
    evidence = build_long_evidence(tmp_path / "request")
    path = evidence / "requests.jsonl"
    data = rows(path)
    mutator(data)
    save_rows(path, data)
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"


def test_slo_failure_on_disk_review_fails(tmp_path):
    evidence = build_long_evidence(tmp_path / "slo", producer_ttft=180.001)
    gate = json.loads((evidence / "completion-gate.json").read_text(encoding="utf-8"))
    assert gate["status"] == "fail"
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"
    assert any("SLO" in item for item in result["failures"])


def test_request_summary_and_completion_gate_tamper_rejected(tmp_path):
    evidence = build_long_evidence(tmp_path / "completion")
    mutate_json(evidence / "completion-gate.json", lambda d: d.__setitem__("status", "pass"))
    mutate_json(
        evidence / "completion-gate.json",
        lambda d: d["shared_prefix"].__setitem__("exact", True),
    )
    mutate_json(evidence / "completion-gate.json", lambda d: d.__setitem__("failures", ["x"]))
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda data: data[0].__setitem__("tokens_received", 1),
        lambda data: data[4].__setitem__("active_slots", 1),
        lambda data: data[3].__setitem__("ok", False),
        lambda data: data[5].__setitem__("output_sha256", "0" * 64),
        lambda data: data[1].__setitem__("completion_tokens", 2),
        lambda data: data.pop(),
    ],
)
def test_abort_trace_mutations_rejected(tmp_path, mutator):
    evidence = build_long_evidence(tmp_path / "abort")
    path = evidence / "abort.jsonl"
    data = rows(path)
    mutator(data)
    save_rows(path, data)
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"


def test_cancellation_gate_tamper_and_quality_mutations_rejected(tmp_path):
    evidence = build_long_evidence(tmp_path / "cancellation-gate")
    mutate_json(evidence / "cancellation-gate.json", lambda d: d.__setitem__("stale_slots", 1))
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"

    evidence = build_long_evidence(tmp_path / "quality-leak")
    path = evidence / "quality.jsonl"
    data = rows(path)
    data[0]["answer_text"] = "foreign MINI-256K-DEC0Y"
    data[0]["answer_sha256"] = hashlib.sha256(data[0]["answer_text"].encode()).hexdigest()
    data[0]["extracted_code"] = "MINI-256K-DEC0Y"
    data[0]["foreign_codes_found"] = ["MINI-256K-DEC0Y"]
    data[0]["passed"] = False
    save_rows(path, data)
    # Recompute summary so the reviewer must catch the raw foreign-code leak itself.
    save(
        evidence / "quality-gate.json",
        lr.quality_summary(rows(path), "greedy", mini_profiles.profile("256k-shared")),
    )
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"
    assert any("Foreign-code" in item or "did not pass" in item for item in result["failures"])

    evidence = build_long_evidence(tmp_path / "quality-row")
    path = evidence / "quality.jsonl"
    data = rows(path)
    data[0]["answer_sha256"] = "0" * 64
    save_rows(path, data)
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"


@pytest.mark.parametrize(
    "key",
    ["prompt_token_ids", "output_token_ids", "input_ids", "token_ids", "generated_ids"],
)
def test_token_array_leak_rejected_even_with_manifest(tmp_path, key):
    evidence = build_long_evidence(tmp_path / "leak")
    path = evidence / "requests.jsonl"
    data = rows(path)
    data[0][key] = [1, 2, 3]
    save_rows(path, data)
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"
    assert any("Forbidden" in item for item in result["failures"])
    evidence = build_long_evidence(tmp_path / f"leak-other-{key}")
    path = evidence / "quality.jsonl"
    data = rows(path)
    data[0][key] = [1, 2, 3]
    save_rows(path, data)
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"


def test_local_pii_path_in_summary_rejected(tmp_path):
    evidence = build_long_evidence(tmp_path / "pii")
    data = rows(evidence / "requests.jsonl")
    data[0]["error"] = "leaked " + "/Us" + "ers/example/private file"
    save_rows(evidence / "requests.jsonl", data)
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"
    assert any("Local path or PII" in item for item in result["failures"])


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__(
            d.index("--max-model-len") + 1,
            str(int(d[d.index("--max-model-len") + 1]) + 32),
        ),
        lambda d: d.__setitem__(
            d.index("--max-num-seqs") + 1, str(int(d[d.index("--max-num-seqs") + 1]) + 1)
        ),
        lambda d: d.remove("--disable-custom-all-reduce"),
        lambda d: d.__setitem__(d.index("--port") + 1, "23457"),
        lambda d: d.__setitem__(
            d.index("--speculative-config") + 1,
            json.dumps(
                {
                    **json.loads(d[d.index("--speculative-config") + 1]),
                    "draft_sample_method": "probabilistic",
                }
            ),
        ),
    ],
)
def test_server_command_mismatch_rejected_direct(tmp_path, mutator):
    evidence = build_long_evidence(tmp_path / "command")
    mutate_json(evidence / "server-command.json", mutator)
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"


def test_graph_mutations_and_missing_replay_rejected(tmp_path):
    evidence = build_long_evidence(tmp_path / "graphs")
    profile = mini_profiles.profile("256k-shared")
    (evidence / "logs" / "server.log").write_text("| 1 | 1 | 0 | FULL | 200 |\n", encoding="utf-8")
    draft_summary = lr.analyze_long_draft_evidence(
        evidence, profile, lr.plan_entries(profile), sampler="greedy"
    )
    save(
        evidence / "graphs.json",
        lr.build_long_graph_summary(evidence, profile, lr.plan_entries(profile), draft_summary),
    )
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"
    assert any("FULL replay" in item for item in result["failures"])
    evidence = build_long_evidence(tmp_path / "graphs-summary")
    mutate_json(
        evidence / "graphs.json",
        lambda d: d.__setitem__("observed", True) or d.__setitem__("needed", {"1": 1}),
    )
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"
    evidence = build_long_evidence(tmp_path / "graphs-draft")
    data = rows(evidence / "rank-0/draft-worker.jsonl")
    for row in data:
        row["replays"] = 0
        row["graph_reqs"] = 0
    save_rows(evidence / "rank-0/draft-worker.jsonl", data)
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"


def test_memory_unavailable_warning_and_partial_failure(tmp_path):
    evidence = build_long_evidence(tmp_path / "memory-unavailable", memory_available=False)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "pass", result["failures"]
    assert any("HBM mapping unavailable" in warning for warning in result["warnings"])
    assert result["summary"]["capacity"]["observed_hbm"]["available"] is False
    evidence = build_long_evidence(tmp_path / "memory-partial")
    sample = {"time": 1.0, "hbm_devices": [{"bus": BDFS[0], "used_bytes": 1234}]}
    (evidence / "hbm.jsonl").write_text(json.dumps(sample) + "\n", encoding="utf-8")
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"
    assert any("HBM telemetry" in item or "memory" in item.lower() for item in result["failures"])
    evidence = build_long_evidence(tmp_path / "memory-fabricated")
    save(
        evidence / "memory.json",
        {
            "schema_version": 1,
            "available": False,
            "reason": core.MEMORY_UNAVAILABLE_REASON,
            "ranks": {},
            "missing": [0, 1],
            "unmapped_buses": [],
        },
    )
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"


def test_capacity_failure_and_tamper_rejected(tmp_path):
    evidence = build_long_evidence(tmp_path / "capacity-tamper")
    mutate_json(
        evidence / "capacity.json",
        lambda d: d.__setitem__("fits_budget", True) or d.__setitem__("headroom_bytes", 999),
    )
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"
    evidence = build_long_evidence(tmp_path / "capacity-small", bytes_value=32 << 30)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"
    assert any("capacity" in item.lower() for item in result["failures"])


def test_rollback_failures_reject(tmp_path):
    evidence = build_long_evidence(tmp_path / "rollback-missing")
    rollback = evidence / "rollback"
    for path in sorted(rollback.rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            path.rmdir()
    rollback.rmdir()
    rewrite_manifest(evidence)
    result = lr.review_long_attempt(evidence, sampler="greedy")
    assert result["status"] == "fail"
    assert any("rollback" in item.lower() for item in result["failures"])

    evidence = build_long_evidence(tmp_path / "rollback-mismatch")
    mutate_json(evidence / "rollback/rollback.json", lambda d: d.__setitem__("matched", False))
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"

    evidence = build_long_evidence(tmp_path / "rollback-missing-baseline")
    (evidence / "rollback" / "baseline" / "requests.jsonl").unlink()
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"

    evidence = build_long_evidence(tmp_path / "rollback-profile")
    path = evidence / "rollback" / "restarted" / "server-config.json"
    config = read(path)
    config["forbidden_env"]["VLLM_CDNA2_MINI_PROFILE"] = "256k-shared"
    save(path, config)
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"

    evidence = build_long_evidence(tmp_path / "rollback-worker")
    mutate_json(evidence / "rollback/baseline/worker-0.json", lambda d: d.__setitem__("method", "dspark"))
    rewrite_manifest(evidence)
    assert lr.review_long_attempt(evidence, sampler="greedy")["status"] == "fail"


def test_cli_help_review_long_deterministic_and_import_light(tmp_path):
    evidence = build_long_evidence(tmp_path / "cli", sampler="greedy")
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    for module in ("scripts.mini_mi210_tp2", "scripts.mini_mi210_tp2_long"):
        help_result = subprocess.run(
            [sys.executable, "-m", module, "--help"],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert help_result.returncode == 0, help_result.stderr
        assert "long" in help_result.stdout.lower()
    imported = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import scripts.mini_mi210_tp2; import scripts.mini_mi210_tp2_long; "
            "assert not any(m in sys.modules for m in ('torch','vllm','transformers'))",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert imported.returncode == 0, imported.stderr
    review = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.mini_mi210_tp2",
            "review-long",
            "--profile",
            "256k-shared",
            "--sampler",
            "greedy",
            "--tp",
            "2",
            "--attempt",
            str(evidence),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert review.returncode == 0, review.stderr
    first = (evidence / "review.json").read_text(encoding="utf-8")
    result = json.loads(first)
    assert result["status"] == "pass"
    assert result["action"] == "qualify-256k-shared-tp2"
    assert any("no capacity" in item for item in result["non_results"])
    assert "device_result" in result
    (evidence / "review.json").unlink()
    again = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.mini_mi210_tp2_long",
            "review",
            "--attempt",
            str(evidence),
            "--sampler",
            "greedy",
            "--output",
            str(tmp_path / "review.json"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert again.returncode == 0, again.stderr
    assert (tmp_path / "review.json").read_text(encoding="utf-8") == first
    invalid = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.mini_mi210_tp2",
            "review-long",
            "--profile",
            "256k-chat",
            "--attempt",
            str(evidence),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid.returncode == 2


def test_wrapper_static_contract():
    assert SCRIPT.is_file()
    assert (SCRIPT.stat().st_mode & 0o111) != 0
    text = SCRIPT.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "bash scripts/mini-mi210-tp2-long.sh 256k-shared <sampler> 2" in text
    assert "mini_mi210_tp2 review-long" in text
    assert "run-long --profile" in text
    assert "--mem" not in text.replace("no --mem", "")
    assert "--partition=MI210" in text
    assert "--exclusive" in text and "--no-requeue" in text
    assert "sbatch" not in text and "srun" not in text
    assert '-B "$source_tar:/source.tar:ro"' in text
    assert '-B "$weights:/model:ro"' in text
    assert '-B "$wheel:/wheel/$wheel_name:ro"' in text
    assert '-B "$scratch:/scratch"' in text
    assert '-B "$evidence:/evidence"' in text
    assert "--network none" in text and "umask 077" in text
    assert "squeue" in text and "scontrol" in text
    assert "SLURM_MEM_PER_NODE" in text and "SLURM_MEM_PER_CPU" in text
    assert "has_unique_gpu_ids" in text
    assert "Other job(s) share allocated node" in text
    assert "VLLM_CDNA2_MINI_PROFILE" in text
    assert "unset VLLM_CDNA2_FUSION" in text
    outer_tmpdir = 'export TMPDIR="$scratch" APPTAINER_TMPDIR="$scratch"'
    assert outer_tmpdir in text
    assert text.index(outer_tmpdir) < text.index("export HOME=/tmp TMPDIR=/tmp APPTAINER_TMPDIR=/tmp")
    heredoc_lines = [line for line in text.splitlines() if "<<'INNER'" in line]
    assert len(heredoc_lines) == 1
    assert '| tee -a "$log"' in heredoc_lines[0]
    assert "apptainer exec" in heredoc_lines[0]
    check = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert check.returncode == 0, check.stderr
    for args in (
        (),
        ("256k-shared", "greedy"),
        ("256k-chat", "greedy", "2"),
        ("256k-shared", "beam", "2"),
        ("256k-shared", "greedy", "4"),
    ):
        proc = subprocess.run(
            ["bash", str(SCRIPT), *args],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, (args, proc.stdout, proc.stderr)


def test_run_long_fails_closed_on_bad_allocation(tmp_path, monkeypatch):
    for key in (
        "SLURM_JOB_ID",
        "SLURM_JOB_PARTITION",
        "SLURM_JOB_NUM_NODES",
        "SLURM_NNODES",
        "SLURM_GPUS_ON_NODE",
        "SLURM_JOB_GPUS",
        "ROCR_VISIBLE_DEVICES",
    ):
        monkeypatch.delenv(key, raising=False)
    out = tmp_path / "run"
    rc = lr.run_long("256k-shared", "greedy", 2, "/model", out)
    assert rc == 1
    identity = read(out / "identity.json")
    assert identity["status"] == "failed" and identity["failure"]
    assert identity["profile"] == "256k-shared" and identity["tp"] == 2
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "start" and events[-1]["event"] == "failed"
    core.validate_manifest(out, lr.GATE)
    result = lr.review_long_attempt(out)
    assert result["status"] == "fail" and result["action"] == "reject"


def test_request_validation_long_caller_uses_served_model_name():
    import ast

    tree = ast.parse((ROOT / "scripts" / "mini_mi210_tp2_long.py").read_text(encoding="utf-8"))
    calls = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        if name == "run_request_validation":
            calls.append(node)
    assert calls
    for call in calls:
        assert all(keyword.arg != "model" for keyword in call.keywords)
        assert any(keyword.arg == "schedule_dir" for keyword in call.keywords)
    for case in core.request_validation_cases():
        _, _, body = core.request_validation_body(case["case"], model="/model")
        assert body["model"] == mini_long.MODEL_NAME == core.serve.MODEL
    record = request_validation_record()
    assert record["request_model"] == mini_long.MODEL_NAME


def test_request_validation_gate_mutations_reject_long_probabilistic(tmp_path):
    evidence = build_long_evidence(tmp_path / "valid", sampler="probabilistic")
    assert lr.review_long_attempt(evidence, sampler="probabilistic")["status"] == "pass"
    for index, mutator in enumerate(
        (
            lambda d: d["cases"][0].__setitem__("http_status", 200),
            lambda d: d["cases"][0].__setitem__("http_status", 404),
            lambda d: d["cases"][0].__setitem__("completion_token_events", 1),
            lambda d: d["cases"][0].__setitem__("error_category", "http-rejected"),
            lambda d: d["cases"][0].__setitem__("error_category", "top_p"),
            lambda d: d["cases"].pop(),
            lambda d: d.__setitem__("profile", "4k"),
            lambda d: d.__setitem__("sampler", "greedy"),
            lambda d: d.__setitem__("request_model", "/model"),
            lambda d: d.__setitem__("health_after", {"http_status": 503, "ok": False}),
        )
    ):
        target = build_long_evidence(tmp_path / f"mutation-{index}", sampler="probabilistic")
        mutate_json(target / "request-validation.json", mutator)
        core.write_manifest(target, lr.GATE)
        assert lr.review_long_attempt(target, sampler="probabilistic")["status"] == "fail"
    missing = build_long_evidence(tmp_path / "missing", sampler="probabilistic")
    (missing / "request-validation.json").unlink()
    core.write_manifest(missing, lr.GATE)
    assert lr.review_long_attempt(missing, sampler="probabilistic")["status"] == "fail"
    greedy = build_long_evidence(tmp_path / "greedy", sampler="greedy")
    assert not (greedy / "request-validation.json").exists()
    assert lr.review_long_attempt(greedy, sampler="greedy")["status"] == "pass"
