"""Offline MI210 TP2 paired probabilistic gate contracts, mutations and wrapper checks."""

import copy
import functools
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import mini_mi210_tp2 as core
from scripts import mini_mi210_tp2_long as lr
from scripts import mini_mi210_tp2_probabilistic as paired
from vllm_cdna2 import runtime
from vllm_cdna2.io import digest, read, rows, save, save_rows
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2_mini import mini_long, mini_profiles

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "mini-mi210-tp2-probabilistic.sh"
DEVICE_BYTES = 68_702_699_520
BDFS = ("0000:03:00.0", "0000:04:00.0")


def allocation_env(**overrides):
    env = {
        "SLURM_JOB_ID": "35201",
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


def devices_record():
    return [
        {
            "index": rank,
            "arch": "gfx90a",
            "name": "AMD Instinct MI210",
            "bytes": DEVICE_BYTES,
            "supported": True,
        }
        for rank in range(2)
    ]


def placements_record(allocation):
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
            "bytes": DEVICE_BYTES,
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


def identity_record(profile="4k", model="/model", job_id="35201"):
    env = allocation_env(SLURM_JOB_ID=job_id)
    allocation = core.validate_allocation(env, "mi210-node")
    return {
        "schema_version": 1,
        "gate": paired.GATE,
        "kind": paired.KIND,
        "profile": profile,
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
        "runtime": runtime_record(),
        "checkpoint": checkpoint_record(model),
        "devices": devices_record(),
        "device_placements": placements_record(allocation),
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


def request_validation_record(profile="4k", sampler="probabilistic"):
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


@functools.lru_cache(maxsize=256)
def raw_recipe_token_digest(recipe):
    return digest(mini_long.recipe_tokens(recipe))


def raw_request(entry, sampler, order, seed, factors):
    base_ttft = {
        "producer": 0.1,
        "replay-before": 0.1,
        "replay-after": 0.1,
        "probe": 0.2,
        "fixed": 0.1,
        "natural": 0.12,
    }[entry.workload]
    if entry.load > 1:
        base_ttft += 0.05
    ttft = base_ttft * (
        factors.get((entry.workload, entry.load), 1.01) if sampler == "probabilistic" else 1.0
    )
    start = 10.0
    first = start + ttft
    if entry.workload == "natural":
        completion_tokens = 8
        finish = "stop"
        answer_text = f"Answer: {entry.expected_code}"
        output_token_ids = [100 + (index % 17) for index in range(completion_tokens)]
    else:
        completion_tokens = entry.cap
        finish = "length"
        answer_text = ""
        output_token_ids = [100 + (index % 17) for index in range(completion_tokens)]
    last = first + max(1, completion_tokens - 1) / 100.0
    end = last + 0.05
    if entry.is_text:
        prompt_tokens = 24
        prompt_sha = digest(["paired-text-prompt", entry.expected_code])
    else:
        prompt_tokens = entry.recipe.length
        prompt_sha = raw_recipe_token_digest(entry.recipe)
    cached = entry.expected_cached_tokens
    return {
        "prompt_tokens": prompt_tokens,
        "prompt_sha256": prompt_sha,
        "output_token_ids": output_token_ids,
        "completion_tokens": completion_tokens,
        "finish_reason": finish,
        "done": True,
        "status": "complete",
        "error": None,
        "http_status": 200,
        "cached_tokens": cached,
        "start": start,
        "first": first,
        "last": last,
        "end": end,
        "seed": seed,
        "answer_text": answer_text,
        "token_events": completion_tokens,
    }


def request_rows(profile, sampler, order, factors):
    rows_out = []
    for entry in paired.plan_entries(profile):
        raw = raw_request(entry, sampler, order, paired.ORDER_SEEDS[order], factors)
        rows_out.append(paired.build_paired_request_row(entry, raw, sampler, paired.ORDER_SEEDS[order]))
    return rows_out


def write_draft_evidence(arm_dir, profile, sampler, entries, records):
    arm_dir = paired.Path(arm_dir)
    start_id = "start-352"
    paired.obs.arm_native(arm_dir, start_id)
    groups = paired.plan_groups(entries)
    phases = list(groups)
    core._mark_phase(arm_dir, start_id, phases[-1])
    schedule = []
    calls = []
    workers = []
    row_by_case = {row["case"]: row for row in records}
    for seq, (phase, group) in enumerate(groups.items()):
        owners = [digest([f"owner-{phase}-{index}"]) for index in range(len(group))]
        issue_slots = []
        for index, (entry, owner) in enumerate(zip(group, owners, strict=True)):
            row = row_by_case[entry.case]
            issue_slots.append(
                {
                    "owner_sha256": owner,
                    "admitted": True,
                    "prompt_tokens": row["prompt_tokens"],
                    "max_tokens": entry.cap,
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
                    "prompt_sha256": row["prompt_token_sha256"],
                }
            )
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
        finish = "stop" if group[0].workload == "natural" else "length"
        rollback = phase == "shrink-probe"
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
                        "computed": 7 if rollback else 8,
                        "output_tokens": 1,
                        "finish": finish,
                    }
                    for owner in owners
                ],
            }
        )
        count = len(group)
        calls.append(
            {
                "start_id": start_id,
                "seq": seq,
                "phase": phase,
                "speculator": "MiniDSparkSpeculator",
                "query_width": 8,
                "requested_steps": 7,
                "num_reqs": count,
                "scheduled": [8] * count,
                "is_prefilling": [False] * count,
                "has_prefill": False,
                "draft_tokens": 7 * count,
                "width": 8 * count,
                "padded": 8 * count,
                "decode_graph_eligible": True,
                "execution": "decode-graph",
                "skip_drafts": False,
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
                "graph_reqs": count,
                "generations": 0,
                "storage": [],
                "slots": [
                    {
                        "owner_sha256": owner,
                        "slot": index,
                        "width": 8,
                        "incoming": 7,
                        "computed": 0,
                        "prompt_tokens": row_by_case[group[index].case]["prompt_tokens"],
                        "prompt_sha256": row_by_case[group[index].case]["prompt_token_sha256"],
                    }
                    for index, owner in enumerate(owners)
                ],
            }
        )
    save_rows(arm_dir / "draft-schedule.jsonl", schedule)
    for rank in range(2):
        rank_dir = arm_dir / f"rank-{rank}"
        rank_dir.mkdir()
        save(rank_dir / "draft.json", dspark.expected_dispatch())
        save(
            rank_dir / "joint.json",
            core.expected_joint_receipt(rank, sampler, profile=profile),
        )
        save(
            rank_dir / "draft-execution.json",
            {"speculator": "MiniDSparkSpeculator", "modes": ["decode-graph"], "width": 8},
        )
        save_rows(rank_dir / "draft-calls.jsonl", calls)
        save_rows(rank_dir / "draft-worker.jsonl", workers)
    return paired.analyze_paired_draft_evidence(
        arm_dir, mini_profiles.profile(profile), entries, sampler, records
    )


def needed_graph_counts(entries):
    needed = {}
    for group in paired.plan_groups(entries).values():
        width = len(group)
        for entry in group:
            if entry.workload in ("replay-before", "replay-after", "probe", "fixed") and entry.cap > 1:
                key = str(width)
                needed[key] = needed.get(key, 0) + (entry.cap - 1)
    return needed


def write_arm(
    arm_dir,
    profile,
    sampler,
    order,
    identity,
    entries,
    factors,
    *,
    port=23456,
):
    arm_dir.mkdir(parents=True)
    model = identity["model"]
    if profile == "4k":
        command = core.dspark_command(sampler, model=model, port=port)
        env = core.server_env(arm_dir, {"ROCR_VISIBLE_DEVICES": "0,1"})
        config = core.server_config_record(command, "dspark", sampler, model, env, arm_dir)
    else:
        profile_obj = mini_profiles.profile(profile)
        command = mini_long.serve_command(profile, 2, sampler, port, model=model)
        env = mini_long.serve_env(profile, evidence_dir="/evidence")
        config = mini_long.server_config_record(profile, 2, sampler, port, model=model, env=env)
        _ = profile_obj
    save(arm_dir / "server-command.json", command)
    save(arm_dir / "server-config.json", config)
    save(arm_dir / "startup.json", {"seconds": 4.0})
    for rank in range(2):
        save(arm_dir / f"worker-{rank}.json", worker_record("dspark", rank, identity))
    records = request_rows(profile, sampler, order, factors)
    save_rows(arm_dir / "requests.jsonl", records)
    save(arm_dir / "replay.json", paired.build_replay_summary(profile, records))
    save(arm_dir / "probe.json", paired.build_probe_summary(profile, records))
    save(arm_dir / "timing.json", paired.build_timing_summary(profile, sampler, records))
    draft = write_draft_evidence(arm_dir, profile, sampler, entries, records)
    save(arm_dir / "draft-evidence.json", draft)
    needed = needed_graph_counts(entries)
    logs = arm_dir / "logs"
    logs.mkdir()
    (logs / "server.log").write_text(
        "".join(
            f"| {width} | {width} | 0 | FULL | {count + 5} |\n" for width, count in sorted(needed.items())
        ),
        encoding="utf-8",
    )
    graphs = paired.build_paired_graph_summary(arm_dir, profile, entries, draft)
    save(arm_dir / "graphs.json", graphs)
    sample = {
        "time": 1.0,
        "hbm_devices": [{"bus": BDFS[rank], "used_bytes": 1024 * (rank + 1)} for rank in range(2)],
    }
    (arm_dir / "hbm.jsonl").write_text(json.dumps(sample) + "\n", encoding="utf-8")
    bdfs = core.placement_bdf_map(identity["device_placements"])
    memory = core.build_memory_record(arm_dir, bdfs)
    save(arm_dir / "memory.json", memory)
    identity_summary = paired.validate_paired_identity(identity, profile)
    memory_summary = core.validate_memory(arm_dir, memory, bdfs, {0: DEVICE_BYTES, 1: DEVICE_BYTES})
    capacity = paired.build_paired_capacity_record(profile, identity_summary, memory_summary, draft)
    save(arm_dir / "capacity.json", capacity)
    if sampler == "probabilistic":
        save(arm_dir / "request-validation.json", request_validation_record(profile, sampler))


def write_default_4k_control(directory, identity, output_sha, port):
    directory.mkdir(parents=True)
    model = identity["model"]
    command = core.expected_command("target", "greedy", model=model, port=port)
    env = core.server_env(directory, {"ROCR_VISIBLE_DEVICES": "0,1"})
    save(directory / "server-command.json", command)
    save(
        directory / "server-config.json",
        core.server_config_record(command, "target", "greedy", model, env, directory),
    )
    save(directory / "startup.json", {"seconds": 3.0})
    for rank in range(2):
        save(directory / f"worker-{rank}.json", worker_record("target", rank, identity))
    entry = next(item for item in core.request_plan("greedy") if item["case"] == "parity")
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
        "output_token_ids": [100 + (index % 17) for index in range(entry["cap"])],
        "first_event_tokens": 1,
        "token_events": entry["cap"],
        "seed": 7,
    }
    row = core.public_request_row(entry, raw, entry["phase"])
    save_rows(directory / "requests.jsonl", [row])
    (directory / "logs").mkdir()
    (directory / "logs" / "server.log").write_text("", encoding="utf-8")
    return row


def build_paired_evidence(
    evidence,
    profile="4k",
    orders=("ab", "ba"),
    *,
    fail_cells=(),
    model="/model",
    job_id="35201",
    review_date="2026-12-31",
):
    evidence = Path(evidence)
    evidence.mkdir(parents=True)
    identity = identity_record(profile=profile, model=model, job_id=job_id)
    save(evidence / "identity.json", identity)
    events = [
        {
            "event": "start",
            "gate": paired.GATE,
            "profile": profile,
            "order": orders[0] if len(orders) == 1 else "both",
            "tp": 2,
        },
        {"event": "progress", "gate": paired.GATE, "stage": "allocation"},
        {"event": "complete", "status": "complete"},
    ]
    (evidence / "events.jsonl").write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events), encoding="utf-8"
    )
    save(evidence / "protocol.json", paired.build_protocol_record(profile, model))
    entries = paired.plan_entries(profile)
    root_validation = request_validation_record(profile, "probabilistic")
    save(evidence / "request-validation.json", root_validation)
    for order in orders:
        order_dir = evidence / "orders" / order
        order_dir.mkdir(parents=True)
        save(
            order_dir / "pass.json",
            {
                "schema_version": 1,
                "gate": paired.GATE,
                "kind": paired.KIND,
                "order": order,
                "profile": profile,
                "tp": 2,
                "model": model,
                "seed": paired.ORDER_SEEDS[order],
                "plan": paired.plan_public(profile),
            },
        )
        factors = {}
        for workload in ("fixed", "natural"):
            for load in paired.profile_loads(profile):
                factors[(workload, load)] = 1.2 if (order, workload, load) in fail_cells else 1.01
        for sampler in paired.ORDERS[order]:
            write_arm(
                order_dir / sampler,
                profile,
                sampler,
                order,
                identity,
                entries,
                factors,
                port=23456 if sampler == "greedy" else 23457,
            )
    rollback = evidence / "rollback"
    rollback.mkdir()
    baseline = write_default_4k_control(rollback / "baseline", identity, "p" * 64, 23458)
    restarted = write_default_4k_control(rollback / "restarted", identity, "p" * 64, 23459)
    save(
        rollback / "rollback.json",
        paired.build_paired_rollback_record(baseline["output_sha256"], restarted["output_sha256"]),
    )
    natural_rows = []
    for order in orders:
        for sampler in paired.ARMS:
            natural_rows.extend(
                row
                for row in rows(evidence / "orders" / order / sampler / "requests.jsonl")
                if row["workload"] == "natural"
            )
    save(evidence / "quality-review.json", paired.build_quality_review(natural_rows, review_date))
    core.write_manifest(evidence, paired.GATE)
    return evidence


def rewrite_manifest(evidence):
    core.write_manifest(Path(evidence), paired.GATE)


def copy_evidence(source, destination):
    import shutil

    shutil.copytree(source, destination)
    for config_path in Path(destination).rglob("server-config.json"):
        config = read(config_path)
        if isinstance(config, dict) and isinstance(config.get("env"), dict):
            config["env"]["VLLM_CDNA2_EVIDENCE_DIR"] = str(config_path.parent.resolve())
            save(config_path, config)
    return Path(destination)


def mutate_json(path, mutator):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    mutator(data)
    save(path, data)


def test_protocol_plan_profiles_and_loads():
    assert paired.profile_loads("4k") == (1, 4)
    assert paired.profile_loads("256k-shared") == (1, 2)
    assert paired.profile_slots("4k") == 4 and paired.profile_slots("256k-shared") == 2
    for profile in ("4k", "256k-shared"):
        entries = paired.plan_entries(profile)
        by_case = {entry.case: entry for entry in entries}
        assert by_case["shrink-probe-0"].phase == "shrink-probe"
        if profile == "4k":
            assert sum(entry.workload == "replay-before" for entry in entries) == 4
            assert "cold-producer" not in by_case
        else:
            assert by_case["cold-producer"].recipe.length == 262656
            assert by_case["replay-before-0"].recipe.length == 262176
            assert by_case["replay-before-0"].expected_cached_tokens == 262144
        assert {entry.load for entry in entries if entry.workload == "fixed"} == set(
            paired.profile_loads(profile)
        )
        assert {entry.load for entry in entries if entry.workload == "natural"} == set(
            paired.profile_loads(profile)
        )
        protocol = paired.build_protocol_record(profile, "/model")
        paired.validate_protocol_record(protocol, profile, "/model")
        bad = copy.deepcopy(protocol)
        bad["plan"][0]["cap"] = 999
        with pytest.raises(ValueError):
            paired.validate_protocol_record(bad, profile, "/model")


def test_natural_codes_and_blind_quality_contract():
    entries = [entry for entry in paired.plan_entries("4k") if entry.workload == "natural"]
    natural_rows = [
        paired.build_paired_request_row(
            entry,
            raw_request(entry, "probabilistic", "ab", paired.ORDER_SEEDS["ab"], {}),
            "probabilistic",
            paired.ORDER_SEEDS["ab"],
        )
        for entry in entries
    ]
    receipt = paired.build_quality_review(natural_rows, "2026-12-31")
    summary = paired.validate_quality_review(receipt, natural_rows)
    assert summary["blind"] is True and summary["cases"] == len(natural_rows)
    assert "greedy" not in json.dumps(receipt) and "probabilistic" not in json.dumps(receipt)
    for mutate in (
        lambda d: d.__setitem__("pending", True),
        lambda d: d.__setitem__("status", "pending"),
        lambda d: d["cases"][0].__setitem__("passed", False),
        lambda d: d.__setitem__("date", "not-a-date"),
        lambda d: d.__setitem__("grader", "unknown"),
        lambda d: d.pop("receipt_sha256"),
        lambda d: d["cases"][0].__setitem__("arm", "greedy"),
    ):
        bad = copy.deepcopy(receipt)
        mutate(bad)
        with pytest.raises(ValueError):
            paired.validate_quality_review(bad, natural_rows)
    missing = copy.deepcopy(receipt)
    missing["cases"] = missing["cases"][1:]
    with pytest.raises(ValueError):
        paired.validate_quality_review(missing, natural_rows)
    failed_rows = copy.deepcopy(natural_rows)
    failed_rows[0]["answer_text"] = "no code here"
    failed_rows[0]["answer_sha256"] = paired.sha256_text("no code here")
    failed_rows[0]["extracted_code"] = None
    failed_rows[0]["passed"] = False
    failed_rows[0]["blind_id"] = digest(
        ["paired-natural", failed_rows[0]["case"], failed_rows[0]["answer_sha256"]]
    )
    failed_receipt = paired.build_quality_review(failed_rows, "2026-12-31")
    with pytest.raises(ValueError, match="failed"):
        paired.validate_quality_review(failed_receipt, failed_rows)
    # Grader only scans planted code markers; generated code-like text is never executed.
    code_entry = entries[0]
    code_raw = raw_request(code_entry, "greedy", "ab", paired.ORDER_SEEDS["ab"], {})
    code_raw["answer_text"] = f"__import__('os').system('false') {code_entry.expected_code}"
    code_row = paired.build_paired_request_row(code_entry, code_raw, "greedy", paired.ORDER_SEEDS["ab"])
    assert code_row["passed"] is True and code_row["extracted_code"] == code_entry.expected_code


@pytest.mark.parametrize("profile", ("4k", "256k-shared"))
def test_paired_request_recipe_digest_normalization_and_replay_probe(profile):
    entries = paired.plan_entries(profile)
    by_case = {entry.case: entry for entry in entries}
    sampler = "greedy"
    order_seed = paired.ORDER_SEEDS["ab"]

    # Live completion evidence records digest(sent prompt tokens); synthetic rows
    # preserve both the recipe contract digest and the raw prompt-token digest.
    synthetic = by_case["replay-before-0"]
    prompt_tokens = mini_long.recipe_tokens(synthetic.recipe)
    raw_digest = digest(prompt_tokens)
    recipe_digest = mini_long.recipe_digest(synthetic.recipe)
    assert raw_digest != recipe_digest
    raw = raw_request(synthetic, sampler, "ab", order_seed, {})
    raw["prompt_tokens"] = len(prompt_tokens)
    raw["prompt_sha256"] = raw_digest
    row = paired.build_paired_request_row(synthetic, raw, sampler, order_seed)
    assert row["prompt_sha256"] == recipe_digest
    assert row["prompt_sha256"] == synthetic.prompt_public["prompt_sha256"]
    assert row["prompt_token_sha256"] == raw_digest
    assert set(row) == paired.REQUEST_ROW_KEYS
    paired.validate_paired_request_row(row, synthetic, profile, sampler, order_seed)

    bad = copy.deepcopy(row)
    bad["prompt_sha256"] = raw_digest
    with pytest.raises(ValueError, match="recipe digest mismatch"):
        paired.validate_paired_request_row(bad, synthetic, profile, sampler, order_seed)
    bad["prompt_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="recipe digest mismatch"):
        paired.validate_paired_request_row(bad, synthetic, profile, sampler, order_seed)
    bad_token = copy.deepcopy(row)
    bad_token["prompt_token_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="prompt token digest mismatch"):
        paired.validate_paired_request_row(bad_token, synthetic, profile, sampler, order_seed)
    bad_token["prompt_token_sha256"] = recipe_digest
    with pytest.raises(ValueError, match="prompt token digest mismatch"):
        paired.validate_paired_request_row(bad_token, synthetic, profile, sampler, order_seed)
    bad_token["prompt_token_sha256"] = "not-a-digest"
    with pytest.raises(ValueError, match="Invalid prompt token digest"):
        paired.validate_paired_request_row(bad_token, synthetic, profile, sampler, order_seed)
    wrong_raw = copy.deepcopy(raw)
    wrong_raw["prompt_sha256"] = digest(["wrong-live-prompt"])
    wrong_row = paired.build_paired_request_row(synthetic, wrong_raw, sampler, order_seed)
    with pytest.raises(ValueError, match="prompt token digest mismatch"):
        paired.validate_paired_request_row(wrong_row, synthetic, profile, sampler, order_seed)
    wrong_length = copy.deepcopy(raw)
    wrong_length["prompt_tokens"] += 1
    with pytest.raises(ValueError, match="prompt length"):
        paired.build_paired_request_row(synthetic, wrong_length, sampler, order_seed)

    natural = next(entry for entry in entries if entry.is_text)
    natural_raw = raw_request(natural, sampler, "ab", order_seed, {})
    natural_row = paired.build_paired_request_row(natural, natural_raw, sampler, order_seed)
    assert natural_row["prompt_sha256"] == natural_raw["prompt_sha256"]
    assert natural_row["prompt_token_sha256"] == natural_raw["prompt_sha256"]
    paired.validate_paired_request_row(natural_row, natural, profile, sampler, order_seed)
    bad_natural = copy.deepcopy(natural_row)
    bad_natural["prompt_sha256"] = "not-a-digest"
    with pytest.raises(ValueError, match="Invalid prompt digest"):
        paired.validate_paired_request_row(bad_natural, natural, profile, sampler, order_seed)
    bad_natural = copy.deepcopy(natural_row)
    bad_natural["prompt_token_sha256"] = "not-a-digest"
    with pytest.raises(ValueError, match="Invalid prompt token digest"):
        paired.validate_paired_request_row(bad_natural, natural, profile, sampler, order_seed)
    bad_natural = copy.deepcopy(natural_row)
    bad_natural["prompt_token_sha256"] = digest(["other-natural-prompt"])
    with pytest.raises(ValueError, match="natural prompt digest mismatch"):
        paired.validate_paired_request_row(bad_natural, natural, profile, sampler, order_seed)

    records = []
    for entry in entries:
        raw = raw_request(entry, sampler, "ab", order_seed, {})
        records.append(paired.build_paired_request_row(entry, raw, sampler, order_seed))
    for entry, row in zip(entries, records, strict=True):
        paired.validate_paired_request_row(row, entry, profile, sampler, order_seed)
    paired.validate_replay_summary(paired.build_replay_summary(profile, records), profile, records)
    paired.validate_probe_summary(paired.build_probe_summary(profile, records), profile, records)
    replay = paired.build_replay_summary(profile, records)
    assert replay["matched"] is True and replay["status"] == "pass"
    probe = paired.build_probe_summary(profile, records)
    assert probe["status"] == "pass" and probe["all_complete"] is True


@pytest.mark.parametrize("profile", ("4k", "256k-shared"))
def test_paired_synthetic_schedule_and_worker_raw_digest_evidence(tmp_path, profile):
    entries = paired.plan_entries(profile)
    records = request_rows(profile, "greedy", "ab", {})
    arm = tmp_path / "arm"
    draft = write_draft_evidence(arm, profile, "greedy", entries, records)
    assert draft["profile"] == profile
    by_case = {entry.case: entry for entry in entries}
    synthetic = by_case["replay-before-0"]
    row = next(item for item in records if item["case"] == synthetic.case)
    assert row["prompt_sha256"] == mini_long.recipe_digest(synthetic.recipe)
    assert row["prompt_token_sha256"] == digest(mini_long.recipe_tokens(synthetic.recipe))

    # A mutated schedule digest fails closed against the row raw token digest.
    schedule_path = arm / paired.obs.SCHEDULE
    schedule = rows(schedule_path)
    original_schedule = copy.deepcopy(schedule)
    target = next(event for event in schedule if not event["returned"] and event["phase"] == "replay-before")
    target["slots"][0]["prompt_sha256"] = row["prompt_sha256"]
    save_rows(schedule_path, schedule)
    with pytest.raises(ValueError, match="Scheduled prompt digest mismatch"):
        paired.analyze_paired_draft_evidence(arm, mini_profiles.profile(profile), entries, "greedy", records)

    # Restore the valid schedule, then mutate one worker prompt digest.
    save_rows(schedule_path, original_schedule)
    worker_path = arm / "rank-0" / paired.obs.WORKER
    workers = rows(worker_path)
    target_worker = next(event for event in workers if event["phase"] == "replay-before")
    target_worker["slots"][0]["prompt_sha256"] = row["prompt_sha256"]
    save_rows(worker_path, workers)
    with pytest.raises(ValueError, match="worker prompt digest mismatch"):
        paired.analyze_paired_draft_evidence(arm, mini_profiles.profile(profile), entries, "greedy", records)


@pytest.mark.parametrize("profile", ("4k", "256k-shared"))
def test_valid_paired_attempt_passes_both_orders(tmp_path, profile):
    evidence = build_paired_evidence(tmp_path / "attempt", profile=profile)
    result = paired.review_paired_attempts([evidence], profile)
    assert result["status"] == "pass", result["failures"]
    assert result["action"] == "qualify-probabilistic-tp2"
    assert result["qualified"] is True
    assert result["qualified_under_owner_waiver"] is False
    assert result["default_change_eligible"] is False
    assert result["first_token_gate"]["passed"] is True
    assert set(result["summary"]["orders"]) == {"ab", "ba"}
    for order in ("ab", "ba"):
        arms = result["summary"]["orders"][order]["arms"]
        assert set(arms) == {"greedy", "probabilistic"}
        assert arms["probabilistic"]["replay"]["matched"] is True
        assert arms["probabilistic"]["probe"]["status"] == "pass"
        assert arms["probabilistic"]["draft"]["rejection_observed"] is True
        assert arms["probabilistic"]["draft"]["rollback_observed"] is True
        assert arms["probabilistic"]["draft"]["recovery_observed"] is True
        assert arms["probabilistic"]["request_validation"]["case_count"] == 7
        assert arms["probabilistic"]["capacity"]["max_active_slots"] == paired.profile_slots(profile)
    assert result["failures"] == []
    assert result["warnings"] == []


def test_combined_order_attempts_pass_and_missing_duplicate_order_reject(tmp_path):
    ab = build_paired_evidence(tmp_path / "ab", orders=("ab",), job_id="35201")
    ba = build_paired_evidence(tmp_path / "ba", orders=("ba",), job_id="35202")
    result = paired.review_paired_attempts([ab, ba], "4k")
    assert result["status"] == "pass", result["failures"]
    assert set(result["summary"]["orders"]) == {"ab", "ba"}
    single = paired.review_paired_attempts([ab], "4k")
    assert single["status"] == "fail"
    assert any("Missing launch order" in failure for failure in single["failures"])
    duplicate = paired.review_paired_attempts([ab, copy.deepcopy(ab)], "4k")
    assert duplicate["status"] == "fail"


def test_first_token_gate_threshold_and_waiver_accept(tmp_path):
    # Exactly at 1.05 passes.
    evidence = build_paired_evidence(tmp_path / "at-limit")
    for order in ("ab", "ba"):
        for sampler in ("greedy", "probabilistic"):
            path = evidence / "orders" / order / sampler / "requests.jsonl"
            data = rows(path)
            for row in data:
                if row["workload"] in ("fixed", "natural") and sampler == "probabilistic":
                    target = 1.05 * (0.1 if row["workload"] == "fixed" else 0.12)
                    if row["load"] > 1:
                        target = 1.05 * ((0.1 if row["workload"] == "fixed" else 0.12) + 0.05)
                    start = row["timings"]["start"]
                    first = start + target
                    last = row["timings"]["last"]
                    # Preserve last >= first by extending last if needed.
                    if last < first:
                        last = first + 0.01
                    end = max(row["timings"]["end"], last + 0.05)
                    row["timings"] = paired._timing_summary(
                        start, first, last, end, row["completion_tokens"], row["finish_reason"], row["status"]
                    )
            save_rows(path, data)
            arm = evidence / "orders" / order / sampler
            records = rows(arm / "requests.jsonl")
            save(arm / "timing.json", paired.build_timing_summary("4k", sampler, records))
            save(arm / "replay.json", paired.build_replay_summary("4k", records))
            save(arm / "probe.json", paired.build_probe_summary("4k", records))
    rewrite_manifest(evidence)
    result = paired.review_paired_attempts([evidence], "4k")
    assert result["status"] == "pass", result["failures"]
    assert result["action"] == "qualify-probabilistic-tp2"

    failing = build_paired_evidence(
        tmp_path / "waiver", fail_cells=(("ab", "fixed", 1), ("ba", "natural", 4))
    )
    rejected = paired.review_paired_attempts([failing], "4k")
    assert rejected["status"] == "fail" and rejected["action"] == "reject"
    failing_cells = rejected["first_token_gate"]["failing_cells"]
    assert len(failing_cells) == 2
    identity = read(failing / "identity.json")
    waiver = {
        "schema_version": 1,
        "kind": "owner-waiver",
        "title": "M1.5 first-token gate waiver for measured cells",
        "issue": 329,
        "date": "2026-12-31",
        "owner": "Mobocop",
        "signature": "signed-by Mobocop",
        "commit": identity["provenance"]["head_sha"],
        "source_sha256": identity["provenance"]["source_sha256"],
        "sif_sha256": identity["provenance"]["sif_sha256"],
        "wheel_sha256": identity["provenance"]["wheel_sha256"],
        "profile": "4k",
        "tp": 2,
        "job_ids": [identity["allocation"]["job_id"]],
        "workloads": ["fixed", "natural"],
        "orders": ["ab", "ba"],
        "failing_cells": [dict(item) for item in failing_cells],
        "limits": {"max_ratio": 1.25, "max_cells": 2},
        "scope": "Only the exact measured ab/fixed/c1 and ba/natural/c4 first-token cells; no config change.",
        "rollback": {
            "trigger": "Any drift or unwaived gate failure",
            "procedure": "Retain greedy default and stop probabilistic adoption",
        },
        "expiry": "2027-01-31",
    }
    waiver_path = tmp_path / "waiver.json"
    waiver_path.write_text(json.dumps(waiver), encoding="utf-8")
    accepted = paired.review_paired_attempts([failing], "4k", owner_waiver=waiver_path)
    assert accepted["status"] == "pass", accepted["failures"]
    assert accepted["action"] == "qualified-under-owner-waiver"
    assert accepted["qualified_under_owner_waiver"] is True
    assert accepted["default_change_eligible"] is False
    assert accepted["first_token_gate"]["waived"] is True
    assert accepted["owner_waiver"]["issue"] == 329

    mutants = [
        lambda d: d.pop("signature"),
        lambda d: d.__setitem__("signature", ""),
        lambda d: d.__setitem__("issue", 352),
        lambda d: d.__setitem__("date", "not-a-date"),
        lambda d: d.__setitem__("expiry", d["date"]),
        lambda d: d.__setitem__("commit", "0" * 40),
        lambda d: d.__setitem__("sif_sha256", "0" * 64),
        lambda d: d.__setitem__("job_ids", ["other"]),
        lambda d: d.__setitem__("orders", ["ab"]),
        lambda d: d.__setitem__("workloads", ["fixed"]),
        lambda d: d.__setitem__("failing_cells", d["failing_cells"][:1]),
        lambda d: d["failing_cells"][0].__setitem__("ratio", 1.06),
        lambda d: d.__setitem__("failing_cells", []),
        lambda d: d["limits"].__setitem__("max_ratio", 1.05),
        lambda d: d["limits"].__setitem__("max_cells", 99),
        lambda d: d.__setitem__("scope", ""),
        lambda d: d.pop("rollback"),
        lambda d: d["rollback"].__setitem__("procedure", ""),
        lambda d: d.__setitem__("extra", "blanket"),
    ]
    for mutator in mutants:
        bad = copy.deepcopy(waiver)
        mutator(bad)
        bad_path = tmp_path / "bad-waiver.json"
        bad_path.write_text(json.dumps(bad), encoding="utf-8")
        result = paired.review_paired_attempts([failing], "4k", owner_waiver=bad_path)
        assert result["status"] == "fail" and result["action"] == "reject", mutator
    # Extra non-failing cell is rejected.
    extra = copy.deepcopy(waiver)
    extra["failing_cells"].append({"order": "ab", "kind": "natural", "load": 1, "ratio": 1.01})
    extra_path = tmp_path / "extra-waiver.json"
    extra_path.write_text(json.dumps(extra), encoding="utf-8")
    assert paired.review_paired_attempts([failing], "4k", owner_waiver=extra_path)["action"] == "reject"
    # Waiver cannot cure non-first-token failures.
    broken = build_paired_evidence(tmp_path / "broken", fail_cells=(("ab", "fixed", 1),))
    mutate_json(broken / "quality-review.json", lambda d: d.__setitem__("pending", True))
    broken_waiver = copy.deepcopy(waiver)
    broken_waiver["failing_cells"] = [
        item for item in broken_waiver["failing_cells"] if item["order"] == "ab"
    ]
    broken_waiver["limits"]["max_cells"] = 1
    broken_path = tmp_path / "broken-waiver.json"
    broken_path.write_text(json.dumps(broken_waiver), encoding="utf-8")
    rewrite_manifest(broken)
    assert paired.review_paired_attempts([broken], "4k", owner_waiver=broken_path)["action"] == "reject"


def test_request_validation_gate_mutations_on_paired_arm(tmp_path):
    evidence = build_paired_evidence(tmp_path / "attempt")
    root_validation = evidence / "request-validation.json"
    for mutate in (
        lambda d: d["cases"][0].__setitem__("http_status", 200),
        lambda d: d["cases"][0].__setitem__("completion_token_events", 1),
        lambda d: d.__setitem__("health_after", {"http_status": 500, "ok": False}),
        lambda d: d.__setitem__("slot_admissions_during_validation", 1),
        lambda d: d.__setitem__("sampler", "greedy"),
        lambda d: d.__setitem__("profile", "256k-shared"),
        lambda d: d["cases"].pop(),
        lambda d: d["cases"][0].__setitem__("rejected", False),
        lambda d: d["cases"][0].__setitem__("field", "bad_words"),
    ):
        copied = tmp_path / f"mut-{abs(hash(str(mutate)))}"
        copy_evidence(evidence, copied)
        for path in (
            copied / "orders/ab/probabilistic/request-validation.json",
            copied / "request-validation.json",
        ):
            mutate_json(path, mutate)
        rewrite_manifest(copied)
        result = paired.review_paired_attempts([copied], "4k")
        assert result["status"] == "fail" and result["action"] == "reject"
    # Missing validation file fails closed.
    missing = tmp_path / "missing"
    copy_evidence(evidence, missing)
    for path in (
        missing / "orders/ab/probabilistic/request-validation.json",
        missing / "request-validation.json",
    ):
        path.unlink()
    rewrite_manifest(missing)
    result = paired.review_paired_attempts([missing], "4k")
    assert result["status"] == "fail"
    assert any("request-validation" in failure for failure in result["failures"])
    # Root validation must match a probabilistic arm record.
    root = read(root_validation)
    root["health_after"] = {"http_status": 200, "ok": True}
    root["cases"][0]["error_sha256"] = "a" * 64
    save(root_validation, root)
    rewrite_manifest(evidence)
    result = paired.review_paired_attempts([evidence], "4k")
    assert result["status"] == "fail"
    assert any("Root request-validation" in failure for failure in result["failures"])


def _mutate_arm_file(evidence, relative, mutator, *, rewrite=True):
    path = evidence / relative
    if path.suffix == ".json":
        mutate_json(path, mutator)
    else:
        data = rows(path)
        mutator(data)
        save_rows(path, data)
    if rewrite:
        rewrite_manifest(evidence)


@pytest.mark.parametrize("sampler", ("greedy", "probabilistic"))
def test_replay_probe_and_draft_mutations_reject(tmp_path, sampler):
    base = build_paired_evidence(tmp_path / "base")
    cases = [
        (
            f"orders/ab/{sampler}/requests.jsonl",
            lambda data: next(r for r in data if r["case"] == "replay-after-0").__setitem__(
                "output_sha256", "0" * 64
            ),
        ),
        (
            f"orders/ab/{sampler}/requests.jsonl",
            lambda data: next(row for row in data if row["case"] == "replay-before-0").__setitem__(
                "prompt_token_sha256", "0" * 64
            ),
        ),
        (
            f"orders/ab/{sampler}/requests.jsonl",
            lambda data: next(row for row in data if row["case"] == "replay-before-0").__setitem__(
                "prompt_sha256", "0" * 64
            ),
        ),
        (
            f"orders/ab/{sampler}/replay.json",
            lambda data: data["pairs"][0].__setitem__("matched", False),
        ),
        (
            f"orders/ab/{sampler}/probe.json",
            lambda data: data["cases"][0].__setitem__("finish_reason", "stop"),
        ),
        (
            f"orders/ab/{sampler}/draft-schedule.jsonl",
            lambda data: next(e for e in data if not e["returned"] and e["phase"] == "shrink-probe")["slots"][
                0
            ].__setitem__("admitted", False),
        ),
        (
            f"orders/ab/{sampler}/draft-schedule.jsonl",
            lambda data: next(e for e in data if e["returned"])["slots"].pop(),
        ),
        (
            f"orders/ab/{sampler}/draft-schedule.jsonl",
            lambda data: next(e for e in data if not e["returned"])["slots"][0].__setitem__(
                "prompt_sha256", "0" * 64
            ),
        ),
        (
            f"orders/ab/{sampler}/rank-0/joint.json",
            lambda data: data.__setitem__(
                "logits_shape",
                [2, 7, 200058] if data.get("logits_shape") == [4, 7, 200058] else [4, 7, 200058],
            ),
        ),
        (
            f"orders/ab/{sampler}/draft-evidence.json",
            lambda data: data["scheduler"].__setitem__("rejected", 0),
        ),
        (
            f"orders/ab/{sampler}/timing.json",
            lambda data: data["cells"]["fixed"]["c1"]["ttft_s"].__setitem__("median", 999.0),
        ),
    ]
    for index, (relative, mutator) in enumerate(cases):
        copy_evidence_path = tmp_path / f"case-{sampler}-{index}"
        copy_evidence(base, copy_evidence_path)
        _mutate_arm_file(copy_evidence_path, relative, mutator)
        result = paired.review_paired_attempts([copy_evidence_path], "4k")
        assert result["status"] == "fail" and result["action"] == "reject", (
            relative,
            index,
            result["failures"],
        )


def test_probabilistic_requires_rejection_rollback_and_recovery(tmp_path):
    base = build_paired_evidence(tmp_path / "base")
    # Remove rollback position drop from probabilistic arm.
    no_rollback = tmp_path / "no-rollback"
    copy_evidence(base, no_rollback)

    def remove_rollback(data):
        for event in data:
            if event["returned"]:
                for slot in event["slots"]:
                    slot["computed"] = 8

    _mutate_arm_file(no_rollback, "orders/ab/probabilistic/draft-schedule.jsonl", remove_rollback)
    result = paired.review_paired_attempts([no_rollback], "4k")
    assert result["status"] == "fail"
    assert any("rollback" in failure.lower() for failure in result["failures"])

    # Remove all rejection counts by making sampled 8 (accepted all proposals).
    no_reject = tmp_path / "no-reject"
    copy_evidence(base, no_reject)

    def remove_reject(data):
        for event in data:
            if event["returned"]:
                for slot in event["slots"]:
                    slot["sampled"] = 8

    _mutate_arm_file(no_reject, "orders/ab/probabilistic/draft-schedule.jsonl", remove_reject)
    result = paired.review_paired_attempts([no_reject], "4k")
    assert result["status"] == "fail"
    assert any("rejection" in failure.lower() for failure in result["failures"])


def test_draft_duplicate_admission_stale_owner_missing_return_reject(tmp_path):
    base = build_paired_evidence(tmp_path / "base")
    for name, mutator in (
        (
            "duplicate",
            lambda data: next(e for e in data if not e["returned"] and e["phase"] == "replay-after")["slots"][
                0
            ].__setitem__(
                "owner_sha256",
                next(e for e in data if not e["returned"] and e["phase"] == "replay-before")["slots"][0][
                    "owner_sha256"
                ],
            ),
        ),
        (
            "stale",
            lambda data: next(e for e in data if e["returned"])["slots"][0].__setitem__(
                "owner_sha256", "1" * 64
            ),
        ),
        (
            "missing",
            lambda data: data.remove(next(e for e in data if e["returned"])),
        ),
    ):
        evidence = tmp_path / name
        copy_evidence(base, evidence)
        _mutate_arm_file(evidence, "orders/ab/probabilistic/draft-schedule.jsonl", mutator)
        result = paired.review_paired_attempts([evidence], "4k")
        assert result["status"] == "fail", name


def test_natural_fixed_separation_and_capped_length_not_natural(tmp_path):
    base = build_paired_evidence(tmp_path / "base")
    # A natural row marked length with matching token count is honest; reported as length_capped.
    capped = tmp_path / "capped"
    copy_evidence(base, capped)
    orders_file = capped / "orders/ab/probabilistic/requests.jsonl"
    data = rows(orders_file)
    natural = next(row for row in data if row["workload"] == "natural" and row["load"] == 1)
    natural["finish_reason"] = "length"
    natural["completion_tokens"] = natural["cap"]
    natural["timings"] = paired._timing_summary(
        natural["timings"]["start"],
        natural["timings"]["first"],
        natural["timings"]["first"] + 0.01 * (natural["cap"] - 1),
        natural["timings"]["first"] + 0.01 * (natural["cap"] - 1) + 0.05,
        natural["cap"],
        "length",
        natural["status"],
    )
    save_rows(orders_file, data)
    arm = capped / "orders/ab/probabilistic"
    records = rows(arm / "requests.jsonl")
    save(arm / "timing.json", paired.build_timing_summary("4k", "probabilistic", records))
    save(arm / "replay.json", paired.build_replay_summary("4k", records))
    save(arm / "probe.json", paired.build_probe_summary("4k", records))
    rewrite_manifest(capped)
    result = paired.review_paired_attempts([capped], "4k")
    # Natural correctness still requires answer quality and scheme consistency; record honest length.
    cell = result["summary"]["orders"]["ab"]["arms"]["probabilistic"]["timing"]["cells"]["natural"]["c1"]
    assert cell["length_capped"] == 1 and cell["natural_stops"] == 0
    # Natural row with length finish but token count not equal to cap is rejected.
    bad = tmp_path / "bad-natural"
    copy_evidence(base, bad)
    path = bad / "orders/ab/probabilistic/requests.jsonl"
    data = rows(path)
    natural = next(row for row in data if row["workload"] == "natural" and row["load"] == 1)
    natural["finish_reason"] = "length"
    save_rows(path, data)
    rewrite_manifest(bad)
    result = paired.review_paired_attempts([bad], "4k")
    assert result["status"] == "fail"


def test_quality_missing_pending_failed_and_labels_reject(tmp_path):
    base = build_paired_evidence(tmp_path / "base")
    for name, mutator in (
        ("pending", lambda d: d.__setitem__("pending", True)),
        ("status", lambda d: d.__setitem__("status", "pending")),
        ("failed-case", lambda d: d["cases"][0].__setitem__("passed", False)),
        ("missing-case", lambda d: d["cases"].pop()),
        ("label", lambda d: d["cases"][0].__setitem__("arm", "greedy")),
        ("digest", lambda d: d.__setitem__("receipt_sha256", "0" * 64)),
        ("grader", lambda d: d.__setitem__("grader", "human")),
    ):
        evidence = tmp_path / name
        copy_evidence(base, evidence)
        mutate_json(evidence / "quality-review.json", mutator)
        rewrite_manifest(evidence)
        result = paired.review_paired_attempts([evidence], "4k")
        assert result["status"] == "fail" and result["action"] == "reject", name
    missing = tmp_path / "missing-quality"
    copy_evidence(base, missing)
    (missing / "quality-review.json").unlink()
    rewrite_manifest(missing)
    assert paired.review_paired_attempts([missing], "4k")["status"] == "fail"
    # A natural answer with a foreign/wrong code fails closed.
    wrong = tmp_path / "wrong-answer"
    copy_evidence(base, wrong)
    path = wrong / "orders/ba/greedy/requests.jsonl"
    data = rows(path)
    row = next(item for item in data if item["workload"] == "natural")
    row["answer_text"] = "MINI-OTHER-CODE"
    row["answer_sha256"] = paired.sha256_text(row["answer_text"])
    row["extracted_code"] = "MINI-OTHER-CODE"
    row["expected_code"] = next(
        entry.expected_code for entry in paired.plan_entries("4k") if entry.case == row["case"]
    )
    row["foreign_codes_found"] = ["MINI-OTHER-CODE"]
    row["passed"] = False
    row["blind_id"] = digest(["paired-natural", row["case"], row["answer_sha256"]])
    save_rows(path, data)
    rewrite_manifest(wrong)
    result = paired.review_paired_attempts([wrong], "4k")
    assert result["status"] == "fail"


def test_missing_ranks_orders_manifest_token_leak_and_local_paths_reject(tmp_path):
    base = build_paired_evidence(tmp_path / "base")
    cases = []
    missing_worker = tmp_path / "worker"
    copy_evidence(base, missing_worker)
    (missing_worker / "orders/ab/greedy/worker-1.json").unlink()
    rewrite_manifest(missing_worker)
    cases.append(missing_worker)
    tampered = tmp_path / "tampered"
    copy_evidence(base, tampered)
    mutate_json(
        tampered / "orders/ab/greedy/requests.jsonl" if False else tampered / "orders/ab/greedy/timing.json",
        lambda d: d["cells"]["fixed"]["c1"].__setitem__("requests", 99),
    )
    cases.append(tampered)  # manifest digest now mismatches
    leak = tmp_path / "leak"
    copy_evidence(base, leak)
    mutate_json(leak / "orders/ab/greedy/timing.json", lambda d: d.__setitem__("prompt_token_ids", [1, 2]))
    rewrite_manifest(leak)
    cases.append(leak)
    path_leak = tmp_path / "path"
    copy_evidence(base, path_leak)
    mutate_json(
        path_leak / "orders/ab/greedy/timing.json",
        lambda d: d.__setitem__("detail", "/home/someone/private"),
    )
    rewrite_manifest(path_leak)
    cases.append(path_leak)
    for evidence in cases:
        result = paired.review_paired_attempts([evidence], "4k")
        assert result["status"] == "fail" and result["action"] == "reject", evidence
    # Failed/cancelled event lifecycle.
    for status, event in (
        ("failed", {"event": "failed", "status": "failed", "failure": "x"}),
        ("cancelled", {"event": "cancelled", "status": "cancelled"}),
    ):
        evidence = tmp_path / status
        copy_evidence(base, evidence)
        mutate_json(
            evidence / "identity.json",
            lambda d: d.__setitem__("status", status)
            or d.__setitem__("failure", None if status == "cancelled" else "ValueError: fault"),
        )
        events = [{"event": "start", "gate": paired.GATE}, event]
        (evidence / "events.jsonl").write_text(
            "".join(json.dumps(item) + "\n" for item in events), encoding="utf-8"
        )
        rewrite_manifest(evidence)
        result = paired.review_paired_attempts([evidence], "4k")
        assert result["status"] == "fail" and result["action"] == "reject"


def test_graph_memory_capacity_rollback_and_wrong_profile_reject(tmp_path):
    base = build_paired_evidence(tmp_path / "base")
    mutators = [
        ("graphs.json", lambda d: d.__setitem__("needed", {})),
        ("memory.json", lambda d: d.__setitem__("available", False)),
        ("capacity.json", lambda d: d.__setitem__("max_active_slots", 1)),
        ("server-config.json", lambda d: d["env"].__setitem__("VLLM_CDNA2_PROFILE", "fused")),
        ("rank-1/joint.json", lambda d: d.__setitem__("sampler", "greedy")),
    ]
    for index, (relative, mutator) in enumerate(mutators):
        evidence = tmp_path / f"arm-{index}"
        copy_evidence(base, evidence)
        target = f"orders/ab/probabilistic/{relative}"
        if relative == "server-config.json":
            mutate_json(evidence / target, mutator)
            mutate_json(
                evidence / "orders/ab/greedy/server-config.json",
                lambda d: d["env"].__setitem__("VLLM_CDNA2_PROFILE", "fused"),
            )
        elif relative == "rank-1/joint.json":
            mutate_json(evidence / target, mutator)
        else:
            mutate_json(evidence / target, mutator)
        rewrite_manifest(evidence)
        result = paired.review_paired_attempts([evidence], "4k")
        assert result["status"] == "fail", (relative, result["failures"])
    # Rollback mismatch / missing.
    evidence = tmp_path / "rollback"
    copy_evidence(base, evidence)
    mutate_json(evidence / "rollback/rollback.json", lambda d: d.__setitem__("matched", False))
    rewrite_manifest(evidence)
    assert paired.review_paired_attempts([evidence], "4k")["status"] == "fail"
    # Wrong profile in identity/protocol.
    evidence = tmp_path / "profile"
    copy_evidence(base, evidence)
    mutate_json(evidence / "identity.json", lambda d: d.__setitem__("profile", "256k-shared"))
    rewrite_manifest(evidence)
    assert paired.review_paired_attempts([evidence], "4k")["status"] == "fail"


def test_paired_review_is_deterministic_and_cli_import_light(tmp_path):
    evidence = build_paired_evidence(tmp_path / "attempt")
    first = paired.review_paired_attempts([evidence], "4k")
    second = paired.review_paired_attempts([evidence], "4k")
    assert first == second
    env = dict(os.environ, PYTHONPATH=f"{ROOT / 'src'}:{ROOT}")
    help_proc = subprocess.run(
        [sys.executable, "-m", "scripts.mini_mi210_tp2_probabilistic", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "review" in help_proc.stdout
    code = (
        "import sys; import scripts.mini_mi210_tp2_probabilistic as q; "
        "assert not any(name in sys.modules for name in ('torch','vllm','transformers'))"
    )
    light = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False)
    assert light.returncode == 0, light.stderr
    out = tmp_path / "review.json"
    review = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.mini_mi210_tp2_probabilistic",
            "review",
            "--profile",
            "4k",
            "--attempt",
            str(evidence),
            "--output",
            str(out),
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert review.returncode == 0, review.stderr
    assert read(out) == first
    # Core delegating CLI help remains import-light.
    core_help = subprocess.run(
        [sys.executable, "-m", "scripts.mini_mi210_tp2", "--help"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert core_help.returncode == 0 and "run-paired" in core_help.stdout
    assert "review-paired" in core_help.stdout


def test_request_validation_callers_use_served_model_name():
    import ast

    script_paths = (
        ROOT / "scripts" / "mini_mi210_tp2_probabilistic.py",
        ROOT / "scripts" / "mini_mi210_tp2_long.py",
    )
    for script_path in script_paths:
        tree = ast.parse(script_path.read_text(encoding="utf-8"))
        calls = []
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name == "run_request_validation":
                calls.append(node)
        assert calls, script_path
        for call in calls:
            assert all(keyword.arg != "model" for keyword in call.keywords), script_path
            assert any(keyword.arg == "schedule_dir" for keyword in call.keywords), script_path
    for case in core.request_validation_cases():
        _, _, body = core.request_validation_body(case["case"], model="/model")
        assert body["model"] == mini_long.MODEL_NAME == core.serve.MODEL


def test_request_validation_helper_contract_and_mutations():
    for profile in ("4k", "256k-shared"):
        cases = core.request_validation_cases()
        assert [item["case"] for item in cases] == [
            "temperature-0",
            "temperature-0.5",
            "top-p-0.9",
            "top-k-10",
            "logit-bias",
            "bad-words",
            "structured-outputs",
        ]
        assert [item["field"] for item in cases] == [
            "temperature",
            "temperature",
            "top_p",
            "top_k",
            "logit_bias",
            "bad_words",
            "structured_outputs",
        ]
        record = request_validation_record(profile)
        core.validate_request_validation_record(record, profile, "probabilistic")
        mutations = [
            lambda d: d["cases"][0].__setitem__("http_status", 200),
            lambda d: d["cases"][0].__setitem__("completion_token_events", 1),
            lambda d: d["cases"][0].__setitem__("rejected", False),
            lambda d: d["cases"][0].__setitem__("field", "bad_words"),
            lambda d: d["cases"].pop(),
            lambda d: d.__setitem__("sampler", "greedy"),
            lambda d: d.__setitem__("profile", "256k-shared" if profile == "4k" else "4k"),
            lambda d: d.__setitem__("health_after", {"http_status": 503, "ok": False}),
            lambda d: d.__setitem__("slot_admissions_during_validation", 1),
            lambda d: d.__setitem__("zero_completion_token_events", False),
            lambda d: d["cases"][0].__setitem__("error_sha256", "not-a-sha"),
            lambda d: d["cases"][0].__setitem__("error_category", "accepted"),
            lambda d: d["cases"][0].__setitem__("error_category", "http-rejected"),
            lambda d: d["cases"][0].__setitem__("http_status", 404),
            lambda d: d["cases"][0].__setitem__("error_category", "top_p"),
            lambda d: d.__setitem__("request_model", "/model"),
        ]
        for mutator in mutations:
            bad = copy.deepcopy(record)
            mutator(bad)
            with pytest.raises(ValueError):
                core.validate_request_validation_record(bad, profile, "probabilistic")
        with pytest.raises(ValueError):
            core.validate_request_validation_record(record, profile, "greedy")
        # Builder records failures honestly rather than passing.
        outcomes = [
            {
                "http_status": 400,
                "completion_token_events": 0,
                "rejected": True,
                "error_category": case["field"],
                "error_sha256": "f" * 64,
            }
            for case in cases
        ]
        outcomes[0]["http_status"] = 200
        outcomes[0]["rejected"] = False
        failed = core.build_request_validation_record(
            profile,
            "probabilistic",
            outcomes,
            health_http_status=200,
            slot_admissions_during_validation=0,
        )
        assert failed["status"] == "fail" and failed["all_rejected"] is False
        with pytest.raises(ValueError):
            core.validate_request_validation_record(failed, profile, "probabilistic")
        # 404/model-not-found is never accepted, even if an outcome claims rejected.
        not_found = [
            {
                "http_status": 404,
                "completion_token_events": 0,
                "rejected": True,
                "error_category": "temperature",
                "error_sha256": "f" * 64,
            }
            for _ in cases
        ]
        failed_404 = core.build_request_validation_record(
            profile,
            "probabilistic",
            not_found,
            health_http_status=200,
            slot_admissions_during_validation=0,
        )
        assert failed_404["status"] == "fail"
        assert failed_404["all_rejected"] is False
        assert all(item["rejected"] is False for item in failed_404["cases"])
        with pytest.raises(ValueError):
            core.validate_request_validation_record(failed_404, profile, "probabilistic")
        # Missing/unclassified category is preserved as fail-closed evidence.
        unclassified = copy.deepcopy(outcomes)
        unclassified[0]["http_status"] = 400
        unclassified[0]["rejected"] = False
        unclassified[0]["error_category"] = None
        failed_unclassified = core.build_request_validation_record(
            profile,
            "probabilistic",
            unclassified,
            health_http_status=200,
            slot_admissions_during_validation=0,
        )
        assert failed_unclassified["status"] == "fail"
        assert failed_unclassified["cases"][0]["error_category"] is None
        with pytest.raises(ValueError):
            core.validate_request_validation_record(failed_unclassified, profile, "probabilistic")
        # Both an expected field category and the specific sampling-policy
        # category pass for 400/422 rejections with zero tokens.
        for status in (400, 422):
            for category_mode in ("field", "sampling-policy"):
                policy = []
                for case in cases:
                    category = case["field"] if category_mode == "field" else "sampling-policy"
                    policy.append(
                        {
                            "http_status": status,
                            "completion_token_events": 0,
                            "rejected": True,
                            "error_category": category,
                            "error_sha256": "f" * 64,
                        }
                    )
                accepted = core.build_request_validation_record(
                    profile,
                    "probabilistic",
                    policy,
                    health_http_status=200,
                    slot_admissions_during_validation=0,
                )
                assert accepted["status"] == "pass"
                core.validate_request_validation_record(accepted, profile, "probabilistic")


def test_existing_4k_and_long_reviewers_require_probabilistic_validation(tmp_path):
    from tests.cpu import test_mini_mi210_tp2 as core_tests
    from tests.cpu import test_mini_mi210_tp2_long as long_tests

    attempt = core_tests.write_attempt(tmp_path, name="core", sampler="probabilistic")
    assert core.review_attempt(attempt, sampler="probabilistic")["status"] == "pass"
    for index, mutator in enumerate(
        (
            lambda d: d["cases"][0].__setitem__("http_status", 200),
            lambda d: d["cases"][0].__setitem__("completion_token_events", 1),
            lambda d: d["cases"].pop(),
            lambda d: d.__setitem__("profile", "256k-shared"),
            lambda d: d.__setitem__("sampler", "greedy"),
            lambda d: d.__setitem__("health_after", {"http_status": 503, "ok": False}),
        )
    ):
        copied = Path(tmp_path / f"core-{index}")
        copied.mkdir()
        import shutil

        shutil.copytree(attempt, copied / "attempt")
        target = copied / "attempt" / "request-validation.json"
        mutate_json(target, mutator)
        core.write_manifest(copied / "attempt")
        result = core.review_attempt(copied / "attempt", sampler="probabilistic")
        assert result["status"] == "fail", index
    (attempt / "request-validation.json").unlink()
    core.write_manifest(attempt)
    result = core.review_attempt(attempt, sampler="probabilistic")
    assert result["status"] == "fail"
    assert any("request-validation" in failure for failure in result["failures"])
    # Greedy behavior is unaffected and does not require request-validation evidence.
    greedy = core_tests.write_attempt(tmp_path, name="greedy", sampler="greedy")
    assert not (greedy / "request-validation.json").exists()
    assert core.review_attempt(greedy, sampler="greedy")["status"] == "pass"
    long_evidence = long_tests.build_long_evidence(tmp_path / "long", sampler="probabilistic")
    assert lr.review_long_attempt(long_evidence, sampler="probabilistic")["status"] == "pass"
    for index, mutator in enumerate(
        (
            lambda d: d["cases"][0].__setitem__("http_status", 200),
            lambda d: d["cases"][0].__setitem__("completion_token_events", 1),
            lambda d: d["cases"].pop(),
            lambda d: d.__setitem__("sampler", "greedy"),
            lambda d: d.__setitem__("profile", "4k"),
            lambda d: d.__setitem__("slot_admissions_during_validation", 1),
        )
    ):
        copied = Path(tmp_path / f"long-{index}")
        copied.mkdir()
        import shutil

        shutil.copytree(long_evidence, copied / "attempt")
        src = copied / "attempt"
        for config_path in src.rglob("server-config.json"):
            config = read(config_path)
            if isinstance(config, dict) and isinstance(config.get("env"), dict):
                config["env"]["VLLM_CDNA2_EVIDENCE_DIR"] = str(config_path.parent.resolve())
                save(config_path, config)
        mutate_json(src / "request-validation.json", mutator)
        core.write_manifest(src, lr.GATE)
        result = lr.review_long_attempt(src, sampler="probabilistic")
        assert result["status"] == "fail", index
    greedy_long = long_tests.build_long_evidence(tmp_path / "long-greedy", sampler="greedy")
    assert not (greedy_long / "request-validation.json").exists()
    assert lr.review_long_attempt(greedy_long, sampler="greedy")["status"] == "pass"
    core.write_manifest(long_evidence, lr.GATE)


def test_wrapper_static_contract():
    assert SCRIPT.is_file()
    assert (SCRIPT.stat().st_mode & 0o111) != 0
    text = SCRIPT.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "bash scripts/mini-mi210-tp2-probabilistic.sh <profile> <order>" in text
    assert "mini_mi210_tp2_probabilistic review" in text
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
    assert "APPLICATIONS" in text and "/applications.json" in text
    assert "/home/software/tools/apptainer/1.5.0/bin" in text
    outer_tmpdir = 'export TMPDIR="$scratch" APPTAINER_TMPDIR="$scratch"'
    assert outer_tmpdir in text
    assert text.index(outer_tmpdir) < text.index("export HOME=/tmp TMPDIR=/tmp APPTAINER_TMPDIR=/tmp")
    heredoc_lines = [line for line in text.splitlines() if "<<'INNER'" in line]
    assert len(heredoc_lines) == 1
    assert '| tee -a "$log"' in heredoc_lines[0]
    assert "apptainer exec" in heredoc_lines[0]
    check = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert check.returncode == 0, check.stderr
    for args in ((), ("4k",), ("512k", "ab"), ("4k", "cd"), ("256k-chat", "ab")):
        proc = subprocess.run(["bash", str(SCRIPT), *args], capture_output=True, text=True, check=False)
        assert proc.returncode == 2, (args, proc.stdout, proc.stderr)


def test_run_paired_fails_closed_on_bad_allocation(tmp_path, monkeypatch):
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
    rc = paired.run_paired_qualification("4k", "ab", "/model", out)
    assert rc == 1
    identity = read(out / "identity.json")
    assert identity["status"] == "failed" and identity["failure"]
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "start" and events[-1]["event"] == "failed"
    core.validate_manifest(out, paired.GATE)
    result = paired.review_paired_attempts([out], "4k")
    assert result["status"] == "fail" and result["action"] == "reject"
    with pytest.raises(ValueError):
        paired.run_paired_qualification("256k-chat", "ab", "/model", tmp_path / "bad")


def test_paired_server_contracts_and_env_overrides_rejected(tmp_path):
    # 4K exact dspark command requires no profile opt-in; 256k-shared requires pinned profile env.
    for profile in ("4k", "256k-shared"):
        evidence = build_paired_evidence(tmp_path / f"profile-{profile}", profile=profile)
        arm = evidence / "orders/ab/probabilistic"
        for case, relative in (
            ("command", "server-command.json"),
            ("env", "server-config.json"),
            ("sample-env", "server-config.json"),
        ):
            copied = tmp_path / f"copy-{profile}-{case}"
            copy_evidence(evidence, copied)
            target = copied / "orders/ab/probabilistic" / relative
            if case == "command":
                data = read(target)
                index = data.index("--max-model-len") + 1
                data[index] = "2048"
                save(target, data)
            elif case == "env":
                mutate_json(target, lambda d: d["env"].__setitem__("VLLM_CDNA2_PROFILE", "fused"))
            else:
                mutate_json(target, lambda d: d["env"].__setitem__("VLLM_CDNA2_MINI_PROFILE", "256k-chat"))
            rewrite_manifest(copied)
            result = paired.review_paired_attempts([copied], profile)
            assert result["status"] == "fail", (profile, case)
        profile_env = read(arm / "server-config.json")["env"]
        if profile == "256k-shared":
            assert profile_env["VLLM_CDNA2_MINI_PROFILE"] == "256k-shared"
        else:
            assert profile_env.get("VLLM_CDNA2_MINI_PROFILE") is None
    # Cross-profile evidence is rejected.
    evidence = build_paired_evidence(tmp_path / "cross", profile="4k")
    result = paired.review_paired_attempts([evidence], "256k-shared")
    assert result["status"] == "fail"


def test_input_seed_mismatch_and_lost_completion_reject(tmp_path):
    base = build_paired_evidence(tmp_path / "base")
    copied = tmp_path / "seed"
    copy_evidence(base, copied)
    path = copied / "orders/ab/probabilistic/requests.jsonl"
    data = rows(path)
    data[0]["seed"] = 999
    save_rows(path, data)
    rewrite_manifest(copied)
    result = paired.review_paired_attempts([copied], "4k")
    assert result["status"] == "fail"
    copied = tmp_path / "lost"
    copy_evidence(base, copied)
    path = copied / "orders/ab/greedy/requests.jsonl"
    data = rows(path)
    data[0]["status"] = "failed"
    data[0]["error"] = "ValueError: lost"
    save_rows(path, data)
    rewrite_manifest(copied)
    result = paired.review_paired_attempts([copied], "4k")
    assert result["status"] == "fail"


def test_applications_input_fails_closed_for_missing_or_unlocked_file(tmp_path):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="applications"):
        paired.run_paired_qualification("4k", "ab", "/model", out, applications=tmp_path / "missing.json")
    bad = tmp_path / "bad.json"
    bad.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError):
        paired.run_paired_qualification("4k", "ab", "/model", out, applications=bad)


def test_run_paired_qualification_monkeypatched_pipeline(tmp_path, monkeypatch):
    import shutil
    import types

    seed = build_paired_evidence(tmp_path / "seed")
    identity = read(seed / "identity.json")
    env = allocation_env()
    env.update(
        {
            "HEAD_SHA": identity["provenance"]["head_sha"],
            "SOURCE_SHA256": identity["provenance"]["source_sha256"],
            "SIF_SHA256": identity["provenance"]["sif_sha256"],
            "WHEEL_SHA256": identity["provenance"]["wheel_sha256"],
        }
    )
    for key in list(os.environ):
        if key.startswith("SLURM_") or key.startswith("VLLM_CDNA2_"):
            monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    import socket

    monkeypatch.setattr(socket, "gethostname", lambda: "mi210-node")
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    monkeypatch.setattr(core, "collect_memory_entitlement", lambda: identity["memory_entitlement"])
    monkeypatch.setattr(core, "collect_host_metadata", lambda: {})
    monkeypatch.setattr(core, "collect_runtime_identity", lambda torch, host: identity["runtime"])
    monkeypatch.setattr(core, "verify_checkpoint", lambda model: identity["checkpoint"])
    monkeypatch.setattr(core, "collect_devices", lambda torch: identity["devices"])
    monkeypatch.setattr(
        core,
        "collect_device_placements",
        lambda torch, allocation, devices: identity["device_placements"],
    )

    def copy_arm(arm_dir, profile_name, sampler, order_seed, model, identity_summary, entries):
        order = Path(arm_dir).parent.name
        shutil.copytree(seed / "orders" / order / sampler, arm_dir)
        config_path = Path(arm_dir) / "server-config.json"
        config = read(config_path)
        config["env"]["VLLM_CDNA2_EVIDENCE_DIR"] = str(Path(arm_dir).resolve())
        save(config_path, config)
        validation = read(Path(arm_dir) / "request-validation.json") if sampler == "probabilistic" else None
        return {"request_validation": validation}

    def copy_control(directory, sampler, model, identity_summary):
        directory = Path(directory)
        source = seed / "rollback" / directory.name
        shutil.copytree(source, directory)
        config_path = directory / "server-config.json"
        config = read(config_path)
        config["env"]["VLLM_CDNA2_EVIDENCE_DIR"] = str(directory.resolve())
        save(config_path, config)
        return rows(directory / "requests.jsonl")[0]

    monkeypatch.setattr(paired, "run_paired_arm", copy_arm)
    monkeypatch.setattr(paired.long_gate, "run_default_4k_control", copy_control)
    out = tmp_path / "run"
    rc = paired.run_paired_qualification("4k", "both", "/model", out)
    assert rc == 0
    assert read(out / "identity.json")["status"] == "complete"
    result = paired.review_paired_attempts([out], "4k")
    assert result["status"] == "pass", result["failures"]
    assert result["action"] == "qualify-probabilistic-tp2"


def test_run_request_validation_live_loopback_helper(tmp_path):
    import http.server
    import threading

    schedule_dir = tmp_path / "arm"
    schedule_dir.mkdir()
    start_id = "start-352"
    base_event = {
        "start_sha256": digest(start_id),
        "seq": 0,
        "phase": "measured-0",
        "returned": False,
        "slots": [
            {
                "owner_sha256": digest(["owner"]),
                "admitted": True,
                "prompt_tokens": 16,
                "max_tokens": 4,
            }
        ],
    }
    (schedule_dir / paired.obs.SCHEDULE).write_text(json.dumps(base_event) + "\n", encoding="utf-8")
    mode = {
        "accept": False,
        "status": 200,
        "bodies": [],
        "reject_status": 400,
        "category": "field",
        "model_check": True,
    }

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def do_GET(self):
            if self.path == "/health":
                self.send_response(mode["status"])
                self.end_headers()
                self.wfile.write(b"{}")
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            mode["bodies"].append(body)
            if self.path != "/v1/completions":
                self.send_response(404)
                self.end_headers()
                return
            if mode["accept"]:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                payload = {"choices": [{"index": 0, "token_ids": [7], "text": "x"}]}
                self.wfile.write(("data: " + json.dumps(payload) + "\n\ndata: [DONE]\n\n").encode())
                return
            if mode["model_check"] and body.get("model") != mini_long.MODEL_NAME:
                error = json.dumps(
                    {"error": {"message": f"The model `{body.get('model')}` does not exist"}}
                ).encode()
                self.send_response(404)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(error)
                return
            field = "temperature"
            if body.get("top_p") != 1.0:
                field = "top_p"
            elif body.get("top_k") not in (-1, 0):
                field = "top_k"
            elif body.get("logit_bias"):
                field = "logit_bias"
            elif body.get("bad_words"):
                field = "bad_words"
            elif body.get("structured_outputs") is not None:
                field = "structured_outputs"
            if mode["category"] == "field":
                message = f"Mini probabilistic DSpark requires valid {field}"
            elif mode["category"] == "sampling-policy":
                message = "Mini probabilistic DSpark sampling policy rejects this request"
            elif mode["category"] == "missing":
                message = "invalid request"
            elif mode["category"] == "wrong":
                message = "invalid top_p setting"
            else:
                message = f"The model `{body.get('model')}` does not exist"
            error = json.dumps({"error": {"message": message}}).encode()
            self.send_response(mode["reject_status"])
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(error)

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base = f"http://127.0.0.1:{server.server_port}"
        record = core.run_request_validation(
            base, "4k", "probabilistic", schedule_dir=schedule_dir, timeout=5
        )
        assert record["status"] == "pass"
        core.validate_request_validation_record(record, "4k", "probabilistic")
        assert mode["bodies"][0]["temperature"] == 0.0
        assert mode["bodies"][0]["max_tokens"] == 4 and mode["bodies"][0]["top_p"] == 1.0
        assert mode["bodies"][0]["top_k"] == -1
        assert [item["field"] for item in record["cases"]] == [
            "temperature",
            "temperature",
            "top_p",
            "top_k",
            "logit_bias",
            "bad_words",
            "structured_outputs",
        ]
        assert all(item["http_status"] == 400 for item in record["cases"])
        assert all(item["completion_token_events"] == 0 for item in record["cases"])
        assert record["request_model"] == mini_long.MODEL_NAME == core.serve.MODEL
        assert all(body["model"] == mini_long.MODEL_NAME for body in mode["bodies"])
        # A legacy checkpoint-path model argument cannot change the request model.
        legacy = core.run_request_validation(
            base,
            "4k",
            "probabilistic",
            schedule_dir=schedule_dir,
            model="/model",
            timeout=5,
        )
        assert legacy["status"] == "pass"
        assert mode["bodies"][-1]["model"] == mini_long.MODEL_NAME
        # Expected field, sampling-policy and 422 categories pass with zero tokens.
        mode["category"] = "sampling-policy"
        policy = core.run_request_validation(
            base, "4k", "probabilistic", schedule_dir=schedule_dir, timeout=5
        )
        assert policy["status"] == "pass"
        mode["category"] = "field"
        mode["reject_status"] = 422
        unprocessable = core.run_request_validation(
            base, "4k", "probabilistic", schedule_dir=schedule_dir, timeout=5
        )
        assert unprocessable["status"] == "pass"
        mode["reject_status"] = 400
        # 404 model-not-found, missing category and wrong field category fail.
        for bad_mode in (
            {"reject_status": 404, "category": "missing"},
            {"reject_status": 400, "category": "missing"},
            {"reject_status": 400, "category": "wrong"},
        ):
            mode.update(bad_mode)
            failed = core.run_request_validation(
                base, "4k", "probabilistic", schedule_dir=schedule_dir, timeout=5
            )
            assert failed["status"] == "fail", bad_mode
            assert failed["all_rejected"] is False, bad_mode
            with pytest.raises(ValueError):
                core.validate_request_validation_record(failed, "4k", "probabilistic")
        mode.update({"reject_status": 400, "category": "field"})
        # A 200 + token event response fails closed rather than passing.
        mode["accept"] = True
        accepted = core.run_request_validation(
            base, "4k", "probabilistic", schedule_dir=schedule_dir, timeout=5
        )
        assert accepted["status"] == "fail"
        assert accepted["all_rejected"] is False
        assert accepted["zero_completion_token_events"] is False
        with pytest.raises(ValueError):
            core.validate_request_validation_record(accepted, "4k", "probabilistic")
        # Health must still be 200 after invalid requests.
        mode["accept"] = False
        mode["status"] = 503
        unhealthy = core.run_request_validation(
            base, "4k", "probabilistic", schedule_dir=schedule_dir, timeout=5
        )
        assert unhealthy["status"] == "fail"
        assert unhealthy["health_after"]["http_status"] == 503
    finally:
        server.shutdown()
        thread.join(timeout=5)
