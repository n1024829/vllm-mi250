"""Offline MI210 TP2 4K qualification runner/reviewer and wrapper contracts."""

import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts import mini_mi210_tp2 as q
from vllm_cdna2 import runtime
from vllm_cdna2.io import digest, read, rows, save, save_rows
from vllm_cdna2.models.inkling2 import dspark

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "mini-mi210-tp2.sh"
DEVICE_BYTES = 68_702_699_520
BDFS = ("0000:03:00.0", "0000:04:00.0")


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


def tp1_allocation_env(**overrides):
    env = {
        "SLURM_JOB_ID": "23456",
        "SLURM_JOB_PARTITION": "MI210",
        "SLURM_JOB_NUM_NODES": "1",
        "SLURM_NNODES": "1",
        "SLURMD_NODENAME": "mi210-node",
        "SLURM_GPUS_ON_NODE": "1",
        "SLURM_JOB_GPUS": "0",
        "ROCR_VISIBLE_DEVICES": "0",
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
        "build_identity": q.expected_build_identity(site),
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
    _, files = q._model_assets()
    target = files[q.TARGET_WEIGHT]
    mtp = files[q.MTP_WEIGHT]
    draft = dspark.draft_lock("original")
    return {
        "path": model,
        "revision": q.PINNED_REVISION,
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


def identity_record(env=None, hostname="mi210-node", model="/model"):
    env = allocation_env() if env is None else env
    allocation = q.validate_allocation(env, hostname)
    return {
        "schema_version": 1,
        "gate": q.GATE,
        "kind": "runner",
        "tp": 2,
        "profile": "4k",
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
        "devices": devices_record(),
        "device_placements": placements_record(allocation),
    }


def request_timing(arm, case):
    if case == "c1":
        tps = 60.0 if arm == "target" else 100.0
        start, first, end = 0.0, 0.1, 1.3
        last = first + 63 / tps
        if last > end:
            end = last + 0.05
    elif case in ("c2-0", "c2-1"):
        if arm == "target":
            tps, start, first, end = 80.0, 10.0, 10.1, 11.28
        else:
            tps, start, first, end = 126.0, 10.0, 10.1, 10.914285714285714
        last = first + 63 / tps
    else:
        tps, start, first, end = 100.0, 20.0, 20.1, 20.5
        last = first + 31 / tps
    return start, first, last, end


def raw_request(arm, entry):
    start, first, last, end = request_timing(arm, entry["case"])
    cap = entry["cap"]
    ids = [100 + (i % 17) for i in range(cap)]
    return {
        "prompt_token_ids": [0] * entry["prompt_tokens"],
        "output_token_ids": ids,
        "cap": cap,
        "completion_tokens": cap,
        "finish_reason": "length",
        "done": True,
        "status": "complete",
        "error": None,
        "http_status": 200,
        "first_event_tokens": 1,
        "token_events": cap,
        "start": start,
        "first": first,
        "last": last,
        "end": end,
    }


def request_rows(arm, sampler):
    plan = q.request_plan(sampler)
    return [q.public_request_row(entry, raw_request(arm, entry), entry["phase"]) for entry in plan]


def worker_record(arm, rank, identity):
    return {
        "rank": rank,
        "method": "none" if arm == "target" else "dspark",
        "model": "vllm_cdna2.models.inkling2_mini.mini",
        "experts": "vllm_cdna2.models.inkling2.backend.moe",
        "loop_passes": 3,
        "visits": q.expected_mini_visits(),
        "formats": q.expected_mini_formats(),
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
        for case in q.request_validation_cases()
    ]
    return q.build_request_validation_record(
        profile,
        sampler,
        outcomes,
        health_http_status=200,
        slot_admissions_during_validation=0,
    )


def write_arm(arm_dir, arm, sampler, model, identity, plan):
    arm_dir.mkdir(parents=True)
    command = q.expected_command(arm, sampler, model=model, port=23456)
    env = q.server_env(arm_dir, {"ROCR_VISIBLE_DEVICES": "0,1"})
    save(arm_dir / "server-command.json", command)
    save(
        arm_dir / "server-config.json",
        q.server_config_record(command, arm, sampler, model, env, arm_dir),
    )
    save(arm_dir / "startup.json", {"seconds": 4.0})
    for rank in range(2):
        save(arm_dir / f"worker-{rank}.json", worker_record(arm, rank, identity))
    records = request_rows(arm, sampler)
    save_rows(arm_dir / "requests.jsonl", records)
    timing = q.build_timing_summary(records)
    save(arm_dir / "timing.json", timing)
    sample = {
        "time": 1.0,
        "hbm_devices": [{"bus": BDFS[rank], "used_bytes": 1024 * (rank + 1)} for rank in range(2)],
    }
    (arm_dir / "hbm.jsonl").write_text(json.dumps(sample) + "\n", encoding="utf-8")
    (arm_dir / "logs").mkdir()
    if arm == "target":
        needed = q.target_graph_needs(plan)
        lines = [f"| {width} | {width} | 0 | FULL | {count} |" for width, count in needed.items()]
        (arm_dir / "logs" / "server.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        start_id = "start-337"
        q.obs.arm_native(arm_dir, start_id)
        q._mark_phase(arm_dir, start_id, "measured-2")
        schedule = []
        calls = {"0": [], "1": []}
        workers = {"0": [], "1": []}
        phases = [
            ("measured-0", "c1", 1, 64),
            ("measured-1", "c2", 2, 64),
            ("measured-2", "parity", 1, 32),
        ]
        for seq, (phase, cohort, count, cap) in enumerate(phases):
            owners = [digest(f"{phase}-{index}") for index in range(count)]
            slots = [
                {
                    "owner_sha256": owner,
                    "admitted": True,
                    "prompt_tokens": 1024,
                    "max_tokens": cap,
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
                for owner in owners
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
                    "slots": slots,
                }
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
                            "finish": None,
                        }
                        for owner in owners
                    ],
                }
            )
            for rank in range(2):
                calls[str(rank)].append(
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
                        "slots": [
                            {
                                "owner_sha256": owner,
                                "slot": index,
                                "width": 8,
                                "incoming": 7,
                                "computed": 0,
                                "prompt_tokens": 1024,
                            }
                            for index, owner in enumerate(owners)
                        ],
                    }
                )
                workers[str(rank)].append(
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
                                "prompt_tokens": 1024,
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
            save(rank_dir / "joint.json", q.expected_joint_receipt(rank, sampler))
            save(
                rank_dir / "draft-execution.json",
                {"speculator": "MiniDSparkSpeculator", "modes": ["decode-graph"], "width": 8},
            )
            save_rows(rank_dir / "draft-calls.jsonl", calls[str(rank)])
            save_rows(rank_dir / "draft-worker.jsonl", workers[str(rank)])
        (arm_dir / "logs" / "server.log").write_text(
            "| 8 | 8 | 0 | FULL | 10 |\n| 16 | 16 | 0 | FULL | 10 |\n", encoding="utf-8"
        )
    graphs = q.build_graph_summary(arm_dir, arm, plan)
    save(arm_dir / "graphs.json", graphs)
    bdfs = q.placement_bdf_map(identity["device_placements"])
    memory = q.build_memory_record(arm_dir, bdfs)
    save(arm_dir / "memory.json", memory)
    if arm == "dspark":
        save(arm_dir / "draft-evidence.json", q.validate_draft_evidence(arm_dir, sampler, plan))
    return records


def write_attempt(
    tmp_path,
    *,
    name="attempt",
    orders=("ab", "ba"),
    sampler="greedy",
    model="/model",
    identity=None,
    write_manifest=True,
):
    evidence = tmp_path / name
    evidence.mkdir()
    identity = identity_record(model=model) if identity is None else identity
    save(evidence / "identity.json", identity)
    events = [
        {"event": "start", "gate": q.GATE, "sampler": sampler},
        {"event": "progress", "gate": q.GATE, "stage": "complete"},
        {"event": "complete", "status": "complete"},
    ]
    (evidence / "events.jsonl").write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events), encoding="utf-8"
    )
    if sampler == "probabilistic":
        save(evidence / "request-validation.json", request_validation_record())
    plan = q.request_plan(sampler)
    target_parities = []
    for order in orders:
        order_dir = evidence / "orders" / order
        order_dir.mkdir(parents=True)
        save(
            order_dir / "pass.json",
            {
                "schema_version": 1,
                "gate": q.GATE,
                "order": order,
                "sampler": sampler,
                "model": model,
                "plan": q.plan_public(sampler),
            },
        )
        parities = {}
        for arm in q.ORDERS[order]:
            arm_records = write_arm(order_dir / arm, arm, sampler, model, identity, plan)
            if arm == "target":
                parities["target"] = next(
                    row["output_sha256"] for row in arm_records if row["case"] == "parity"
                )
            else:
                parities["dspark"] = next(
                    row["output_sha256"] for row in arm_records if row["case"] == "parity"
                )
        target_timing = read(order_dir / "target" / "timing.json")
        dspark_timing = read(order_dir / "dspark" / "timing.json")
        save(order_dir / "summary.json", q.compare_arm_timings(target_timing, dspark_timing))
        target_parities.append(parities["target"])
    rollback = evidence / "rollback"
    rollback.mkdir()
    command = q.expected_command("target", sampler, model=model, port=23457)
    env = q.server_env(rollback, {"ROCR_VISIBLE_DEVICES": "0,1"})
    save(rollback / "server-command.json", command)
    save(
        rollback / "server-config.json",
        q.server_config_record(command, "target", sampler, model, env, rollback),
    )
    save(rollback / "startup.json", {"seconds": 3.0})
    for rank in range(2):
        save(rollback / f"worker-{rank}.json", worker_record("target", rank, identity))
    entry = next(item for item in plan if item["case"] == "parity")
    raw = raw_request("target", entry)
    parity_row = q.public_request_row(entry, raw, entry["phase"])
    save_rows(rollback / "requests.jsonl", [parity_row])
    save(rollback / "rollback.json", q.build_rollback_record(parity_row["output_sha256"], target_parities[0]))
    (rollback / "logs").mkdir()
    (rollback / "logs" / "server.log").write_text("", encoding="utf-8")
    if write_manifest:
        q.write_manifest(evidence)
    return evidence


def rewrite_manifest(attempt):
    q.write_manifest(Path(attempt))


def mutate_json(path, mutator):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    mutator(data)
    save(path, data)


def test_valid_attempt_passes_both_orders(tmp_path):
    attempt = write_attempt(tmp_path)
    result = q.review_attempt(attempt)
    assert result["status"] == "pass", result["failures"]
    assert result["action"] == "qualify-4k-tp2"
    assert result["sampler"] == "greedy"
    assert set(result["summary"]["orders"]) == {"ab", "ba"}
    assert result["summary"]["combined"]["all_passed"] is True
    assert result["summary"]["combined"]["speedup_c1_min"] == pytest.approx(100 / 60)
    assert result["failures"] == []


def test_combined_order_attempts_pass(tmp_path):
    attempt_ab = write_attempt(tmp_path, name="ab", orders=("ab",))
    attempt_ba = write_attempt(tmp_path, name="ba", orders=("ba",))
    result = q.review_attempts([attempt_ab, attempt_ba])
    assert result["status"] == "pass", result["failures"]
    assert result["action"] == "qualify-4k-tp2"
    assert set(result["summary"]["orders"]) == {"ab", "ba"}


def test_single_order_rejects_and_duplicate_order_rejects(tmp_path):
    attempt = write_attempt(tmp_path, name="single", orders=("ab",))
    result = q.review_attempt(attempt)
    assert result["status"] == "fail"
    assert any("Missing launch order" in failure for failure in result["failures"])
    duplicate = write_attempt(tmp_path, name="dup", orders=("ab",))
    result = q.review_attempts([attempt, duplicate])
    assert result["status"] == "fail"
    assert any("Duplicate launch order" in failure for failure in result["failures"])


@pytest.mark.parametrize(
    "sampler,change",
    [
        ("greedy", {"temperature": 1.0}),
        ("probabilistic", {"temperature": 0.0}),
    ],
)
def test_wrong_sampler_temperature_rejected(tmp_path, sampler, change):
    attempt = write_attempt(tmp_path, sampler=sampler)
    for arm in ("target", "dspark"):
        path = attempt / "orders" / "ab" / arm / "requests.jsonl"
        data = rows(path)
        data[0].update(change)
        save_rows(path, data)
    rewrite_manifest(attempt)
    result = q.review_attempt(attempt)
    assert result["status"] == "fail"


def test_probabilistic_attempt_passes(tmp_path):
    attempt = write_attempt(tmp_path, sampler="probabilistic")
    result = q.review_attempt(attempt, sampler="probabilistic")
    assert result["status"] == "pass", result["failures"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"SLURM_JOB_PARTITION": "MI250"},
        {"SLURM_GPUS_ON_NODE": "4"},
        {"SLURM_JOB_GPUS": "0,0"},
        {"SLURM_JOB_GPUS": "0"},
        {"SLURM_STEP_GPUS": "0"},
        {"ROCR_VISIBLE_DEVICES": "0"},
        {"SLURM_JOB_NUM_NODES": "2"},
        {"SLURM_MEM_PER_NODE": "1"},
        {"SLURM_MEM_PER_CPU": "1024"},
    ],
)
def test_allocation_rejects_mismatches(overrides):
    env = allocation_env(**overrides)
    assert q.allocation_error(env, "mi210-node") is not None
    with pytest.raises(ValueError):
        q.validate_allocation(env, "mi210-node")


def test_allocation_accepts_derived_rocr_and_rejects_node_mismatch():
    env = allocation_env()
    env.pop("ROCR_VISIBLE_DEVICES")
    record = q.validate_allocation(env, "mi210-node")
    assert record["env"]["ROCR_VISIBLE_DEVICES"] == "0,1"
    assert record["gpu_ids"] == [0, 1]
    assert q.allocation_error(allocation_env(SLURMD_NODENAME="other"), "mi210-node") is not None
    env = allocation_env()
    env.pop("SLURM_JOB_NUM_NODES")
    env.pop("SLURM_NNODES")
    assert q.allocation_error(env, "mi210-node") is not None


def test_memory_entitlement_observation(tmp_path):
    (tmp_path / "proc").mkdir()
    (tmp_path / "proc" / "meminfo").write_text(
        "MemTotal:       1024 kB\nMemFree:         512 kB\nMemAvailable:    768 kB\n",
        encoding="utf-8",
    )
    cgroup = tmp_path / "sys/fs/cgroup"
    cgroup.mkdir(parents=True)
    (cgroup / "memory.max").write_text("max\n", encoding="utf-8")
    (cgroup / "memory.current").write_text("12345\n", encoding="utf-8")
    record = q.collect_memory_entitlement(tmp_path)
    summary = q.validate_memory_entitlement(record)
    assert summary["mem_total_bytes"] == 1024 * 1024
    assert summary["cgroup_limit_bytes"] is None
    assert record["slurm_memory_recorded"] is False
    bad = copy.deepcopy(record)
    bad["slurm_memory_recorded"] = True
    with pytest.raises(ValueError):
        q.validate_memory_entitlement(bad)
    bad = copy.deepcopy(record)
    bad["cgroup"]["usage_bytes"] = -1
    with pytest.raises(ValueError):
        q.validate_memory_entitlement(bad)
    (cgroup / "memory.max").unlink()
    with pytest.raises(ValueError, match="cgroup"):
        q.collect_memory_entitlement(tmp_path)


def test_target_and_dspark_commands_exact():
    target = q.target_command()
    dspark_cmd = q.dspark_command("greedy")
    assert target[target.index("--tensor-parallel-size") + 1] == "2"
    assert dspark_cmd[dspark_cmd.index("--tensor-parallel-size") + 1] == "2"
    assert "--speculative-config" not in target
    spec = json.loads(dspark_cmd[dspark_cmd.index("--speculative-config") + 1])
    assert spec["method"] == "dspark" and spec["draft_sample_method"] == "greedy"
    assert spec["num_speculative_tokens"] == 7 and spec["kv_cache_dtype"] == "bfloat16"
    for command in (target, dspark_cmd):
        assert "--kv-cache-dtype" in command and command[command.index("--kv-cache-dtype") + 1] == "bfloat16"
        compilation = json.loads(command[command.index("--compilation-config") + 1])
        assert compilation["mode"] == 0 and compilation["cudagraph_mode"] == "FULL_DECODE_ONLY"
        assert "--enforce-eager" not in command and "--enable-prefix-caching" not in command
    assert q.parse_server_command(target, "target", "greedy")["tp"] == 2
    assert q.parse_server_command(dspark_cmd, "dspark", "greedy")["speculative"]["method"] == "dspark"
    with pytest.raises(ValueError):
        q.parse_server_command(target, "dspark", "greedy")
    bad = list(dspark_cmd)
    bad[bad.index("--tensor-parallel-size") + 1] = "1"
    with pytest.raises(ValueError):
        q.parse_server_command(bad, "dspark", "greedy")
    bad_spec = list(dspark_cmd)
    index = bad_spec.index("--speculative-config") + 1
    value = json.loads(bad_spec[index])
    value["num_speculative_tokens"] = 6
    bad_spec[index] = json.dumps(value)
    with pytest.raises(ValueError):
        q.parse_server_command(bad_spec, "dspark", "greedy")


def test_server_config_rejects_overrides(tmp_path):
    command = q.target_command()
    env = q.server_env(tmp_path, {"ROCR_VISIBLE_DEVICES": "0,1"})
    record = q.server_config_record(command, "target", "greedy", "/model", env, tmp_path)
    assert record["env"]["VLLM_CDNA2_PROFILE"] == "default"
    for key, bad in (("VLLM_CDNA2_MINI_PROFILE", "256k-chat"), ("VLLM_CDNA2_DSPARK_FUSION", "A")):
        with pytest.raises(ValueError):
            polluted = dict(env, **{key: bad})
            q.server_config_record(command, "target", "greedy", "/model", polluted, tmp_path)
    with pytest.raises(ValueError):
        q.server_config_record(command, "target", "greedy", "/model", env, tmp_path / "other")


def test_joint_receipt_geometry_and_rank_rejection():
    for rank in range(2):
        receipt = q.expected_joint_receipt(rank, "greedy")
        summary = q.validate_joint_receipt(receipt, rank, "greedy")
        assert summary["bound"] == {"full": 8, "local": 40, "draft": 3, "conv": 48}
        assert summary["layout"]["full"] == ["bfloat16", [4, 32, 256]]
        assert summary["layout"]["conv"] == ["bfloat16", [4, 4, 2048]]
        assert summary["page_bytes"] == 65536
    bad = q.expected_joint_receipt(0, "greedy")
    bad["layout"]["conv"][1] = [4, 8, 1024]
    with pytest.raises(ValueError):
        q.validate_joint_receipt(bad, 0, "greedy")
    bad = q.expected_joint_receipt(0, "greedy")
    bad["sampler"] = "probabilistic"
    with pytest.raises(ValueError):
        q.validate_joint_receipt(bad, 0, "greedy")
    bad = q.expected_joint_receipt(0, "greedy")
    bad["bound"]["full"] = 7
    with pytest.raises(ValueError):
        q.validate_joint_receipt(bad, 0, "greedy")


@pytest.mark.parametrize("profile,slots", (("4k", 4), ("256k-shared", 2)))
def test_joint_receipt_profile_slots_and_cross_shape_rejected(profile, slots):
    other_slots = 2 if slots == 4 else 4
    for rank in range(2):
        receipt = q.expected_joint_receipt(rank, "probabilistic", profile=profile)
        assert receipt["logits_shape"] == [slots, 7, 200058]
        summary = q.validate_joint_receipt(receipt, rank, "probabilistic", profile=profile)
        assert summary["rank"] == rank
        assert q.expected_joint_receipt(rank, "probabilistic", slots=slots) == receipt
        greedy = q.expected_joint_receipt(rank, "greedy", profile=profile)
        assert greedy["logits_shape"] is None
        q.validate_joint_receipt(greedy, rank, "greedy", profile=profile)
        q.validate_joint_receipt(greedy, rank, "greedy", slots=slots)
        wrong = q.expected_joint_receipt(rank, "probabilistic", profile=profile)
        wrong["logits_shape"] = [other_slots, 7, 200058]
        with pytest.raises(ValueError):
            q.validate_joint_receipt(wrong, rank, "probabilistic", profile=profile)
        with pytest.raises(ValueError):
            q.validate_joint_receipt(
                q.expected_joint_receipt(rank, "probabilistic", slots=other_slots),
                rank,
                "probabilistic",
                profile=profile,
            )
    with pytest.raises(ValueError):
        q.validate_joint_receipt(
            q.expected_joint_receipt(rank, "probabilistic", profile="4k"),
            rank,
            "probabilistic",
            profile="256k-shared",
        )
    with pytest.raises(ValueError):
        q.expected_joint_receipt(0, "probabilistic", profile="256k-shared", slots=4)
    with pytest.raises(ValueError):
        q.expected_joint_receipt(0, "greedy", slots=3)


def test_cross_profile_joint_shape_rejected_by_reviewer(tmp_path):
    attempt = write_attempt(tmp_path, name="cross-shape")
    mutate_json(
        attempt / "orders/ab/dspark/rank-0/joint.json",
        lambda d: d.__setitem__("logits_shape", [2, 7, 200058]),
    )
    rewrite_manifest(attempt)
    result = q.review_attempt(attempt)
    assert result["status"] == "fail"


def test_failed_cancelled_and_tampered_attempts_reject(tmp_path):
    attempt = write_attempt(tmp_path, name="failed")
    mutation = json.loads((attempt / "identity.json").read_text(encoding="utf-8"))
    mutation["status"] = "failed"
    mutation["failure"] = "ValueError: device fault"
    save(attempt / "identity.json", mutation)
    events = [
        {"event": "start", "gate": q.GATE},
        {"event": "failed", "status": "failed", "failure": "ValueError: device fault"},
    ]
    (attempt / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    rewrite_manifest(attempt)
    result = q.review_attempt(attempt)
    assert result["status"] == "fail" and result["action"] == "reject"

    attempt = write_attempt(tmp_path, name="tampered")
    path = attempt / "orders/ab/target/requests.jsonl"
    data = rows(path)
    data[0]["completion_tokens"] = 63
    save_rows(path, data)
    result = q.review_attempt(attempt)
    assert result["status"] == "fail"
    assert any("Manifest digest mismatch" in failure for failure in result["failures"])
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"

    attempt = write_attempt(tmp_path, name="cancelled")
    events = [
        {"event": "start", "gate": q.GATE},
        {"event": "cancelled", "status": "cancelled"},
    ]
    (attempt / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"


@pytest.mark.parametrize(
    "path,mutator",
    [
        (
            "identity.json",
            lambda d: d["allocation"]["env"].__setitem__("SLURM_JOB_PARTITION", "MI250"),
        ),
        (
            "identity.json",
            lambda d: d["provenance"].__setitem__("head_sha", "not-a-sha"),
        ),
        (
            "identity.json",
            lambda d: d["memory_entitlement"]["meminfo"].__setitem__("MemTotal", 0),
        ),
        (
            "identity.json",
            lambda d: d["runtime"].__setitem__("site_hash", "0" * 64),
        ),
        (
            "identity.json",
            lambda d: d["checkpoint"]["target"].__setitem__("sha256", "0" * 64),
        ),
        (
            "identity.json",
            lambda d: d["devices"][0].__setitem__("name", "AMD Instinct MI250"),
        ),
        (
            "identity.json",
            lambda d: d["device_placements"][1].__setitem__("bdf", BDFS[0]),
        ),
    ],
)
def test_identity_mutations_rejected(tmp_path, path, mutator):
    attempt = write_attempt(tmp_path, name="mutation")
    mutate_json(attempt / path, mutator)
    rewrite_manifest(attempt)
    result = q.review_attempt(attempt)
    assert result["status"] == "fail"


@pytest.mark.parametrize(
    "path,mutator",
    [
        ("orders/ab/target/server-command.json", lambda d: d.__setitem__(2, "/other")),
        ("orders/ab/dspark/server-command.json", lambda d: d.append("--enforce-eager")),
        (
            "orders/ab/dspark/server-config.json",
            lambda d: d["env"].__setitem__("VLLM_CDNA2_DSPARK_FUSION", "A"),
        ),
        ("orders/ab/target/startup.json", lambda d: d.__setitem__("seconds", -1)),
    ],
)
def test_server_evidence_mutations_rejected(tmp_path, path, mutator):
    attempt = write_attempt(tmp_path, name="server")
    mutate_json(attempt / path, mutator)
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"


@pytest.mark.parametrize(
    "path,mutator",
    [
        ("orders/ab/target/worker-1.json", lambda d: d.__setitem__("rank", 0)),
        ("orders/ab/target/worker-0.json", lambda d: d.__setitem__("kv", "int8")),
        ("orders/ab/dspark/worker-1.json", lambda d: d.__setitem__("method", "none")),
        ("orders/ab/dspark/worker-0.json", lambda d: d.__setitem__("rocr", "0")),
    ],
)
def test_worker_mutations_rejected(tmp_path, path, mutator):
    attempt = write_attempt(tmp_path, name="worker")
    mutate_json(attempt / path, mutator)
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"


def test_missing_rank_and_wrong_geometry_rejected(tmp_path):
    attempt = write_attempt(tmp_path, name="missing-rank")
    (attempt / "orders/ab/dspark/rank-1/joint.json").unlink()
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"

    attempt = write_attempt(tmp_path, name="geometry")
    mutate_json(
        attempt / "orders/ba/dspark/rank-0/joint.json",
        lambda d: d["layout"]["conv"].__setitem__(1, [4, 8, 1024]),
    )
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"

    attempt = write_attempt(tmp_path, name="sampler")
    mutate_json(
        attempt / "orders/ab/dspark/rank-1/joint.json",
        lambda d: d.__setitem__("sampler", "probabilistic"),
    )
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"


def test_missing_rank_directory_and_mixed_root_rejected(tmp_path):
    attempt = write_attempt(tmp_path, name="rootmix")
    save(attempt / "orders/ab/dspark/joint.json", {})
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"

    attempt = write_attempt(tmp_path, name="drafttre")
    save(attempt / "orders/ab/target/draft.json", dspark.expected_dispatch())
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"


@pytest.mark.parametrize(
    "path,mutator",
    [
        (
            "orders/ab/dspark/rank-0/draft-calls.jsonl",
            lambda data: data[0].__setitem__("execution", "eager"),
        ),
        (
            "orders/ab/dspark/rank-1/draft-worker.jsonl",
            lambda data: data[0].__setitem__("replays", 2),
        ),
        (
            "orders/ab/dspark/draft-schedule.jsonl",
            lambda data: data[0].__setitem__("preempted", True),
        ),
    ],
)
def test_draft_evidence_mutations_rejected(tmp_path, path, mutator):
    attempt = write_attempt(tmp_path, name="draft")
    full = attempt / path
    data = rows(full)
    mutator(data)
    save_rows(full, data)
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"


def test_draft_joint_mutation_rejected(tmp_path):
    attempt = write_attempt(tmp_path, name="draft-joint")
    mutate_json(
        attempt / "orders/ab/dspark/rank-0/joint.json",
        lambda d: d.__setitem__("bound", dict(full=7, local=40, draft=3, conv=48)),
    )
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"


def test_draft_summary_tamper_rejected(tmp_path):
    attempt = write_attempt(tmp_path, name="draft-summary")
    mutate_json(
        attempt / "orders/ab/dspark/draft-evidence.json", lambda d: d["scheduler"].__setitem__("verified", 0)
    )
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"


def test_request_and_matched_input_mutations_rejected(tmp_path):
    for field, value in (
        ("status", "failed"),
        ("finish_reason", "stop"),
        ("completion_tokens", 10),
        ("prompt_sha256", "0" * 64),
    ):
        attempt = write_attempt(tmp_path, name=f"req-{field}")
        path = attempt / "orders/ab/dspark/requests.jsonl"
        data = rows(path)
        data[0][field] = value
        save_rows(path, data)
        rewrite_manifest(attempt)
        assert q.review_attempt(attempt)["status"] == "fail"

    attempt = write_attempt(tmp_path, name="matched")
    path = attempt / "orders/ab/dspark/requests.jsonl"
    data = rows(path)
    data[3]["output_sha256"] = "0" * 64
    save_rows(path, data)
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"


@pytest.mark.parametrize(
    "key",
    ["prompt_token_ids", "output_token_ids", "input_ids", "token_ids", "generated_ids"],
)
def test_token_array_leak_rejected_even_with_manifest(tmp_path, key):
    attempt = write_attempt(tmp_path, name="leak")
    path = attempt / "orders/ab/dspark/requests.jsonl"
    data = rows(path)
    data[0][key] = [1, 2, 3]
    save_rows(path, data)
    rewrite_manifest(attempt)
    result = q.review_attempt(attempt)
    assert result["status"] == "fail"
    assert any("Forbidden" in failure for failure in result["failures"])


def test_rollback_failures_reject(tmp_path):
    attempt = write_attempt(tmp_path, name="rollback-missing")
    for path in sorted((attempt / "rollback").rglob("*"), reverse=True):
        if path.is_file():
            path.unlink()
        elif path.is_dir():
            path.rmdir()
    (attempt / "rollback").rmdir()
    rewrite_manifest(attempt)
    result = q.review_attempt(attempt)
    assert result["status"] == "fail"
    assert any("rollback" in failure.lower() for failure in result["failures"])

    attempt = write_attempt(tmp_path, name="rollback-mismatch")
    mutate_json(
        attempt / "rollback/rollback.json",
        lambda d: d.__setitem__("matched", False),
    )
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"


def test_target_graph_replay_counts_accept_concurrent_overlap(tmp_path):
    plan = q.request_plan("greedy")
    assert q.target_graph_needs(plan) == {"1": 1, "2": 1}
    attempt = write_attempt(tmp_path, name="target-overlap")
    log = "| 1 | 1 | 0 | FULL | 97 |\n| 2 | 2 | 0 | FULL | 60 |\n"
    for order in ("ab", "ba"):
        arm_dir = attempt / "orders" / order / "target"
        (arm_dir / "logs" / "server.log").write_text(log, encoding="utf-8")
        graphs = q.build_graph_summary(arm_dir, "target", plan)
        assert graphs["full_counts"] == {"1": 97, "2": 60}
        assert graphs["needed"] == {"1": 1, "2": 1}
        assert graphs["observed"] is True
        save(arm_dir / "graphs.json", graphs)
    rewrite_manifest(attempt)
    result = q.review_attempt(attempt)
    assert result["status"] == "pass", result["failures"]
    for order in ("ab", "ba"):
        saved = read(attempt / "orders" / order / "target" / "graphs.json")
        assert saved["full_counts"] == {"1": 97, "2": 60}
        assert saved["needed"] == {"1": 1, "2": 1}


def test_target_graph_replay_missing_or_zero_width_fails_closed(tmp_path):
    plan = q.request_plan("greedy")
    cases = (
        ("missing-width-2", "| 1 | 1 | 0 | FULL | 97 |\n"),
        (
            "zero-width-2",
            "| 1 | 1 | 0 | FULL | 97 |\n| 2 | 2 | 0 | FULL | 0 |\n",
        ),
        ("missing-width-1", "| 2 | 2 | 0 | FULL | 60 |\n"),
    )
    for name, log in cases:
        arm_dir = tmp_path / name
        (arm_dir / "logs").mkdir(parents=True)
        (arm_dir / "logs" / "server.log").write_text(log, encoding="utf-8")
        graphs = q.build_graph_summary(arm_dir, "target", plan)
        assert graphs["observed"] is False
        with pytest.raises(ValueError, match="Missing target FULL replay counts"):
            q.validate_graphs(arm_dir, "target", plan, graphs)

    attempt = write_attempt(tmp_path, name="target-zero-integration")
    arm_dir = attempt / "orders" / "ab" / "target"
    (arm_dir / "logs" / "server.log").write_text(
        "| 1 | 1 | 0 | FULL | 97 |\n| 2 | 2 | 0 | FULL | 0 |\n",
        encoding="utf-8",
    )
    save(arm_dir / "graphs.json", q.build_graph_summary(arm_dir, "target", plan))
    rewrite_manifest(attempt)
    result = q.review_attempt(attempt)
    assert result["status"] == "fail"
    assert any("Missing target FULL replay counts" in failure for failure in result["failures"])


def test_target_tampered_graphs_rejected(tmp_path):
    attempt = write_attempt(tmp_path, name="target-graphs-tamper")
    mutate_json(
        attempt / "orders" / "ab" / "target" / "graphs.json",
        lambda d: d.__setitem__("full_counts", {"1": 97, "2": 60}),
    )
    rewrite_manifest(attempt)
    result = q.review_attempt(attempt)
    assert result["status"] == "fail"
    assert any("Graph replay evidence mismatch" in failure for failure in result["failures"])


def test_dspark_draft_graph_requirement_remains_strict(tmp_path):
    plan = q.request_plan("greedy")
    attempt = write_attempt(tmp_path, name="dspark-graph-strict")
    dspark_dir = attempt / "orders" / "ab" / "dspark"
    assert q.draft_graph_needs(dspark_dir) == {"8": 2, "16": 1}
    (dspark_dir / "logs" / "server.log").write_text(
        "| 8 | 8 | 0 | FULL | 1 |\n| 16 | 16 | 0 | FULL | 1 |\n",
        encoding="utf-8",
    )
    graphs = q.build_graph_summary(dspark_dir, "dspark", plan)
    assert graphs["needed"] == {"8": 2, "16": 1}
    assert graphs["full_counts"] == {"8": 1, "16": 1}
    assert graphs["observed"] is False
    save(dspark_dir / "graphs.json", graphs)
    rewrite_manifest(attempt)
    result = q.review_attempt(attempt)
    assert result["status"] == "fail"
    assert any("Missing dspark FULL replay counts" in failure for failure in result["failures"])


def test_graph_and_memory_fail_closed(tmp_path):
    attempt = write_attempt(tmp_path, name="graphs")
    (attempt / "orders/ab/dspark/logs/server.log").write_text(
        "| 16 | 16 | 0 | FULL | 10 |\n", encoding="utf-8"
    )
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"

    attempt = write_attempt(tmp_path, name="memory-partial")
    sample = {
        "time": 1.0,
        "hbm_devices": [{"bus": BDFS[0], "used_bytes": 1234}],
    }
    (attempt / "orders/ab/target/hbm.jsonl").write_text(json.dumps(sample) + "\n", encoding="utf-8")
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"

    attempt = write_attempt(tmp_path, name="memory-unavailable")
    for arm in ("target", "dspark"):
        path = attempt / "orders/ab" / arm
        (path / "hbm.jsonl").unlink()
        save(
            path / "memory.json",
            {
                "schema_version": 1,
                "available": False,
                "reason": q.MEMORY_UNAVAILABLE_REASON,
                "ranks": {},
                "missing": [0, 1],
                "unmapped_buses": [],
            },
        )
    rewrite_manifest(attempt)
    result = q.review_attempt(attempt)
    assert result["status"] == "pass", result["failures"]
    assert any("HBM mapping unavailable" in warning for warning in result["warnings"])

    attempt = write_attempt(tmp_path, name="memory-fabricated")
    save(
        attempt / "orders/ab/target/memory.json",
        {
            "schema_version": 1,
            "available": False,
            "reason": q.MEMORY_UNAVAILABLE_REASON,
            "ranks": {},
            "missing": [0, 1],
            "unmapped_buses": [],
        },
    )
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"


@pytest.mark.parametrize(
    "arm,case,field,value,expected",
    [
        ("dspark", "c1", "decode_tps", 49.0, False),
        ("dspark", "c1", "decode_tps", 51.0, True),
        ("target", "c1", "decode_tps", 60.0, True),
        ("dspark", "c2", "span", 1.7, False),
    ],
)
def test_performance_threshold_boundaries(tmp_path, arm, case, field, value, expected):
    attempt = write_attempt(tmp_path, name=f"perf-{arm}-{case}-{value}")
    path = attempt / "orders/ab" / arm / "requests.jsonl"
    data = rows(path)
    for row in data:
        if (case == "c1" and row["case"] == "c1") or (case == "c2" and row["cohort"] == "c2"):
            timings = row["timings"]
            if case == "c1" and field == "decode_tps":
                last = timings["first"] + 63 / value
                timings["last"] = last
                timings["end"] = max(timings["end"], last + 0.01)
                timings["decode_s"] = last - timings["first"]
                timings["decode_tps"] = value
                timings["elapsed_s"] = timings["end"] - timings["start"]
            elif case == "c2" and field == "span":
                timings["end"] = timings["start"] + value
                timings["elapsed_s"] = timings["end"] - timings["start"]
            break
    save_rows(path, data)
    timing = q.build_timing_summary(data)
    save(attempt / "orders/ab" / arm / "timing.json", timing)
    summary = q.compare_arm_timings(
        read(attempt / "orders/ab/target/timing.json"),
        read(attempt / "orders/ab/dspark/timing.json"),
    )
    save(attempt / "orders/ab/summary.json", summary)
    rewrite_manifest(attempt)
    result = q.review_attempt(attempt)
    if expected:
        # Only the forced passing DSpark C1 override may pass if threshold crosses 1.3x.
        assert result["status"] == ("pass" if summary["all_passed"] else "fail")
    else:
        assert result["status"] == "fail"


def test_order_summary_and_timing_tamper_rejected(tmp_path):
    attempt = write_attempt(tmp_path, name="summary")
    mutate_json(
        attempt / "orders/ab/summary.json", lambda d: d["criteria"].__setitem__("speedup_c1_gt_1_3", False)
    )
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"

    attempt = write_attempt(tmp_path, name="timing")
    mutate_json(attempt / "orders/ab/target/timing.json", lambda d: d["c1"].__setitem__("decode_tps", 999.0))
    rewrite_manifest(attempt)
    assert q.review_attempt(attempt)["status"] == "fail"


def test_cli_review_compare_help_import_light_and_deterministic(tmp_path):
    attempt = write_attempt(tmp_path, name="cli")
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT}"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    help_result = subprocess.run(
        [sys.executable, "-m", "scripts.mini_mi210_tp2", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0
    assert "review" in help_result.stdout and "compare" in help_result.stdout
    review = subprocess.run(
        [sys.executable, "-m", "scripts.mini_mi210_tp2", "review", "--attempt", str(attempt)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert review.returncode == 0, review.stderr
    first = (attempt / "review.json").read_text(encoding="utf-8")
    assert json.loads(first)["status"] == "pass"
    second = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.mini_mi210_tp2",
            "compare",
            "--attempt",
            str(attempt),
            "--output",
            str(tmp_path / "comparison.json"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert second.returncode == 0, second.stderr
    assert json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))["command"] == "compare"
    # Deterministic review output after removing the generated review file.
    (attempt / "review.json").unlink()
    third = subprocess.run(
        [sys.executable, "-m", "scripts.mini_mi210_tp2", "review", "--attempt", str(attempt)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert third.returncode == 0
    assert (attempt / "review.json").read_text(encoding="utf-8") == first
    import_result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import scripts.mini_mi210_tp2; "
            "assert not any(m in sys.modules for m in ('torch','vllm','transformers'))",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert import_result.returncode == 0, import_result.stderr


def test_tp1_plan_allocation_and_teacher_gap_contract():
    plan = q.tp1_regression_plan()
    assert plan["tp"] == 1 and plan["teacher_gap_limit"] == 0.02
    assert plan["teacher_prompt_tokens"] == list(range(2, 130))
    assert "4k_greedy_single_vs_batch_parity" in plan["checks"]
    assert q.tp1_allocation_error(tp1_allocation_env(), "mi210-node") is None
    for change in (
        {"SLURM_JOB_PARTITION": "MI250"},
        {"SLURM_GPUS_ON_NODE": "2"},
        {"SLURM_JOB_GPUS": "0,1"},
        {"SLURM_JOB_NUM_NODES": "2"},
        {"SLURM_MEM_PER_NODE": "1"},
        {"SLURM_JOB_GPUS": "0,0"},
    ):
        assert q.tp1_allocation_error(tp1_allocation_env(**change), "mi210-node") is not None
    checks = [
        {
            "position": index,
            "token": 42,
            "teacher_top": 42,
            "teacher_logprob": -0.1,
            "decode_logprob": -0.1 - gap,
            "difference": gap,
            "passed": gap < 0.02,
        }
        for index in range(1, 17)
        for gap in (0.019 if index == 1 else 0.0,)
    ]
    record = {
        "schema_version": 1,
        "prompt_tokens": 128,
        "prompt_sha256": digest("p"),
        "ids_sha256": digest("o"),
        "logprobs_sha256": digest("l"),
        "stream_status": "pass",
        "stream_output_sha256": digest("o"),
        "stream_match": True,
        "max_difference": max(item["difference"] for item in checks),
        "checks": checks,
    }
    summary = q.validate_teacher_record(record)
    assert summary["max_difference"] == 0.019 and summary["checks"] == 16
    for bad_gap in (0.02, float("nan")):
        bad = copy.deepcopy(record)
        bad["checks"][0].update(
            decode_logprob=-0.1 - bad_gap,
            difference=bad_gap,
            passed=bool(bad_gap < 0.02),
        )
        bad["max_difference"] = max(item["difference"] for item in bad["checks"])
        with pytest.raises(ValueError):
            q.validate_teacher_record(bad)
    bad = copy.deepcopy(record)
    bad["checks"][1]["teacher_top"] = 7
    with pytest.raises(ValueError):
        q.validate_teacher_record(bad)


def test_tp1_parity_and_review_contract(tmp_path):
    attempt = write_attempt(tmp_path, name="not-tp1")
    # Build a small synthetic TP1 evidence directory with the same identity/runtime pins.
    evidence = tmp_path / "tp1"
    evidence.mkdir()
    env = tp1_allocation_env()
    allocation = q.validate_tp1_allocation(env, "mi210-node")
    identity = {
        "schema_version": 1,
        "gate": q.TP1_GATE,
        "kind": "tp1-regression",
        "tp": 1,
        "position": 0,
        "model": "/model",
        "status": "complete",
        "failure": None,
        "allocation": allocation,
        "memory_entitlement": memory_entitlement(),
        "runtime": runtime_record(),
        "checkpoint": checkpoint_record(),
        "devices": [
            {
                "index": 0,
                "arch": "gfx90a",
                "name": "AMD Instinct MI210",
                "bytes": DEVICE_BYTES,
                "supported": True,
            }
        ],
    }
    save(evidence / "identity.json", identity)
    events = [
        {"event": "start", "gate": q.TP1_GATE},
        {"event": "complete", "status": "complete"},
    ]
    (evidence / "events.jsonl").write_text(
        "".join(json.dumps(event) + "\n" for event in events), encoding="utf-8"
    )
    checks = [
        {
            "position": index,
            "token": 42,
            "teacher_top": 42,
            "teacher_logprob": -0.1,
            "decode_logprob": -0.11,
            "difference": 0.01,
            "passed": True,
        }
        for index in range(1, 17)
    ]
    teacher = {
        "schema_version": 1,
        "prompt_tokens": 128,
        "prompt_sha256": digest("p"),
        "ids_sha256": digest("o"),
        "logprobs_sha256": digest("l"),
        "stream_status": "pass",
        "stream_output_sha256": digest("o"),
        "stream_match": True,
        "max_difference": 0.01,
        "checks": checks,
    }
    save(evidence / "teacher.json", teacher)
    plan = q.tp1_regression_plan()
    cases = []
    for spec in plan["greedy_parity_prompts"]:
        digest_value = digest(str(spec["token"]))
        cases.append(
            {
                "length": spec["length"],
                "token": spec["token"],
                "prompt_sha256": digest("prompt-" + str(spec["token"])),
                "single_sha256": digest_value,
                "matches": [
                    {
                        "order": [151, 152, 153],
                        "single_sha256": digest_value,
                        "observed_sha256": digest_value,
                        "matched": True,
                    },
                    {
                        "order": [153, 152, 151],
                        "single_sha256": digest_value,
                        "observed_sha256": digest_value,
                        "matched": True,
                    },
                ],
            }
        )
    save(evidence / "parity.json", {"schema_version": 1, "cap": 8, "cases": cases})
    save(
        evidence / "tp1-summary.json",
        {
            "schema_version": 1,
            "status": "complete",
            "teacher_gap_limit": 0.02,
            "max_difference": 0.01,
            "teacher_checks": 16,
            "parity_cases": 3,
            "parity_matched": True,
        },
    )
    q.write_manifest(evidence, q.TP1_GATE)
    result = q.review_tp1_regression(evidence)
    assert result["status"] == "pass", result["failures"]
    assert result["action"] == "tp1-regression-pass"
    mutate_json(evidence / "parity.json", lambda d: d["cases"][0]["matches"][0].__setitem__("matched", False))
    q.write_manifest(evidence, q.TP1_GATE)
    result = q.review_tp1_regression(evidence)
    assert result["status"] == "fail"
    assert any("parity" in failure.lower() for failure in result["failures"])
    assert q.review_tp1_regression(attempt)["status"] == "fail"


def test_wrapper_static_contract():
    assert SCRIPT.is_file()
    assert (SCRIPT.stat().st_mode & 0o111) != 0
    text = SCRIPT.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "bash scripts/mini-mi210-tp2.sh" in text
    assert "mini_mi210_tp2 review" in text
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
    outer_tmpdir = 'export TMPDIR="$scratch" APPTAINER_TMPDIR="$scratch"'
    assert outer_tmpdir in text
    assert text.index(outer_tmpdir) < text.index("export HOME=/tmp TMPDIR=/tmp APPTAINER_TMPDIR=/tmp")
    heredoc_lines = [line for line in text.splitlines() if "<<'INNER'" in line]
    assert len(heredoc_lines) == 1
    assert '| tee -a "$log"' in heredoc_lines[0]
    assert "apptainer exec" in heredoc_lines[0]
    check = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert check.returncode == 0, check.stderr
    proc = subprocess.run(
        ["bash", str(SCRIPT), "greedy", "ab"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 2


def test_run_qualification_fails_closed_on_bad_allocation(tmp_path, monkeypatch):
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
    rc = q.run_qualification("greedy", "ab", "/model", out)
    assert rc == 1
    identity = read(out / "identity.json")
    assert identity["status"] == "failed" and identity["failure"]
    events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
    assert events[0]["event"] == "start" and events[-1]["event"] == "failed"
    q.validate_manifest(out)
    result = q.review_attempt(out)
    assert result["status"] == "fail" and result["action"] == "reject"


def test_run_qualification_monkeypatched_pipeline(tmp_path, monkeypatch):
    import shutil
    import socket
    import types

    seed = write_attempt(tmp_path, name="seed", orders=("ab",))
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
    monkeypatch.setattr(socket, "gethostname", lambda: "mi210-node")
    monkeypatch.setitem(sys.modules, "torch", types.SimpleNamespace())
    monkeypatch.setattr(q, "collect_memory_entitlement", lambda: identity["memory_entitlement"])
    monkeypatch.setattr(q, "collect_host_metadata", lambda: {})
    monkeypatch.setattr(q, "collect_runtime_identity", lambda torch, host: identity["runtime"])
    monkeypatch.setattr(q, "verify_checkpoint", lambda model: identity["checkpoint"])
    monkeypatch.setattr(q, "collect_devices", lambda torch: identity["devices"])
    monkeypatch.setattr(
        q, "collect_device_placements", lambda torch, allocation, devices: identity["device_placements"]
    )

    def copy_order(order_dir, order, sampler, model, identity_summary):
        shutil.copytree(seed / "orders" / order, order_dir)
        for arm in q.ORDERS[order]:
            config_path = order_dir / arm / "server-config.json"
            config = read(config_path)
            config["env"]["VLLM_CDNA2_EVIDENCE_DIR"] = str((order_dir / arm).resolve())
            save(config_path, config)
        return read(order_dir / "summary.json")

    def copy_rollback(rollback_dir, sampler, model, identity_summary, reference):
        shutil.copytree(seed / "rollback", rollback_dir)
        config_path = rollback_dir / "server-config.json"
        config = read(config_path)
        config["env"]["VLLM_CDNA2_EVIDENCE_DIR"] = str(rollback_dir.resolve())
        save(config_path, config)

    monkeypatch.setattr(q, "run_order", copy_order)
    monkeypatch.setattr(q, "run_rollback", copy_rollback)
    out = tmp_path / "run"
    rc = q.run_qualification("greedy", "ab", "/model", out)
    assert rc == 0
    assert read(out / "identity.json")["status"] == "complete"
    result = q.review_attempt(out)
    # One order is still rejected for the final two-order qualification claim.
    assert result["status"] == "fail"
    assert any("Missing launch order" in failure for failure in result["failures"])


def test_run_tp1_regression_fails_closed_without_allocation(tmp_path, monkeypatch):
    for key in ("SLURM_JOB_ID", "SLURM_JOB_PARTITION", "SLURM_GPUS_ON_NODE", "SLURM_JOB_GPUS"):
        monkeypatch.delenv(key, raising=False)
    out = tmp_path / "tp1"
    rc = q.run_tp1_regression(Path("/model"), out)
    assert rc == 1
    assert read(out / "identity.json")["status"] == "failed"
    q.validate_manifest(out, q.TP1_GATE)
    assert q.review_tp1_regression(out)["status"] == "fail"


def test_request_validation_core_caller_uses_served_model_name():
    import ast

    tree = ast.parse((ROOT / "scripts" / "mini_mi210_tp2.py").read_text(encoding="utf-8"))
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
    for case in q.request_validation_cases():
        _, _, body = q.request_validation_body(case["case"], model="/model")
        assert body["model"] == q.mini_long.MODEL_NAME == q.serve.MODEL
    record = request_validation_record()
    assert record["request_model"] == q.mini_long.MODEL_NAME


def test_request_validation_gate_required_for_probabilistic_only(tmp_path):
    attempt = write_attempt(tmp_path, name="validation", sampler="probabilistic")
    assert q.review_attempt(attempt, sampler="probabilistic")["status"] == "pass"
    (attempt / "request-validation.json").unlink()
    rewrite_manifest(attempt)
    result = q.review_attempt(attempt, sampler="probabilistic")
    assert result["status"] == "fail"
    assert any("request-validation" in failure for failure in result["failures"])
    greedy = write_attempt(tmp_path, name="greedy-validation", sampler="greedy")
    assert not (greedy / "request-validation.json").exists()
    assert q.review_attempt(greedy, sampler="greedy")["status"] == "pass"
    for mutator in (
        lambda d: d["cases"][0].__setitem__("http_status", 200),
        lambda d: d["cases"][0].__setitem__("http_status", 404),
        lambda d: d["cases"][0].__setitem__("completion_token_events", 1),
        lambda d: d["cases"][0].__setitem__("error_category", "http-rejected"),
        lambda d: d["cases"][0].__setitem__("error_category", "top_p"),
        lambda d: d["cases"].pop(),
        lambda d: d.__setitem__("profile", "256k-shared"),
        lambda d: d.__setitem__("sampler", "greedy"),
        lambda d: d.__setitem__("request_model", "/model"),
    ):
        attempt = write_attempt(tmp_path, name=f"mutation-{abs(hash(str(mutator)))}", sampler="probabilistic")
        mutate_json(attempt / "request-validation.json", mutator)
        rewrite_manifest(attempt)
        assert q.review_attempt(attempt, sampler="probabilistic")["status"] == "fail"
