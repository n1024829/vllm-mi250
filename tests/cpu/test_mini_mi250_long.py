"""Offline Phase 2 MI250 long-context runner/review and wrapper contracts."""

import copy
import io
import itertools
import json
import subprocess
import sys
import urllib.error
from pathlib import Path

import pytest

from scripts import mini_mi250 as inv
from scripts import mini_mi250_long as lr
from tests.cpu.test_mini_mi250 import (
    _subprocess_env,
    bdf,
    build_worker_rank,
    checkpoint_record,
    proposal_provenance,
    runtime_record,
    tp_allocation_env,
    tp_devices,
)
from vllm_cdna2.io import digest, rows, save, save_rows
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2_mini import dspark_observe as obs
from vllm_cdna2.models.inkling2_mini import mini_long, mini_profiles

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "mini-mi250-long.sh"
PROFILE_CASES = (
    ("256k-shared", "greedy", 2),
    ("256k-shared", "probabilistic", 4),
    ("512k-shared", "greedy", 8),
    ("1m-shared", "greedy", 2),
    ("1m-shared", "probabilistic", 8),
    ("256k-chat", "probabilistic", 2),
    ("512k-chat", "probabilistic", 4),
    ("1m-chat", "probabilistic", 8),
)


def _request_row(entry, *, temperature, **overrides):
    values = dict(
        start=10.0,
        first=11.0,
        last=12.0,
        end=12.5,
        output_tokens=entry["cap"],
        finish_reason="length",
        status="complete",
        cached_tokens=None,
        error=None,
        http_status=200,
    )
    values.update(overrides)
    base = lr.request_summary(
        entry["recipe"],
        cap=entry["cap"],
        start=values["start"],
        first=values["first"],
        last=values["last"],
        end=values["end"],
        output_tokens=values["output_tokens"],
        finish_reason=values["finish_reason"],
        status=values["status"],
    )
    base.update(
        case=entry["case"],
        role=entry["role"],
        phase=entry["phase"],
        cached_tokens=values["cached_tokens"],
        expected_cached_tokens=entry["expected_cached_tokens"],
        draft_replay_boundary=entry["draft_replay_boundary"],
        error=values["error"],
        http_status=values["http_status"],
        temperature=temperature,
        seed=lr.SEED,
        ignore_eos=True,
        stream=True,
    )
    return base


def _request_records(
    profile, sampler, tp, *, producer_ttft=None, reader_cached=None, negative_accepted=False
):
    entries = lr.plan_entries(profile, tp)
    temperature = 0 if sampler == "greedy" else 1.0
    ttft = 10.0 if producer_ttft is None else producer_ttft
    records = []
    for entry in entries:
        if entry["role"] == "producer":
            records.append(
                _request_row(
                    entry,
                    temperature=temperature,
                    start=10.0,
                    first=10.0 + ttft,
                    last=11.0 + ttft,
                    end=11.5 + ttft,
                    cached_tokens=0,
                )
            )
        elif entry["role"] == "reader":
            expected_cached = lr.expected_reader_cached(profile, tp)
            records.append(
                _request_row(
                    entry,
                    temperature=temperature,
                    start=20.0,
                    first=20.1,
                    last=21.1,
                    end=21.6,
                    cached_tokens=(expected_cached if reader_cached is None else reader_cached),
                )
            )
        elif negative_accepted:
            records.append(
                _request_row(
                    entry,
                    temperature=temperature,
                    start=30.0,
                    first=30.0,
                    last=30.0,
                    end=30.2,
                    output_tokens=0,
                    finish_reason=None,
                    status="failed",
                    error="Over-limit request was accepted (HTTP 200)",
                    http_status=200,
                )
            )
        else:
            records.append(
                _request_row(
                    entry,
                    temperature=temperature,
                    start=30.0,
                    first=30.0,
                    last=30.0,
                    end=30.2,
                    output_tokens=0,
                    finish_reason=None,
                    status="rejected",
                    error="HTTP 400: prompt length exceeds profile position limit",
                    http_status=400,
                )
            )
    return records


def build_long_evidence(
    evidence,
    profile_name="256k-shared",
    sampler="greedy",
    tp=2,
    *,
    producer_ttft=None,
    reader_cached=None,
    negative_accepted=False,
    memory_available=True,
    model="/model",
):
    evidence = Path(evidence)
    evidence.mkdir(parents=True, exist_ok=True)
    profile = mini_profiles.profile(profile_name)
    gate = f"tp{tp}"
    alloc_env = tp_allocation_env(tp)
    provenance = inv.validate_provenance(proposal_provenance())
    runtime_rec = runtime_record()
    allocation = inv.validate_allocation(alloc_env, "electra018", gate=gate)
    devices = tp_devices(tp)
    checkpoint = copy.deepcopy(checkpoint_record())
    checkpoint["path"] = model
    identity = {
        "schema_version": 1,
        "gate": gate,
        "kind": "long",
        "profile": profile_name,
        "sampler": sampler,
        "tp": tp,
        "model": model,
        "status": "complete",
        "failure": None,
        "allocation": allocation,
        "provenance": provenance,
        "runtime": runtime_rec,
        "checkpoint": checkpoint,
        "devices": devices,
    }
    save(evidence / "identity.json", identity)
    events = [
        {"event": "start", "gate": gate, "profile": profile_name, "sampler": sampler, "tp": tp},
        {"event": "progress", "gate": gate, "stage": "allocation"},
        {"event": "progress", "gate": gate, "stage": "requests"},
        {"event": "complete", "status": "complete"},
    ]
    (evidence / "events.jsonl").write_text(
        "".join(json.dumps(event, sort_keys=True) + "\n" for event in events),
        encoding="utf-8",
    )

    worker_dir = evidence / "worker"
    worker_dir.mkdir()
    for rank in range(tp):
        build_worker_rank(worker_dir, gate, tp, rank, alloc_env, devices, provenance, runtime_rec)
    worker_summary = inv.validate_worker_phase(worker_dir, gate)

    port = 23456
    command = mini_long.serve_command(profile_name, tp, sampler, port, model=model)
    save(evidence / "server-command.json", command)
    env = mini_long.serve_env(profile_name, evidence_dir=evidence.resolve())
    config = mini_long.server_config_record(profile_name, tp, sampler, port, model=model, env=env)
    save(evidence / "server-config.json", config)
    save(evidence / "startup.json", {"seconds": 12.5})

    formats = list(inv.expected_mini_formats())
    visits = inv.expected_mini_visits()
    rocr = alloc_env["ROCR_VISIBLE_DEVICES"]
    for rank in range(tp):
        save(
            evidence / f"worker-{rank}.json",
            {
                "rank": rank,
                "method": "dspark",
                "model": "vllm_cdna2.models.inkling2_mini.mini",
                "experts": "vllm_cdna2.models.inkling2.backend.moe",
                "loop_passes": 3,
                "visits": visits,
                "formats": formats,
                "activation": "nvfp4/mxfp8",
                "kv": "bfloat16",
                "vllm": runtime_rec["check_version"],
                "site_sha256": runtime_rec["site_hash"],
                "mini_fusion": None,
                "fusion_enabled": False,
                "device_name": devices[rank]["name"],
                "rocr": rocr,
            },
        )
        rank_dir = evidence / f"rank-{rank}"
        rank_dir.mkdir()
        save(rank_dir / "draft.json", dspark.expected_dispatch())
        save(rank_dir / "joint.json", inv.expected_joint_receipt(tp, rank, sampler))

    start_id = "start-id"
    obs.arm_native(evidence, start_id)
    phases = lr.planned_phases(profile)
    inv._mark_phase(evidence, start_id, phases[-1])
    expected_prompt = {"measured-0": profile.input_tokens + profile.suffix_tokens}
    if lr.is_shared_profile(profile):
        expected_prompt["measured-1"] = profile.input_tokens + mini_long.READER_SUFFIX_TOKENS
    schedule = []
    calls = []
    workers = []
    for index, phase in enumerate(phases):
        owner = digest(f"{phase}-owner-0")
        prompt_tokens = expected_prompt[phase]
        schedule.extend(
            [
                {
                    "start_sha256": digest(start_id),
                    "seq": index,
                    "phase": phase,
                    "returned": False,
                    "preempted": False,
                    "configured_steps": 7,
                    "skip_drafts": False,
                    "slots": [
                        {
                            "owner_sha256": owner,
                            "admitted": True,
                            "prompt_tokens": prompt_tokens,
                            "max_tokens": lr.CAP_LENGTH,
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
                    ],
                },
                {
                    "start_sha256": digest(start_id),
                    "seq": index,
                    "phase": phase,
                    "returned": True,
                    "slots": [
                        {
                            "owner_sha256": owner,
                            "retired": False,
                            "sampled": 3,
                            "proposed": 7,
                            "verified": 7,
                            "computed": 3,
                            "output_tokens": 3,
                            "finish": None,
                        }
                    ],
                },
            ]
        )
        calls.append(
            {
                "start_id": start_id,
                "seq": index,
                "phase": phase,
                "speculator": "MiniDSparkSpeculator",
                "query_width": 8,
                "requested_steps": 7,
                "num_reqs": 1,
                "scheduled": [8],
                "is_prefilling": [False],
                "has_prefill": False,
                "draft_tokens": 7,
                "width": 8,
                "padded": 8,
                "decode_graph_eligible": True,
                "execution": "decode-graph",
            }
        )
        workers.append(
            {
                "start_sha256": digest(start_id),
                "seq": index,
                "phase": phase,
                "execution": "decode-graph",
                "requested_steps": 7,
                "replays": 1,
                "graph_reqs": 1,
                "generations": 0,
                "storage": [],
                "slots": [
                    {
                        "owner_sha256": owner,
                        "slot": 0,
                        "width": 8,
                        "incoming": 7,
                        "computed": 0,
                        "prompt_tokens": prompt_tokens,
                    }
                ],
            }
        )
    save_rows(evidence / "draft-schedule.jsonl", schedule)
    for rank in range(tp):
        rank_dir = evidence / f"rank-{rank}"
        save_rows(rank_dir / "draft-calls.jsonl", calls)
        save_rows(rank_dir / "draft-worker.jsonl", workers)
        save(
            rank_dir / "draft-execution.json",
            {"speculator": "MiniDSparkSpeculator", "modes": ["decode-graph"], "width": 8},
        )

    records = _request_records(
        profile,
        sampler,
        tp,
        producer_ttft=producer_ttft,
        reader_cached=reader_cached,
        negative_accepted=negative_accepted,
    )
    save_rows(evidence / "requests.jsonl", records)
    save(evidence / "completion-gate.json", lr.completion_summary(records, profile, sampler, tp))
    save(evidence / "draft-evidence.json", lr.analyze_long_draft_evidence(evidence, profile, tp))

    logs = evidence / "logs"
    logs.mkdir()
    (logs / "server.log").write_text(
        f"| 8 | 8 | 0 | FULL | {len(phases)} |\n| 32 | 32 | 0 | FULL | 2 |\n",
        encoding="utf-8",
    )
    save(evidence / "graphs.json", inv.build_graph_summary(evidence, tp))
    if memory_available:
        samples = [
            {
                "time": float(value),
                "hbm_devices": [{"bus": bdf(rank), "used_bytes": value + rank} for rank in range(tp)],
            }
            for value in (1000, 2000)
        ]
        save_rows(evidence / "hbm.jsonl", samples)
    save(evidence / "memory.json", inv.build_memory_record(evidence, worker_summary))
    inv._write_manifest(evidence, gate)
    return evidence


def rewrite_manifest(evidence, tp=2):
    inv._write_manifest(evidence, f"tp{tp}")


def mutate_json(path, mutator):
    data = json.loads(path.read_text(encoding="utf-8"))
    mutator(data)
    save(path, data)


def mutate_rows(path, mutator):
    data = rows(path)
    mutator(data)
    save_rows(path, data)


def make_attempt(tmp_path, wrapper=False, **kwargs):
    root = tmp_path / "attempt"
    root.mkdir(parents=True)
    if wrapper:
        (root / "scratch").mkdir()
        (root / "run.log").write_text("long run\n", encoding="utf-8")
        (root / "scratch" / "site.txt").write_text("scratch\n", encoding="utf-8")
        evidence = build_long_evidence(root / "evidence", **kwargs)
        return root, evidence
    evidence = build_long_evidence(root, **kwargs)
    return evidence, evidence


@pytest.mark.parametrize("profile_name,sampler,tp", PROFILE_CASES)
def test_review_accepts_valid_long_attempt(tmp_path, profile_name, sampler, tp):
    evidence, _ = make_attempt(tmp_path, profile_name=profile_name, sampler=sampler, tp=tp)
    result = lr.review_attempt(evidence, profile_name, sampler, tp)
    assert result["status"] == "pass", result["failures"]
    assert result["action"] == f"long-{profile_name}-qualified"
    assert result["failures"] == []
    assert result["gate"] == "long"
    assert result["profile"] == profile_name
    assert result["sampler"] == sampler
    assert result["tp"] == tp
    summary = result["summary"]
    profile = mini_profiles.profile(profile_name)
    assert summary["profile"] == profile_name
    assert summary["completion"]["status"] == "pass"
    assert summary["draft"]["preemption_observed"] is False
    assert summary["draft"]["phases"] == lr.planned_phases(profile)
    assert summary["draft"]["scheduler"]["rejected"] > 0
    assert summary["memory"]["available"] is True
    assert summary["slurm_accounting"] is None
    assert result["warnings"] == []
    assert any("no capacity" in line for line in result["non_results"])
    if lr.is_shared_profile(profile):
        shared = summary["completion"]["shared_prefix"]
        expected_cached = lr.expected_reader_cached(profile, tp)
        assert shared["alignment"] == lr.cache_hit_alignment(tp)
        assert shared["expected_cached_tokens"] == expected_cached
        assert shared["observed_cached_tokens"] == expected_cached
        assert shared["exact"] is True
        assert shared["draft_replay_boundary"] == profile.replay_boundary
        assert summary["completion"]["replay_boundary"] == profile.replay_boundary
    else:
        assert summary["completion"]["shared_prefix"] is None
        assert summary["completion"]["replay_boundary"] is None
    if profile.max_model_len == mini_profiles.POSITION_LIMIT:
        over = summary["completion"]["over_limit"]
        assert over["prompt_tokens"] == 1048576
        assert over["cap"] == 1
        assert over["rejected"] is True
        assert over["status"] == "rejected"
        assert 400 <= over["http_status"] < 500
    else:
        assert summary["completion"]["over_limit"] is None
    lr.assert_no_token_arrays(rows(evidence / "requests.jsonl"))
    assert lr.review_attempt(evidence, profile_name, sampler, tp) == result


@pytest.mark.parametrize(
    "profile_name,sampler,tp",
    [
        ("256k-chat", "greedy", 2),
        ("512k-chat", "greedy", 4),
        ("1m-chat", "greedy", 8),
        ("4k", "greedy", 2),
        ("missing", "probabilistic", 2),
        ("256k-shared", "beam", 2),
        ("256k-shared", "greedy", 1),
        ("256k-shared", "greedy", 3),
        ("256k-shared", "greedy", True),
    ],
)
def test_selection_rejects_invalid_combinations(profile_name, sampler, tp):
    with pytest.raises(ValueError):
        lr.validate_selection(profile_name, sampler, tp)


def test_plan_geometry_and_slo_constants():
    assert lr.REQUEST_TIMEOUT_SECONDS > max(lr.SLO_TTFT_SECONDS.values())
    assert lr.SLO_TTFT_SECONDS == {262928: 180.0, 525072: 360.0, 1048576: 720.0}
    for name in mini_long.LONG_PROFILES:
        profile = mini_profiles.profile(name)
        for tp in lr.TP_SIZES:
            entries = lr.plan_entries(profile, tp)
            producer = entries[0]
            assert producer["role"] == "producer"
            assert producer["recipe"].length == profile.input_tokens + profile.suffix_tokens
            assert producer["recipe"].markers == ()
            assert producer["cap"] == 32
            assert producer["expected_cached_tokens"] == 0
            roles = [entry["role"] for entry in entries]
            assert lr.slo_seconds(profile) == lr.SLO_TTFT_SECONDS[profile.max_model_len]
            if lr.is_shared_profile(profile):
                reader = entries[1]
                assert reader["role"] == "reader"
                assert reader["recipe"].length == profile.input_tokens + 32
                assert reader["recipe"].seed == producer["recipe"].seed
                assert reader["recipe"].markers == ((profile.input_tokens, 0),)
                assert reader["expected_cached_tokens"] == lr.expected_reader_cached(profile, tp)
                assert reader["draft_replay_boundary"] == profile.replay_boundary
            else:
                assert "reader" not in roles
            if profile.max_model_len == mini_profiles.POSITION_LIMIT:
                negative = entries[-1]
                assert negative["role"] == "negative"
                assert negative["recipe"].length == 1048576
                assert negative["cap"] == 1
                assert roles[-1] == "negative"
            else:
                assert "negative" not in roles


@pytest.mark.parametrize("tp,alignment", [(2, 32), (4, 64), (8, 128)])
def test_cache_hit_alignment(tp, alignment):
    assert lr.cache_hit_alignment(tp) == alignment


@pytest.mark.parametrize(
    "profile_name,tp,expected",
    [
        ("256k-shared", 2, 262144),
        ("256k-shared", 4, 262144),
        ("256k-shared", 8, 262144),
        ("512k-shared", 2, 524288),
        ("512k-shared", 4, 524288),
        ("512k-shared", 8, 524288),
        ("1m-shared", 2, 1047776),
        ("1m-shared", 4, 1047744),
        ("1m-shared", 8, 1047680),
    ],
)
def test_expected_reader_cached_alignment(profile_name, tp, expected):
    profile = mini_profiles.profile(profile_name)
    alignment = lr.cache_hit_alignment(tp)
    assert alignment == {2: 32, 4: 64, 8: 128}[tp]
    assert lr.expected_reader_cached(profile, tp) == expected
    assert lr.expected_reader_cached(profile_name, tp) == expected
    assert expected % alignment == 0
    assert 0 <= profile.input_tokens - expected < alignment
    if profile.name in ("256k-shared", "512k-shared") or (profile.name == "1m-shared" and tp == 2):
        assert expected == profile.input_tokens
    else:
        assert expected < profile.input_tokens


@pytest.mark.parametrize("profile_name", ["256k-shared", "512k-shared", "1m-shared"])
def test_reader_recipe_branches_at_replay_boundary(profile_name):
    profile = mini_profiles.profile(profile_name)
    producer = lr.producer_recipe(profile)
    reader = lr.reader_recipe(profile)
    assert producer.seed == reader.seed == lr.PRODUCER_SEED
    assert producer.markers == ()
    assert reader.length == profile.input_tokens + mini_long.READER_SUFFIX_TOKENS
    assert reader.markers == ((profile.input_tokens, 0),)
    producer_tokens = mini_long.iter_recipe_tokens(producer)
    reader_tokens = mini_long.iter_recipe_tokens(reader)
    assert all(
        left == right
        for left, right in zip(
            itertools.islice(producer_tokens, profile.input_tokens),
            itertools.islice(reader_tokens, profile.input_tokens),
        )
    )
    producer_boundary = next(producer_tokens)
    reader_boundary = next(reader_tokens)
    assert reader_boundary == 0
    assert 100 <= producer_boundary < mini_long.VOCAB_SIZE


def test_completion_summary_slo_boundary_and_failure():
    profile = mini_profiles.profile("256k-shared")
    records = _request_records(profile, "greedy", 2, producer_ttft=180.0)
    assert lr.completion_summary(records, profile, "greedy", 2)["status"] == "pass"
    over = _request_records(profile, "greedy", 2, producer_ttft=180.001)
    summary = lr.completion_summary(over, profile, "greedy", 2)
    assert summary["status"] == "fail"
    assert summary["cold_prefill"]["passed"] is False
    assert any("SLO" in item for item in summary["failures"])
    one_m = mini_profiles.profile("1m-shared")
    at_limit = _request_records(one_m, "greedy", 2, producer_ttft=720.0)
    assert lr.completion_summary(at_limit, one_m, "greedy", 2)["status"] == "pass"
    over_limit = _request_records(one_m, "greedy", 2, producer_ttft=720.5)
    summary = lr.completion_summary(over_limit, one_m, "greedy", 2)
    assert summary["status"] == "fail"
    assert any("720" in item and "SLO" in item for item in summary["failures"])


@pytest.mark.parametrize("profile_name", ["1m-chat", "1m-shared"])
def test_1m_negative_rejection_vs_acceptance(tmp_path, profile_name):
    sampler = "probabilistic" if profile_name.endswith("chat") else "greedy"
    accepted, _ = make_attempt(
        tmp_path / "accepted",
        profile_name=profile_name,
        sampler=sampler,
        tp=2,
        negative_accepted=True,
    )
    result = lr.review_attempt(accepted, profile_name, sampler, 2)
    assert result["status"] == "fail"
    assert any("over-limit" in item.lower() for item in result["failures"])
    records = rows(accepted / "requests.jsonl")
    profile = mini_profiles.profile(profile_name)
    summary = lr.completion_summary(records, profile, sampler, 2)
    assert summary["status"] == "fail"
    assert summary["over_limit"]["rejected"] is False
    rejected, _ = make_attempt(tmp_path / "rejected", profile_name=profile_name, sampler=sampler, tp=2)
    assert lr.review_attempt(rejected, profile_name, sampler, 2)["status"] == "pass"


def test_shared_missing_and_wrong_cached_tokens_rejected(tmp_path):
    profile = mini_profiles.profile("256k-shared")
    expected_cached = lr.expected_reader_cached(profile, 2)
    wrong, _ = make_attempt(
        tmp_path / "wrong",
        profile_name="256k-shared",
        reader_cached=expected_cached - 1,
    )
    text = " ".join(lr.review_attempt(wrong, "256k-shared", "greedy", 2)["failures"])
    assert "cached_tokens" in text
    records = rows(wrong / "requests.jsonl")
    summary = lr.completion_summary(records, profile, "greedy", 2)
    assert summary["status"] == "fail"
    assert summary["shared_prefix"]["exact"] is False

    missing, _ = make_attempt(tmp_path / "missing", profile_name="256k-shared")
    path = missing / "requests.jsonl"
    data = rows(path)
    del data[1]["cached_tokens"]
    save_rows(path, data)
    with pytest.raises(ValueError):
        lr.completion_summary(data, profile, "greedy", 2)
    rewrite_manifest(missing, 2)
    assert lr.review_attempt(missing, "256k-shared", "greedy", 2)["status"] == "fail"


def test_slo_failure_on_disk_review_fails(tmp_path):
    evidence, _ = make_attempt(tmp_path, profile_name="512k-shared", producer_ttft=361.0)
    gate = json.loads((evidence / "completion-gate.json").read_text(encoding="utf-8"))
    assert gate["status"] == "fail"
    result = lr.review_attempt(evidence, "512k-shared", "greedy", 2)
    assert result["status"] == "fail"
    assert any("SLO" in item for item in result["failures"])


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
                {**json.loads(d[d.index("--speculative-config") + 1]), "draft_sample_method": "probabilistic"}
            ),
        ),
    ],
)
def test_server_command_mismatch_rejected(tmp_path, mutator):
    evidence, _ = make_attempt(tmp_path, profile_name="256k-shared")
    mutate_json(evidence / "server-command.json", mutator)
    rewrite_manifest(evidence, 2)
    result = lr.review_attempt(evidence, "256k-shared", "greedy", 2)
    assert result["status"] == "fail"


@pytest.mark.parametrize(
    "path,mutator",
    [
        ("server-config.json", lambda d: d["env"].__setitem__("HF_HUB_OFFLINE", "0")),
        (
            "server-config.json",
            lambda d: d["env"].__setitem__("VLLM_CDNA2_MINI_PROFILE", "512k-shared"),
        ),
        (
            "server-config.json",
            lambda d: d["env"].__setitem__("VLLM_CDNA2_DSPARK_FUSION", "A"),
        ),
        (
            "server-config.json",
            lambda d: d["forbidden_env"].__setitem__("VLLM_CDNA2_FUSION", "A"),
        ),
        ("server-config.json", lambda d: d.__setitem__("cudagraph_mode", "FULL")),
        (
            "server-config.json",
            lambda d: d.__setitem__("gpu_memory_utilization", 0.8),
        ),
        ("startup.json", lambda d: d.__setitem__("seconds", -1)),
        ("startup.json", lambda d: d.__setitem__("seconds", "12")),
    ],
)
def test_server_config_and_startup_mutations_rejected(tmp_path, path, mutator):
    evidence, _ = make_attempt(tmp_path, profile_name="256k-shared")
    mutate_json(evidence / path, mutator)
    rewrite_manifest(evidence, 2)
    assert lr.review_attempt(evidence, "256k-shared", "greedy", 2)["status"] == "fail"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("status", "failed"),
        lambda d: d.__setitem__("failure", "late"),
        lambda d: d.__setitem__("schema_version", 2),
        lambda d: d.__setitem__("gate", "tp4"),
        lambda d: d.__setitem__("kind", "engine"),
        lambda d: d.__setitem__("profile", "512k-shared"),
        lambda d: d.__setitem__("sampler", "probabilistic"),
        lambda d: d.__setitem__("tp", 4),
        lambda d: d.__setitem__("model", "/other"),
        lambda d: d["allocation"].__setitem__("hostname", "electra019"),
        lambda d: d["allocation"]["env"].__setitem__("SLURM_JOB_PARTITION", "MI210"),
        lambda d: d["provenance"].__setitem__("head_sha", "bad"),
        lambda d: d["provenance"].pop("wheel_sha256"),
        lambda d: d["checkpoint"]["target"].__setitem__("sha256", "0" * 64),
        lambda d: d["checkpoint"].__setitem__("path", "/other"),
        lambda d: d["runtime"].__setitem__("site_hash", "0" * 64),
        lambda d: d["runtime"]["build_identity"].__setitem__("mini_fusion", "A"),
        lambda d: d["devices"][0].__setitem__("arch", "gfx942"),
        lambda d: d["devices"].pop(),
    ],
)
def test_identity_mutations_rejected(tmp_path, mutator):
    evidence, _ = make_attempt(tmp_path, profile_name="256k-shared")
    mutate_json(evidence / "identity.json", mutator)
    rewrite_manifest(evidence, 2)
    result = lr.review_attempt(evidence, "256k-shared", "greedy", 2)
    assert result["status"] == "fail" and result["failures"]


def test_failed_attempt_cannot_pass_review(tmp_path):
    evidence, _ = make_attempt(tmp_path, profile_name="256k-shared")
    failure = "ValueError: Completion gate failed: Cold prefill SLO"
    mutate_json(evidence / "identity.json", lambda d: d.update(status="failed", failure=failure))
    (evidence / "events.jsonl").write_text(
        json.dumps({"event": "start", "gate": "tp2"})
        + "\n"
        + json.dumps({"event": "failed", "status": "failed", "failure": failure})
        + "\n",
        encoding="utf-8",
    )
    rewrite_manifest(evidence, 2)
    result = lr.review_attempt(evidence, "256k-shared", "greedy", 2)
    assert result["status"] == "fail"
    assert result["action"] == "long-256k-shared-rejected"
    assert any("status is 'failed'" in item for item in result["failures"])


@pytest.mark.parametrize(
    "events",
    [
        lambda e: e[1:],
        lambda e: e[:-1],
        lambda e: e + [{"event": "failed", "status": "failed", "failure": "late"}],
        lambda e: e[:-1] + [{"event": "complete", "status": "failed"}],
    ],
)
def test_event_lifecycle_mutations_rejected(tmp_path, events):
    evidence, _ = make_attempt(tmp_path, profile_name="256k-shared")
    path = evidence / "events.jsonl"
    data = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    data = events(data)
    path.write_text("".join(json.dumps(event) + "\n" for event in data), encoding="utf-8")
    rewrite_manifest(evidence, 2)
    assert lr.review_attempt(evidence, "256k-shared", "greedy", 2)["status"] == "fail"


def test_events_malformed_and_manifest_corruption(tmp_path):
    evidence, _ = make_attempt(tmp_path / "events", profile_name="256k-shared")
    path = evidence / "events.jsonl"
    path.write_text(json.dumps({"event": "start"}) + "\n{bad json}\n", encoding="utf-8")
    rewrite_manifest(evidence, 2)
    assert lr.review_attempt(evidence, "256k-shared", "greedy", 2)["status"] == "fail"

    tampered, _ = make_attempt(tmp_path / "tamper", profile_name="256k-shared")
    mutate_json(
        tampered / "identity.json",
        lambda d: d["allocation"].__setitem__("job_id", "99999"),
    )
    result = lr.review_attempt(tampered, "256k-shared", "greedy", 2)
    assert result["status"] == "fail"
    assert any("Manifest digest mismatch" in item for item in result["failures"])

    missing_manifest, _ = make_attempt(tmp_path / "no-manifest", profile_name="256k-shared")
    (missing_manifest / "manifest.json").unlink()
    assert any(
        "manifest.json" in item
        for item in lr.review_attempt(missing_manifest, "256k-shared", "greedy", 2)["failures"]
    )

    extra, _ = make_attempt(tmp_path / "extra", profile_name="256k-shared")
    (extra / "extra.txt").write_text("unlisted\n", encoding="utf-8")
    assert any(
        "Unlisted" in item for item in lr.review_attempt(extra, "256k-shared", "greedy", 2)["failures"]
    )

    partial, _ = make_attempt(tmp_path / "partial", profile_name="256k-shared")
    (partial / "requests.jsonl").unlink()
    rewrite_manifest(partial, 2)
    assert lr.review_attempt(partial, "256k-shared", "greedy", 2)["status"] == "fail"

    missing_graphs, _ = make_attempt(tmp_path / "graphs", profile_name="256k-shared")
    (missing_graphs / "graphs.json").unlink()
    rewrite_manifest(missing_graphs, 2)
    assert lr.review_attempt(missing_graphs, "256k-shared", "greedy", 2)["status"] == "fail"


def test_server_or_worker_missing_evidence_fails(tmp_path):
    for name in ("server-command.json", "server-config.json", "startup.json"):
        evidence, _ = make_attempt(tmp_path / name, profile_name="256k-shared")
        (evidence / name).unlink()
        rewrite_manifest(evidence, 2)
        assert lr.review_attempt(evidence, "256k-shared", "greedy", 2)["status"] == "fail"
    evidence, _ = make_attempt(tmp_path / "worker-device", profile_name="256k-shared")
    mutate_json(
        evidence / "worker" / "rank-0" / "device.json",
        lambda d: d.__setitem__("bdf", "bad"),
    )
    rewrite_manifest(evidence, 2)
    assert lr.review_attempt(evidence, "256k-shared", "greedy", 2)["status"] == "fail"
    failed_worker, _ = make_attempt(tmp_path / "worker-failed", profile_name="256k-shared")
    mutate_json(
        failed_worker / "worker" / "rank-0" / "identity.json",
        lambda d: d.__setitem__("status", "failed"),
    )
    inv._write_manifest(failed_worker / "worker" / "rank-0", "tp2")
    rewrite_manifest(failed_worker, 2)
    assert lr.review_attempt(failed_worker, "256k-shared", "greedy", 2)["status"] == "fail"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("sampler", "probabilistic"),
        lambda d: d.__setitem__("status", "unverified"),
        lambda d: d["bound"].__setitem__("conv", 47),
        lambda d: d["layout"]["full"].__setitem__(1, [2, 32, 256]),
        lambda d: d.__setitem__("rank", 1),
        lambda d: d.__setitem__("tp", 8),
    ],
)
def test_joint_receipt_mutations_rejected(tmp_path, mutator):
    evidence, _ = make_attempt(tmp_path, profile_name="256k-shared")
    mutate_json(evidence / "rank-0" / "joint.json", mutator)
    rewrite_manifest(evidence, 2)
    assert lr.review_attempt(evidence, "256k-shared", "greedy", 2)["status"] == "fail"


def test_draft_receipt_and_worker_file_mutations_rejected(tmp_path):
    evidence, _ = make_attempt(tmp_path / "draft", profile_name="256k-shared")
    mutate_json(evidence / "rank-0" / "draft.json", lambda d: d.__setitem__("model", "Wrong"))
    rewrite_manifest(evidence, 2)
    assert lr.review_attempt(evidence, "256k-shared", "greedy", 2)["status"] == "fail"

    worker_file, _ = make_attempt(tmp_path / "worker", profile_name="256k-shared")
    mutate_json(worker_file / "worker-0.json", lambda d: d.__setitem__("method", "none"))
    rewrite_manifest(worker_file, 2)
    assert lr.review_attempt(worker_file, "256k-shared", "greedy", 2)["status"] == "fail"


@pytest.mark.parametrize(
    "path,mutator",
    [
        (
            "draft-schedule.jsonl",
            lambda data: data[0].__setitem__("preempted", True),
        ),
        (
            "draft-schedule.jsonl",
            lambda data: data[0].pop("preempted"),
        ),
        (
            "draft-schedule.jsonl",
            lambda data: data[0]["slots"][0].__setitem__("prompt_tokens", 64),
        ),
        (
            "draft-observe.json",
            lambda doc: doc.__setitem__("version", 2),
        ),
        (
            "draft-phase.json",
            lambda doc: doc.__setitem__("start_id", "stale"),
        ),
        (
            "rank-0/draft-calls.jsonl",
            lambda data: data[-1].__setitem__("execution", "eager"),
        ),
        (
            "rank-0/draft-worker.jsonl",
            lambda data: data[-1]["slots"][0].__setitem__("computed", 5_000_000),
        ),
    ],
)
def test_draft_evidence_mutations_rejected(tmp_path, path, mutator):
    evidence, _ = make_attempt(tmp_path, profile_name="256k-shared")
    target = evidence / path
    if target.suffix == ".jsonl":
        mutate_rows(target, mutator)
    else:
        mutate_json(target, mutator)
    rewrite_manifest(evidence, 2)
    result = lr.review_attempt(evidence, "256k-shared", "greedy", 2)
    assert result["status"] == "fail"


def test_draft_zero_rejection_or_rollback_rejected(tmp_path):
    evidence, _ = make_attempt(tmp_path / "reject", profile_name="256k-shared")

    def zero_reject(data):
        for row in data:
            if row["returned"]:
                row["slots"][0]["sampled"] = 8

    mutate_rows(evidence / "draft-schedule.jsonl", zero_reject)
    rewrite_manifest(evidence, 2)
    result = lr.review_attempt(evidence, "256k-shared", "greedy", 2)
    assert result["status"] == "fail"
    assert any("rejection" in item for item in result["failures"])

    rollback, _ = make_attempt(tmp_path / "rollback", profile_name="256k-shared")

    def zero_rollback(data):
        for row in data:
            if row["returned"]:
                row["slots"][0]["computed"] = 8

    mutate_rows(rollback / "draft-schedule.jsonl", zero_rollback)
    rewrite_manifest(rollback, 2)
    result = lr.review_attempt(rollback, "256k-shared", "greedy", 2)
    assert result["status"] == "fail"
    assert any("rollback" in item for item in result["failures"])


def test_draft_evidence_summary_mismatch_rejected(tmp_path):
    evidence, _ = make_attempt(tmp_path, profile_name="256k-shared")
    mutate_json(
        evidence / "draft-evidence.json",
        lambda d: d["scheduler"].__setitem__("rejected", 0),
    )
    rewrite_manifest(evidence, 2)
    result = lr.review_attempt(evidence, "256k-shared", "greedy", 2)
    assert result["status"] == "fail"
    assert any("Draft evidence summary mismatch" in item for item in result["failures"])


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("observed", False),
        lambda d: d["full_counts"].__setitem__("8", 0),
        lambda d: d["needed"].__setitem__("8", 99),
    ],
)
def test_graph_mutations_rejected(tmp_path, mutator):
    evidence, _ = make_attempt(tmp_path, profile_name="256k-shared")
    mutate_json(evidence / "graphs.json", mutator)
    rewrite_manifest(evidence, 2)
    assert lr.review_attempt(evidence, "256k-shared", "greedy", 2)["status"] == "fail"


def test_graph_log_mutation_rejected(tmp_path):
    evidence, _ = make_attempt(tmp_path, profile_name="256k-shared")
    (evidence / "logs" / "server.log").write_text("| 8 | 8 | 0 | FULL | 0 |\n", encoding="utf-8")
    rewrite_manifest(evidence, 2)
    assert lr.review_attempt(evidence, "256k-shared", "greedy", 2)["status"] == "fail"


@pytest.mark.parametrize(
    "mutator",
    [
        lambda m: m["ranks"].pop("1"),
        lambda m: m["ranks"]["0"].__setitem__("sampled_peak_bytes", 0),
        lambda m: m["ranks"]["0"].__setitem__("bdf", bdf(7)),
        lambda m: m.__setitem__("available", True) or m.__setitem__("missing", [0]),
        lambda m: m.__setitem__("available", "maybe"),
    ],
)
def test_memory_mutations_rejected(tmp_path, mutator):
    evidence, _ = make_attempt(tmp_path, profile_name="256k-shared")
    mutate_json(evidence / "memory.json", mutator)
    rewrite_manifest(evidence, 2)
    assert lr.review_attempt(evidence, "256k-shared", "greedy", 2)["status"] == "fail"


def test_memory_unavailable_is_explicit(tmp_path):
    evidence, _ = make_attempt(tmp_path, profile_name="256k-shared", memory_available=False)
    result = lr.review_attempt(evidence, "256k-shared", "greedy", 2)
    assert result["status"] == "pass", result["failures"]
    assert result["summary"]["memory"]["available"] is False
    assert any("per-rank HBM mapping unavailable" in item for item in result["warnings"])


@pytest.mark.parametrize("key", ["prompt_token_ids", "output_token_ids", "prompt_ids"])
def test_prompt_array_leak_rejected(tmp_path, key):
    evidence, _ = make_attempt(tmp_path, profile_name="256k-shared")
    path = evidence / "requests.jsonl"
    data = rows(path)
    data[0][key] = [1, 2, 3]
    save_rows(path, data)
    rewrite_manifest(evidence, 2)
    result = lr.review_attempt(evidence, "256k-shared", "greedy", 2)
    assert result["status"] == "fail"
    assert any("token array" in item.lower() or "Forbidden" in item for item in result["failures"])


def test_prompt_array_leak_in_completion_gate_rejected(tmp_path):
    evidence, _ = make_attempt(tmp_path, profile_name="256k-shared")
    mutate_json(
        evidence / "completion-gate.json",
        lambda d: d["cases"]["cold-producer"].__setitem__("prompt_token_ids", [1, 2]),
    )
    rewrite_manifest(evidence, 2)
    result = lr.review_attempt(evidence, "256k-shared", "greedy", 2)
    assert result["status"] == "fail"


def test_review_accepts_wrapper_root_and_accounting(tmp_path):
    root, evidence = make_attempt(tmp_path, wrapper=True, profile_name="256k-shared")
    assert inv.resolve_evidence(root) == (evidence, root)
    result = lr.review_attempt(root, "256k-shared", "greedy", 2)
    assert result["status"] == "pass", result["failures"]
    assert result["summary"]["slurm_accounting"] is None
    accounting = [{"JobID": "12345.batch", "Partition": "MI250", "State": "COMPLETED", "User": "private"}]
    (root / "sacct.json").write_text(json.dumps(accounting), encoding="utf-8")
    result = lr.review_attempt(root, "256k-shared", "greedy", 2)
    assert result["status"] == "pass"
    assert result["summary"]["slurm_accounting"]["file"] == "sacct.json"
    assert result["summary"]["slurm_accounting"]["location"] == "attempt_root"
    assert "Slurm accounting evidence is not covered by manifest" in result["warnings"]
    (evidence / "slurm-accounting.json").write_text(json.dumps(accounting), encoding="utf-8")
    rewrite_manifest(evidence, 2)
    (root / "sacct.json").unlink()
    result = lr.review_attempt(root, "256k-shared", "greedy", 2)
    assert result["status"] == "pass"
    assert result["summary"]["slurm_accounting"]["location"] == "evidence"
    assert "Slurm accounting evidence is not covered by manifest" not in result["warnings"]
    (evidence / "slurm-accounting.json").write_text(
        json.dumps([{"JobID": "12345", "Partition": "MI210", "State": "COMPLETED"}]),
        encoding="utf-8",
    )
    rewrite_manifest(evidence, 2)
    assert lr.review_attempt(root, "256k-shared", "greedy", 2)["status"] == "fail"


def test_cli_review_writes_deterministic_review_and_override(tmp_path):
    root, evidence = make_attempt(tmp_path, wrapper=True, profile_name="256k-shared")
    env = _subprocess_env()
    command = [
        sys.executable,
        "-m",
        "scripts.mini_mi250_long",
        "review",
        "--profile",
        "256k-shared",
        "--sampler",
        "greedy",
        "--tp",
        "2",
        "--attempt",
        str(root),
    ]
    first = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert first.returncode == 0, first.stderr
    review_path = root / "review.json"
    first_bytes = review_path.read_bytes()
    assert json.loads(first_bytes)["status"] == "pass"
    assert not (evidence / "review.json").exists()
    second = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, check=False)
    assert second.returncode == 0
    assert review_path.read_bytes() == first_bytes

    out = tmp_path / "review-copy.json"
    override = subprocess.run(
        command + ["--output", str(out)],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert override.returncode == 0, override.stderr
    assert json.loads(out.read_text(encoding="utf-8"))["status"] == "pass"

    failed, _ = make_attempt(tmp_path / "failed-cli", profile_name="256k-shared")
    mutate_json(
        failed / "identity.json",
        lambda d: d.update(status="failed", failure="ValueError: bad"),
    )
    (failed / "events.jsonl").write_text(
        json.dumps({"event": "start", "gate": "tp2"})
        + "\n"
        + json.dumps({"event": "failed", "status": "failed", "failure": "ValueError: bad"})
        + "\n",
        encoding="utf-8",
    )
    rewrite_manifest(failed, 2)
    bad = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.mini_mi250_long",
            "review",
            "--profile",
            "256k-shared",
            "--sampler",
            "greedy",
            "--tp",
            "2",
            "--attempt",
            str(failed),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode == 1
    report = json.loads((failed / "review.json").read_text(encoding="utf-8"))
    assert report["status"] == "fail" and report["action"] == "long-256k-shared-rejected"


def test_cli_help_import_light_and_invalid_selection():
    env = _subprocess_env()
    help_result = subprocess.run(
        [sys.executable, "-m", "scripts.mini_mi250_long", "--help"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_result.returncode == 0
    assert "run" in help_result.stdout and "review" in help_result.stdout
    import_result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import scripts.mini_mi250_long; "
            "assert not any(m in sys.modules for m in ('torch', 'vllm', 'transformers'))",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert import_result.returncode == 0, import_result.stderr
    invalid = subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.mini_mi250_long",
            "review",
            "--profile",
            "256k-chat",
            "--sampler",
            "greedy",
            "--tp",
            "2",
            "--attempt",
            str(ROOT / "unused"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert invalid.returncode != 0
    assert "probabilistic" in invalid.stderr


def test_extract_cached_tokens_and_request_parser(monkeypatch):
    assert lr.extract_cached_tokens(None) is None
    assert lr.extract_cached_tokens({"prompt_tokens_details": {"cached_tokens": 5}}) == 5
    assert lr.extract_cached_tokens({"cached_tokens": 7}) == 7
    assert lr.extract_cached_tokens({"prompt_tokens_details": {"cached_tokens": True}}) is None
    recipe = mini_long.PromptRecipe(seed=5, length=8)
    tokens = mini_long.recipe_tokens(recipe)

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def __iter__(self):
            yield (
                b'data: {"choices":[{"index":0,"prompt_token_ids":'
                + json.dumps(tokens).encode()
                + b',"token_ids":[10]}]}\n'
            )
            yield b'data: {"choices":[{"index":0,"token_ids":[11],"finish_reason":"length"}]}\n'
            yield (
                b'data: {"usage":{"prompt_tokens":8,"completion_tokens":2,'
                b'"prompt_tokens_details":{"cached_tokens":3}}}\n'
            )
            yield b"data: [DONE]\n"

    monkeypatch.setattr(lr.urllib.request, "urlopen", lambda *args, **kwargs: Response())
    row = lr._long_completion_request(
        "http://127.0.0.1:1",
        recipe,
        2,
        timeout=5,
        sampler="greedy",
        case="cold-producer",
        role="producer",
        phase="measured-0",
        expected_cached_tokens=0,
        draft_replay_boundary=None,
    )
    assert row["status"] == "complete"
    assert row["completion_tokens"] == 2
    assert row["cached_tokens"] == 3
    assert row["http_status"] == 200
    assert "prompt" not in row and "output" not in row
    lr.assert_no_token_arrays(row)


def test_request_parser_negative_rejected_and_accepted(monkeypatch):
    recipe = mini_long.PromptRecipe(seed=5, length=8)
    url = "http://127.0.0.1:1"

    def reject(*args, **kwargs):
        raise urllib.error.HTTPError(
            url,
            400,
            "Bad Request",
            {},
            io.BytesIO(b'{"error":{"message":"input too long"}}'),
        )

    monkeypatch.setattr(lr.urllib.request, "urlopen", reject)
    row = lr._long_completion_request(
        url,
        recipe,
        1,
        timeout=5,
        sampler="probabilistic",
        case="over-limit-negative",
        role="negative",
        phase="measured-1",
        expected_cached_tokens=None,
        draft_replay_boundary=None,
        expect_rejection=True,
    )
    assert row["status"] == "rejected"
    assert row["http_status"] == 400
    assert row["completion_tokens"] == 0
    assert "input too long" in row["error"]
    lr.assert_no_token_arrays(row)

    class Accepted:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    monkeypatch.setattr(lr.urllib.request, "urlopen", lambda *args, **kwargs: Accepted())
    row = lr._long_completion_request(
        url,
        recipe,
        1,
        timeout=5,
        sampler="greedy",
        case="over-limit-negative",
        role="negative",
        phase="measured-1",
        expected_cached_tokens=None,
        draft_replay_boundary=None,
        expect_rejection=True,
    )
    assert row["status"] == "failed"
    assert row["http_status"] == 200
    assert "accepted" in row["error"]


def test_wrapper_syntax_interface_and_heredoc_regression():
    assert SCRIPT.is_file()
    assert (SCRIPT.stat().st_mode & 0o111) != 0
    text = SCRIPT.read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "python -m scripts.mini_mi250_long review" in text
    assert '--attempt "$ATTEMPT_ROOT/$SLURM_JOB_ID"' in text
    outer_tmpdir = 'export TMPDIR="$scratch" APPTAINER_TMPDIR="$scratch"'
    assert outer_tmpdir in text
    assert "export TMPDIR=/tmp APPTAINER_TMPDIR=/tmp" not in text
    assert text.index('mkdir -m 700 "$scratch" "$evidence"') < text.index(outer_tmpdir)
    assert text.index(outer_tmpdir) < text.index("export HOME=/tmp TMPDIR=/tmp APPTAINER_TMPDIR=/tmp")
    heredoc_lines = [line for line in text.splitlines() if "<<'INNER'" in line]
    assert len(heredoc_lines) == 1
    assert '| tee -a "$log"' in heredoc_lines[0]
    assert "apptainer exec" in heredoc_lines[0]
    check = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True, check=False)
    assert check.returncode == 0, check.stderr

    env = {"PATH": "/usr/bin:/bin"}
    cases = [
        ([], "Usage"),
        (["bogus", "greedy", "2"], "Unsupported long-context profile"),
        (["256k-chat", "greedy", "2"], "probabilistic"),
        (["256k-shared", "beam", "2"], "Unsupported sampler"),
        (["256k-shared", "greedy", "1"], "Expected TP2"),
        (["256k-shared", "greedy", "2"], "Set HEAD_SHA"),
        (["256k-chat", "probabilistic", "2"], "Set HEAD_SHA"),
    ]
    for args, expected in cases:
        proc = subprocess.run(
            ["bash", str(SCRIPT), *args],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 2, (args, proc.stdout, proc.stderr)
        assert expected in proc.stderr, (args, proc.stderr)
