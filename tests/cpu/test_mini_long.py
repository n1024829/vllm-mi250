"""Offline Mini DSpark Phase 2 long-context contracts."""

import hashlib
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from vllm_cdna2.models.inkling2_mini import mini_long as long
from vllm_cdna2.models.inkling2_mini import mini_profiles

ROOT = Path(__file__).resolve().parents[2]
PINNED_PROFILES = ("256k-chat", "256k-shared")


def _flag(command, name):
    index = command.index(name)
    return command[index + 1]


def _no_prompt_arrays(value):
    if isinstance(value, dict):
        assert not any(key in value for key in ("prompt_token_ids", "input_ids", "output_token_ids"))
        return all(_no_prompt_arrays(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(_no_prompt_arrays(item) for item in value)
    return True


@pytest.mark.parametrize(
    "name,tp,sampler",
    [
        ("256k-chat", 1, "probabilistic"),
        ("256k-chat", 2, "probabilistic"),
        ("256k-shared", 1, "greedy"),
        ("256k-shared", 1, "probabilistic"),
        ("256k-shared", 2, "greedy"),
        ("256k-shared", 2, "probabilistic"),
    ],
)
def test_valid_serve_contract(name, tp, sampler):
    profile = mini_profiles.profile(name)
    port = 23456
    contract = long.serve_contract(name, tp, sampler, port, evidence_dir="evidence")
    command = contract["command"]
    env = contract["env"]
    assert command[:3] == ["vllm", "serve", "/model"]
    assert _flag(command, "--host") == "127.0.0.1"
    assert _flag(command, "--port") == str(port)
    assert _flag(command, "--tensor-parallel-size") == str(tp)
    assert _flag(command, "--max-model-len") == str(profile.max_model_len)
    assert _flag(command, "--max-num-batched-tokens") == str(profile.batch_tokens)
    assert _flag(command, "--max-num-seqs") == str(profile.slots_for(tp))
    assert _flag(command, "--kv-cache-dtype") == "bfloat16"
    assert _flag(command, "--block-size") == "32"
    assert _flag(command, "--dtype") == "bfloat16"
    assert _flag(command, "--gpu-memory-utilization") == str(profile.gpu_memory_utilization or 0.92)
    assert _flag(command, "--prefix-cache-retention-interval") == str(profile.retention_interval)
    assert _flag(command, "--long-prefill-token-threshold") == str(profile.long_prefill_threshold or 0)
    assert _flag(command, "--async-scheduling-depth") == "2"
    compilation = json.loads(_flag(command, "--compilation-config"))
    assert compilation == {
        "mode": 0,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "decode_cudagraph_capture_request_sizes": list(range(1, profile.slots_for(tp) + 1)),
        "prefill_cudagraph_capture_token_sizes": [],
    }
    speculative = json.loads(_flag(command, "--speculative-config"))
    assert speculative["method"] == "dspark"
    assert speculative["model"] == "/model"
    assert speculative["draft_sample_method"] == sampler
    assert speculative["rejection_sample_method"] == "standard"
    assert speculative["attention_backend"] == "TRITON_ATTN"
    assert speculative["kv_cache_dtype"] == "bfloat16"
    for flag in (
        "--disable-custom-all-reduce",
        "--enable-chunked-prefill",
        "--enable-hybrid-kv-cache-manager",
        "--disable-extensible-kv-cache",
        "--enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--enable-auto-tool-choice",
        "--async-scheduling",
        "--no-long-prefill-token-threshold-adaptive",
        "--cudagraph-metrics",
    ):
        assert flag in command
    if profile.scheduler_cls is None:
        assert "--scheduler-cls" not in command
    else:
        assert _flag(command, "--scheduler-cls") == mini_profiles.SHARED_SCHEDULER
    assert env[long.PROFILE_ENV] == name
    assert env["VLLM_CDNA2_EVIDENCE_DIR"] == "evidence"
    for key, value in long.PINNED_SERVER_ENV.items():
        assert env[key] == value
    for key in long.FORBIDDEN_SERVER_ENV:
        assert key not in env
    record = long.validate_serve_contract(
        command,
        env,
        profile_name=name,
        tp=tp,
        sampler=sampler,
        port=port,
        evidence_dir="evidence",
    )
    assert record["profile"] == name
    assert record["tp"] == tp
    assert record["slots"] == profile.slots_for(tp)
    assert record["sampler"] == sampler
    assert record["max_model_len"] == profile.max_model_len
    assert record["prefix_cache"] is True
    assert record["retention_interval"] == profile.retention_interval
    assert record["scheduler_cls"] == profile.scheduler_cls
    assert record["decode_cudagraph_capture_request_sizes"] == list(range(1, profile.slots_for(tp) + 1))
    assert record["forbidden_env"] == dict.fromkeys(long.FORBIDDEN_SERVER_ENV)
    assert record["env"]["VLLM_CDNA2_MINI_PROFILE"] == name


@pytest.mark.parametrize(
    "name,tp,slots,retention,shared,capture,threshold",
    [
        ("256k-chat", 1, 2, 0, False, [1, 2], 64),
        ("256k-chat", 2, 2, 0, False, [1, 2], 64),
        ("256k-shared", 1, 4, 16384, True, [1, 2, 3, 4], 0),
        ("256k-shared", 2, 2, 16384, True, [1, 2], 0),
    ],
)
def test_tp_dependent_contract_flags(name, tp, slots, retention, shared, capture, threshold):
    command = long.serve_command(name, tp, "greedy" if shared else "probabilistic", 24000)
    assert _flag(command, "--max-num-seqs") == str(slots)
    assert _flag(command, "--prefix-cache-retention-interval") == str(retention)
    assert _flag(command, "--long-prefill-token-threshold") == str(threshold)
    compilation = json.loads(_flag(command, "--compilation-config"))
    assert compilation["decode_cudagraph_capture_request_sizes"] == capture
    assert compilation["prefill_cudagraph_capture_token_sizes"] == []
    if shared:
        assert _flag(command, "--scheduler-cls") == mini_profiles.SHARED_SCHEDULER
    else:
        assert "--scheduler-cls" not in command


@pytest.mark.parametrize("tp", [1, 2])
def test_chat_profiles_reject_greedy(tp):
    with pytest.raises(ValueError, match="probabilistic"):
        long.serve_command("256k-chat", tp, "greedy", 24000)


@pytest.mark.parametrize("tp", [1, 2])
def test_shared_profiles_accept_greedy_and_probabilistic(tp):
    greedy = long.serve_command("256k-shared", tp, "greedy", 24000)
    probabilistic = long.serve_command("256k-shared", tp, "probabilistic", 24000)
    assert json.loads(_flag(greedy, "--speculative-config"))["draft_sample_method"] == "greedy"
    assert json.loads(_flag(probabilistic, "--speculative-config"))["draft_sample_method"] == "probabilistic"


@pytest.mark.parametrize("profile_name", ["4k", "missing", "", None, 3, True])
def test_invalid_profile_inputs_reject(profile_name):
    with pytest.raises(ValueError):
        long.serve_command(profile_name, 4, "probabilistic", 24000)
    with pytest.raises(ValueError):
        long.serve_env(profile_name)


@pytest.mark.parametrize("tp", [0, 3, 4, 8, -4, True, "4", None])
def test_invalid_tp_rejects(tp):
    with pytest.raises(ValueError):
        long.serve_command("256k-shared", tp, "greedy", 24000)
    with pytest.raises(ValueError):
        long.capture_request_sizes("256k-shared", tp)


@pytest.mark.parametrize("sampler", ["beam", "GREEDY", "", None, True])
def test_invalid_sampler_rejects(sampler):
    with pytest.raises(ValueError):
        long.serve_command("256k-shared", 2, sampler, 24000)


@pytest.mark.parametrize("port", [0, 1023, 65536, -1, True, "24000", None])
def test_invalid_port_rejects(port):
    with pytest.raises(ValueError):
        long.serve_command("256k-shared", 2, "greedy", port)


@pytest.mark.parametrize("model", ["", " /model", None, True])
def test_invalid_model_path_rejects(model):
    with pytest.raises(ValueError):
        long.serve_command("256k-shared", 2, "greedy", 24000, model=model)


def test_invalid_slots_and_environment_inputs_reject():
    with pytest.raises(ValueError):
        long.kv_capacity("256k-shared", 2, slots=3)
    with pytest.raises(ValueError):
        long.kv_capacity("256k-shared", 2, slots=0)
    with pytest.raises(ValueError):
        long.kv_capacity("256k-shared", 2, tokens=262929)
    with pytest.raises(ValueError):
        long.kv_capacity("256k-shared", 2, utilization=0)
    with pytest.raises(ValueError):
        long.kv_capacity("256k-shared", 2, utilization=1.01)
    with pytest.raises(ValueError):
        long.kv_capacity("256k-shared", 2, visible_bytes=0)
    with pytest.raises(ValueError):
        long.kv_capacity("4k", 2)
    with pytest.raises(ValueError):
        long.kv_capacity("256k-shared", 4)
    with pytest.raises(ValueError):
        long.serve_env("256k-shared", base=["bad"])
    with pytest.raises(ValueError):
        long.serve_env("256k-shared", evidence_dir="")


def test_serve_env_overlays_base_and_strips_forbidden():
    base = {
        "PATH": "/bin",
        "VLLM_CDNA2_FUSION": "A",
        "VLLM_CDNA2_MINI_WIDTH": "trim4",
        "VLLM_CDNA2_MINI_PROFILE": "4k",
    }
    env = long.serve_env("256k-shared", base, evidence_dir="evidence")
    assert env["PATH"] == "/bin"
    assert env["VLLM_CDNA2_MINI_PROFILE"] == "256k-shared"
    assert env.get("VLLM_CDNA2_FUSION") is None and "VLLM_CDNA2_FUSION" not in env
    assert "VLLM_CDNA2_MINI_WIDTH" not in env


def test_validator_infers_contract_fields_and_rejects_command_mismatch():
    command = long.serve_command("256k-shared", 2, "greedy", 25000)
    env = long.serve_env("256k-shared", evidence_dir="evidence")
    record = long.validate_serve_contract(command, env, evidence_dir="evidence")
    assert record["profile"] == "256k-shared" and record["tp"] == 2
    assert record["sampler"] == "greedy" and record["port"] == 25000

    index = command.index("--max-num-seqs")
    bad = list(command)
    bad[index + 1] = "5"
    with pytest.raises(ValueError, match="command differs"):
        long.validate_serve_contract(bad, env, evidence_dir="evidence")

    missing = [part for part in command if part != "--disable-custom-all-reduce"]
    with pytest.raises(ValueError):
        long.validate_serve_contract(missing, env, evidence_dir="evidence")

    reordered = list(command)
    i = reordered.index("--max-model-len")
    j = reordered.index("--max-num-seqs")
    reordered[i : i + 2], reordered[j : j + 2] = reordered[j : j + 2], reordered[i : i + 2]
    with pytest.raises(ValueError):
        long.validate_serve_contract(reordered, env, evidence_dir="evidence")

    extra = command + ["--enforce-eager"]
    with pytest.raises(ValueError):
        long.validate_serve_contract(extra, env, evidence_dir="evidence")

    duplicate = command + ["--port", "25001"]
    with pytest.raises(ValueError):
        long.validate_serve_contract(duplicate, env, evidence_dir="evidence")

    bad_graph = list(command)
    index = bad_graph.index("--compilation-config")
    compilation = json.loads(bad_graph[index + 1])
    compilation["decode_cudagraph_capture_request_sizes"] = [1, 2, 3, 4]
    bad_graph[index + 1] = json.dumps(compilation)
    with pytest.raises(ValueError):
        long.validate_serve_contract(bad_graph, env, evidence_dir="evidence")


@pytest.mark.parametrize(
    "key,value",
    [
        ("VLLM_CDNA2_MINI_PROFILE", "256k-chat"),
        ("VLLM_CDNA2_ENABLE", "0"),
        ("VLLM_CDNA2_PROFILE", "untuned"),
        ("VLLM_USE_RUST_FRONTEND", "1"),
        ("VLLM_CDNA2_EVIDENCE_DIR", ""),
    ],
)
def test_validator_rejects_env_mismatch(key, value):
    command = long.serve_command("256k-shared", 2, "greedy", 25000)
    env = long.serve_env("256k-shared", evidence_dir="evidence")
    env[key] = value
    with pytest.raises(ValueError):
        long.validate_serve_contract(command, env, evidence_dir="evidence")


def test_validator_rejects_missing_pinned_and_forbidden_overrides():
    command = long.serve_command("256k-shared", 2, "greedy", 25000)
    env = long.serve_env("256k-shared", evidence_dir="evidence")
    for key in long.FORBIDDEN_SERVER_ENV:
        bad = dict(env)
        bad[key] = "1"
        with pytest.raises(ValueError, match="Forbidden"):
            long.validate_serve_contract(command, bad, evidence_dir="evidence")
    for key in long.PINNED_SERVER_ENV:
        bad = dict(env)
        bad.pop(key)
        with pytest.raises(ValueError, match="pinned"):
            long.validate_serve_contract(command, bad, evidence_dir="evidence")
    bad = dict(env)
    bad.pop(long.PROFILE_ENV)
    with pytest.raises(ValueError, match=long.PROFILE_ENV):
        long.validate_serve_contract(command, bad, evidence_dir="evidence")
    with pytest.raises(ValueError, match="evidence directory"):
        long.validate_serve_contract(command, env, evidence_dir="other")


def test_recipe_tokens_and_digest_are_deterministic():
    recipe = long.PromptRecipe(seed=42, length=16, markers=((2, 7), (15, 199999)))
    tokens = long.recipe_tokens(recipe)
    assert tokens == list(long.iter_recipe_tokens(recipe))
    assert len(tokens) == 16
    assert tokens[2] == 7 and tokens[15] == 199999
    assert all(0 <= token < long.VOCAB_SIZE for token in tokens)
    plain = long.recipe_tokens(long.PromptRecipe(seed=42, length=16))
    assert [token for i, token in enumerate(plain) if i not in (2, 15)] == [
        token for i, token in enumerate(tokens) if i not in (2, 15)
    ]
    assert tokens == long.recipe_tokens(long.PromptRecipe(seed=42, length=16, markers=((15, 199999), (2, 7))))
    digest = long.recipe_digest(recipe)
    manual = hashlib.sha256(b"".join(struct.pack("<I", token) for token in tokens)).hexdigest()
    assert digest == manual == long.recipe_digest(recipe, chunk_tokens=3)
    other = long.PromptRecipe(seed=43, length=16, markers=((2, 7), (15, 199999)))
    assert long.recipe_digest(other) != digest
    changed = long.PromptRecipe(seed=42, length=16, markers=((2, 8), (15, 199999)))
    assert long.recipe_digest(changed) != digest
    summary = long.recipe_summary(recipe)
    assert summary["prompt_sha256"] == digest
    assert long.recipe_from_summary(summary) == recipe
    _no_prompt_arrays(summary)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1, "length": 4},
        {"seed": True, "length": 4},
        {"seed": 2**31, "length": 4},
        {"seed": 1, "length": 0},
        {"seed": 1, "length": True},
        {"seed": 1, "length": mini_profiles.POSITION_LIMIT + 1},
        {"seed": 1, "length": 4, "kind": "missing"},
        {"seed": 1, "length": 4, "markers": ((4, 7),)},
        {"seed": 1, "length": 4, "markers": ((-1, 7),)},
        {"seed": 1, "length": 4, "markers": ((0, 7), (0, 8))},
        {"seed": 1, "length": 4, "markers": ((0, long.VOCAB_SIZE),)},
        {"seed": 1, "length": 4, "markers": ((0,),)},
        {"seed": 1, "length": 4, "markers": "bad"},
    ],
)
def test_invalid_recipes_reject(kwargs):
    with pytest.raises(ValueError):
        long.PromptRecipe(**kwargs)


def test_large_recipe_digest_streams_without_materializing(monkeypatch):
    profile = mini_profiles.profile("256k-shared")
    length = profile.input_tokens + profile.suffix_tokens
    recipe = long.PromptRecipe(
        seed=17,
        length=length,
        markers=((0, 123), (length - 1, 456)),
    )
    monkeypatch.setattr(long, "recipe_tokens", lambda value: pytest.fail("materialized prompt"))
    digest = long.recipe_digest(recipe, chunk_tokens=4096)
    assert len(digest) == 64
    assert digest == long.recipe_digest(recipe, chunk_tokens=4096)
    summary = long.PromptRecipe(seed=17, length=length, markers=recipe.markers).summary()
    assert summary["length"] == 262656
    assert "prompt_token_ids" not in summary


def test_request_summary_records_recipe_digest_and_timings_only(monkeypatch):
    recipe = long.PromptRecipe(seed=9, length=32, markers=((1, 55),))
    monkeypatch.setattr(long, "recipe_tokens", lambda value: pytest.fail("materialized prompt"))
    summary = long.request_summary(
        recipe,
        cap=8,
        start=10.0,
        first=10.5,
        last=11.5,
        end=12.0,
        output_tokens=8,
        finish_reason="length",
    )
    assert summary["prompt_sha256"] == long.recipe_digest(recipe)
    assert summary["prompt_tokens"] == 32
    assert summary["completion_tokens"] == 8
    assert summary["timings"]["ttft_s"] == 0.5
    assert summary["timings"]["elapsed_s"] == 2.0
    assert summary["timings"]["decode_tps"] == 7.0
    _no_prompt_arrays(summary)
    assert "prompt" not in summary and "output" not in summary
    one = long.request_summary(
        recipe, cap=1, start=0, first=0.25, last=0.25, end=0.5, output_tokens=1, finish_reason=None
    )
    assert one["timings"]["decode_tps"] is None


@pytest.mark.parametrize(
    "change",
    [
        {"cap": 0},
        {"cap": True},
        {"output_tokens": 9},
        {"output_tokens": -1},
        {"start": -1.0},
        {"first": float("nan")},
        {"last": "1"},
        {"first": 0.1, "start": 1.0},
        {"last": 2.0, "end": 1.5},
        {"finish_reason": 7},
        {"status": ""},
    ],
)
def test_invalid_request_summary_rejects(change):
    kwargs = dict(
        recipe=long.PromptRecipe(seed=9, length=8),
        cap=8,
        start=0.0,
        first=0.5,
        last=1.0,
        end=1.5,
        output_tokens=8,
        finish_reason="length",
        status="complete",
    )
    kwargs.update(change)
    with pytest.raises(ValueError):
        long.request_summary(**kwargs)


@pytest.mark.parametrize("name", ["256k-chat", "256k-shared"])
def test_request_geometry_producer_and_reader_boundaries(name):
    profile = mini_profiles.profile(name)
    producer = long.prompt_limit(name, "producer")
    reader = long.prompt_limit(name, "reader")
    assert producer == profile.input_tokens + profile.suffix_tokens
    assert reader == profile.input_tokens + 32
    accepted = long.validate_request_geometry(
        name,
        input_tokens=profile.input_tokens,
        suffix_tokens=profile.suffix_tokens,
        reply_tokens=profile.reply_tokens,
        role="producer",
    )
    assert accepted["prompt_tokens"] == producer
    assert accepted["total_tokens"] == profile.max_model_len
    assert (
        long.validate_request_geometry(
            name, prompt_tokens=producer, reply_tokens=profile.reply_tokens, role="producer"
        )["prompt_tokens"]
        == producer
    )
    assert (
        long.validate_request_geometry(
            name, prompt_tokens=reader, reply_tokens=profile.reply_tokens, role="reader"
        )["prompt_tokens"]
        == reader
    )
    assert (
        long.validate_request_geometry(
            name,
            input_tokens=profile.input_tokens,
            suffix_tokens=32,
            reply_tokens=profile.reply_tokens,
            role="reader",
        )["prompt_tokens"]
        == reader
    )
    # A reader prompt also fits the generic producer/request limit.
    assert (
        long.validate_request_geometry(name, prompt_tokens=reader, reply_tokens=profile.reply_tokens)[
            "prompt_tokens"
        ]
        == reader
    )
    with pytest.raises(ValueError):
        long.validate_request_geometry(name, prompt_tokens=producer + 1, reply_tokens=profile.reply_tokens)
    with pytest.raises(ValueError):
        long.validate_request_geometry(
            name, prompt_tokens=reader + 1, reply_tokens=profile.reply_tokens, role="reader"
        )
    with pytest.raises(ValueError):
        long.validate_request_geometry(
            name, input_tokens=profile.input_tokens + 1, suffix_tokens=0, reply_tokens=profile.reply_tokens
        )
    with pytest.raises(ValueError):
        long.validate_request_geometry(
            name,
            input_tokens=profile.input_tokens,
            suffix_tokens=profile.suffix_tokens + 1,
            reply_tokens=profile.reply_tokens,
        )
    with pytest.raises(ValueError):
        long.validate_request_geometry(name, prompt_tokens=producer, reply_tokens=profile.reply_tokens + 1)
    with pytest.raises(ValueError):
        long.validate_request_geometry(
            name,
            prompt_tokens=producer,
            reply_tokens=profile.reply_tokens,
            in_flight_tokens=profile.in_flight_tokens + 1,
        )


def test_request_geometry_input_validation():
    with pytest.raises(ValueError):
        long.prompt_limit("256k-shared", "other")
    with pytest.raises(ValueError):
        long.prompt_limit("4k", "producer")
    with pytest.raises(ValueError):
        long.validate_request_geometry("256k-shared")
    with pytest.raises(ValueError):
        long.validate_request_geometry("256k-shared", prompt_tokens=10, input_tokens=10)
    with pytest.raises(ValueError):
        long.validate_request_geometry("256k-shared", prompt_tokens=True)
    with pytest.raises(ValueError):
        long.validate_request_geometry("256k-shared", prompt_tokens=10, reply_tokens=-1)
    with pytest.raises(ValueError):
        long.validate_request_geometry("256k-shared", prompt_tokens=10, in_flight_tokens=-1)
    with pytest.raises(ValueError):
        long.validate_request_geometry("256k-shared", prompt_tokens=10, role="other")


@pytest.mark.parametrize(
    "tp,attn_page,attn_block,attn_token,conv_page,conv_block",
    [
        (1, 131072, 32, 4096, 131072, 8),
        (2, 65536, 32, 2048, 65536, 4),
    ],
)
def test_kv_layout_geometry(tp, attn_page, attn_block, attn_token, conv_page, conv_block):
    geometry = long.kv_layout_geometry(tp)
    if tp == 2:
        assert geometry["full"]["shape"] == [4, 32, 256]
        assert geometry["conv"]["shape"] == [4, 4, 2048]
    assert geometry["full"]["page_bytes"] == attn_page
    assert geometry["local"]["page_bytes"] == attn_page
    assert geometry["draft"]["page_bytes"] == attn_page
    assert geometry["full"]["block_tokens"] == attn_block
    assert geometry["draft"]["block_tokens"] == attn_block
    assert geometry["full"]["bytes_per_token"] == attn_token
    assert geometry["draft"]["bytes_per_token"] == attn_token
    assert geometry["conv"]["page_bytes"] == conv_page
    assert geometry["conv"]["block_tokens"] == conv_block
    assert geometry["conv"]["bytes_per_token"] == 16384
    assert {kind: item["count"] for kind, item in geometry.items()} == {
        "full": 8,
        "local": 40,
        "draft": 3,
        "conv": 48,
    }


def test_kv_capacity_values_and_cautions():
    visible = long.VISIBLE_MEMORY_BYTES
    budget = int(visible * 0.92)
    for name in ("256k-chat", "256k-shared"):
        tp2 = long.kv_capacity(name, 2)
        assert tp2["slots"] == 2
        assert tp2["attention_bytes_per_token"] == 51 * 2048
        assert tp2["conv_bytes_per_slot"] == 48 * 65536
        assert tp2["slot_bytes"] == 51 * 2048 * 262928 + 48 * 65536
        assert tp2["total_bytes"] == tp2["slot_bytes"] * 2
        assert tp2["kv_budget_bytes"] == budget
        assert tp2["fits_budget"] is True and tp2["headroom_bytes"] > 0
        assert 85 < tp2["budget_percent"] < 90
        assert any("TP2 256K×2" in item for item in tp2["cautions"])
        assert long.NO_DEVICE_CLAIM in tp2["cautions"]
        assert tp2["device_claim"] is False
        assert tp2["layout"]["full"]["page_bytes"] == 65536
        assert tp2["layout"]["conv"]["page_bytes"] == 65536
        for kind, shape in (
            ("full", [4, 32, 256]),
            ("local", [4, 32, 256]),
            ("draft", [4, 32, 256]),
            ("conv", [4, 4, 2048]),
        ):
            assert tp2["layout"][kind]["shape"] == shape
            assert tp2["layout"][kind]["count"] == long.KV_CACHE_COUNTS[kind]
        assert {kind: item["count"] for kind, item in tp2["layout"].items()} == {
            "full": 8,
            "local": 40,
            "draft": 3,
            "conv": 48,
        }

    tp1 = long.kv_capacity("256k-shared", 1)
    assert tp1["slots"] == 4
    assert tp1["attention_bytes_per_token"] == 51 * 4096
    assert tp1["conv_bytes_per_slot"] == 48 * 131072
    assert tp1["layout"]["full"]["page_bytes"] == 131072
    assert tp1["layout"]["conv"]["page_bytes"] == 131072
    assert tp1["fits_budget"] is False and tp1["headroom_bytes"] < 0
    assert not any("arithmetic caution (" in item for item in tp1["cautions"])

    assert long.capacity_cautions("256k-shared", 2) == long.kv_capacity("256k-shared", 2)["cautions"]
    with pytest.raises(ValueError):
        long.kv_layout_geometry(4)
    with pytest.raises(ValueError):
        long.kv_layout_geometry(8)


def test_capacity_custom_budget_and_wrappers():
    cautions = long.capacity_cautions("256k-shared", 2, visible_bytes=1)
    assert any("exceeds" in item for item in cautions)
    report = long.kv_capacity("256k-shared", 2)
    profile = mini_profiles.profile("256k-shared")
    assert report["slots"] == profile.slots_for(2)
    assert report["tokens_per_slot"] == profile.max_model_len
    assert "Conservative arithmetic upper bound" in report["cautions"][0]


def _subprocess_env():
    env = os.environ.copy()
    paths = [str(ROOT / "src"), str(ROOT)]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def test_import_is_import_light():
    code = (
        "import sys; "
        "from vllm_cdna2.models.inkling2_mini import mini_long as long; "
        "long.serve_command('256k-shared', 2, 'greedy', 24000); "
        "long.recipe_digest(long.PromptRecipe(seed=1, length=8)); "
        "long.kv_capacity('256k-shared', 2, slots=2); "
        "assert not any(m in sys.modules for m in ('torch', 'vllm', 'transformers'))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_long_image_target_is_separate_from_text():
    target = long.image_target_contract(23456, base_env={"VLLM_MAX_IMAGE_PIXELS": "999999"})
    assert target["env"]["VLLM_MAX_IMAGE_PIXELS"] == "409600"
    argv = target["command"]
    assert "--speculative-config" not in argv
    assert _flag(argv, "--mm-processor-cache-gb") == "0"
    assert json.loads(_flag(argv, "--limit-mm-per-prompt")) == {"image": dict(count=1, width=640, height=640)}
    text = long.serve_contract("256k-chat", 1, "probabilistic", 23456)
    original = text["command"]
    assert _flag(original, "--limit-mm-per-prompt") == '{"image":0}'
    assert "VLLM_MAX_IMAGE_PIXELS" not in text["env"]
    expected = original[: original.index("--speculative-config")]
    expected[expected.index("--limit-mm-per-prompt") + 1] = _flag(argv, "--limit-mm-per-prompt")
    assert argv == expected + ["--mm-processor-cache-gb", "0", "--middleware", long.IMAGE_ADMISSION]
    with pytest.raises(ValueError):
        long.validate_serve_contract(argv, target["env"])
    with pytest.raises(ValueError):
        long.image_target_contract(True)


@pytest.mark.parametrize("width,height,span", [(41, 81, 7), (480, 320, 97), (640, 640, 257)])
def test_long_image_history(width, height, span):
    offset = 4094
    ids = [42] * offset + [200005] + [200054] * (span - 1) + [42] * (262144 - offset - span + 512)
    params = dict(width=width, height=height, suffix_tokens=512, reply_tokens=256)
    record = long.validate_image_prompt(ids, **params)
    assert record["total_tokens"] == 262928 and record["in_flight_tokens"] == 16
    assert record["text_tokens"] == 262144 - span and record["image_tokens"] == span
    assert record["image_offset"] == offset
    with pytest.raises(ValueError, match="input tokens"):
        long.validate_image_prompt(ids + [42], **params)
    for change in (
        dict(width=641),
        dict(height=True),
        dict(suffix_tokens=513),
        dict(reply_tokens=257),
        dict(reply_tokens=0),
    ):
        with pytest.raises(ValueError):
            long.validate_image_prompt(ids, **(params | change))


def test_long_image_rejects_bad_expansion():
    marker, pad = 200005, 200054
    for ids in ([marker], [marker, marker, pad, pad], [marker, pad, 42, pad, 42], [marker, pad, pad]):
        with pytest.raises(ValueError):
            long.validate_image_prompt(ids, width=41, height=40, suffix_tokens=1, reply_tokens=1)
