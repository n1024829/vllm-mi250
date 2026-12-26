"""Offline Mini DSpark Phase 2 profile, admission and draft-branch contracts."""

import dataclasses
import sys
from types import SimpleNamespace as NS

import pytest

from vllm_cdna2 import serve
from vllm_cdna2.catalog import MINI, models
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint
from vllm_cdna2.models.inkling2_mini import mini_profiles
from vllm_cdna2.plugin import METHOD


@pytest.mark.parametrize(
    "name,length,inputs,suffix,reply,inflight,batch,prefix,retention,replay,slots",
    [
        ("4k", 4096, 4096, 0, 0, 0, 512, False, None, None, {1: 4, 2: 4, 4: 4, 8: 4}),
        (
            "256k-chat",
            262928,
            262144,
            512,
            256,
            16,
            4096,
            True,
            0,
            None,
            {1: 2, 2: 2, 4: 4, 8: 4},
        ),
        (
            "256k-shared",
            262928,
            262144,
            512,
            256,
            16,
            4096,
            True,
            16384,
            262144,
            {1: 4, 2: 2, 4: 4, 8: 4},
        ),
        (
            "512k-chat",
            525072,
            524288,
            512,
            256,
            16,
            4096,
            True,
            0,
            None,
            {1: 4, 2: 1, 4: 4, 8: 4},
        ),
        (
            "512k-shared",
            525072,
            524288,
            512,
            256,
            16,
            4096,
            True,
            16384,
            524288,
            {1: 4, 2: 1, 4: 4, 8: 4},
        ),
        (
            "1m-chat",
            1048576,
            1047776,
            512,
            256,
            32,
            4096,
            True,
            0,
            None,
            {1: 2, 2: 1, 4: 2, 8: 2},
        ),
        (
            "1m-shared",
            1048576,
            1047776,
            512,
            256,
            32,
            4096,
            True,
            16384,
            1047776,
            {1: 2, 2: 1, 4: 2, 8: 2},
        ),
    ],
)
def test_profile_geometry(
    name, length, inputs, suffix, reply, inflight, batch, prefix, retention, replay, slots
):
    profile = mini_profiles.profile(name)
    assert profile.max_model_len == length
    assert (profile.input_tokens, profile.suffix_tokens, profile.reply_tokens) == (
        inputs,
        suffix,
        reply,
    )
    assert profile.in_flight_tokens == inflight
    assert profile.batch_tokens == batch
    assert profile.prefix_caching is prefix
    assert profile.retention_interval == retention
    assert profile.replay_boundary == replay
    assert profile.allowed_tp == (1, 2, 4, 8)
    for tp, expected in slots.items():
        assert profile.slots_for(tp) == expected
    if name == "4k":
        assert profile.input_tokens == profile.max_model_len
    else:
        assert inputs + suffix + reply + inflight == length
        assert profile.replay_prompt_tokens == (None if replay is None else inputs + suffix)
    if name.startswith("256k"):
        assert profile.implicit_tp == (1,)
        assert not profile.candidate
    elif name == "4k":
        assert profile.implicit_tp == (1, 2, 4, 8)
        assert not profile.candidate
    else:
        assert profile.implicit_tp == ()
        assert profile.candidate
    if name.startswith("1m"):
        assert profile.max_model_len == profile.position_limit == 1048576
        assert "1,048,576-token input" in profile.caveat
        assert profile.input_tokens < profile.max_model_len
    else:
        assert profile.max_model_len < profile.position_limit


def test_profile_lookup_and_selection(monkeypatch):
    monkeypatch.delenv(mini_profiles.PROFILE_ENV, raising=False)
    assert mini_profiles.selected_profile() is None
    assert mini_profiles.profile("512k-shared") is mini_profiles.PROFILES["512k-shared"]
    with pytest.raises(ValueError, match="Unknown Mini DSpark profile"):
        mini_profiles.profile("missing")
    monkeypatch.setenv(mini_profiles.PROFILE_ENV, "missing")
    with pytest.raises(ValueError, match=mini_profiles.PROFILE_ENV):
        mini_profiles.selected_profile()
    monkeypatch.setenv(mini_profiles.PROFILE_ENV, "")
    with pytest.raises(ValueError, match=mini_profiles.PROFILE_ENV):
        mini_profiles.selected_profile()
    monkeypatch.setenv(mini_profiles.PROFILE_ENV, "1m-shared")
    assert mini_profiles.selected_profile().name == "1m-shared"


@pytest.mark.parametrize(
    "change",
    [
        {"max_model_len": 1048577},
        {"input_tokens": 524287},
        {"suffix_tokens": 513},
        {"in_flight_tokens": 0},
        {"slots": 0},
        {"batch_tokens": 0},
        {"batch_tokens": 525073},
        {"allowed_tp": (3,)},
        {"implicit_tp": (4,)},
        {"retention_interval": 16383},
        {"retention_interval": 0},
        {"replay_boundary": 524287},
        {"replay_boundary": None},
        {"prefix_caching": False},
        {"async_scheduling": False},
        {"gpu_memory_utilization": 1.2},
        {"caveat": ""},
    ],
)
def test_invalid_profile_rejects(change):
    base = mini_profiles.profile("512k-shared")
    with pytest.raises(ValueError):
        dataclasses.replace(base, **change)


def test_invalid_4k_and_1m_profiles_reject():
    base = mini_profiles.profile("4k")
    for change in (
        {"suffix_tokens": 1},
        {"prefix_caching": True, "retention_interval": 0},
        {"async_scheduling": True, "async_depth": 2},
        {"replay_boundary": 4096},
    ):
        with pytest.raises(ValueError):
            dataclasses.replace(base, **change)
    one_m = mini_profiles.profile("1m-shared")
    with pytest.raises(ValueError, match="caveat"):
        dataclasses.replace(one_m, caveat=None)
    with pytest.raises(ValueError, match="position limit"):
        dataclasses.replace(one_m, max_model_len=1048577)
    assert mini_profiles.profile("1m-shared").slots_for(2) == 1
    with pytest.raises(ValueError, match="TP"):
        mini_profiles.profile("1m-shared").slots_for(3)


def test_profile_admission_gating(monkeypatch):
    monkeypatch.delenv(mini_profiles.PROFILE_ENV, raising=False)
    assert mini_profiles.allows_tp(4096, 1)
    assert mini_profiles.allows_tp(4096, 2)
    assert mini_profiles.allows_tp(4096, 4)
    assert mini_profiles.allows_tp(4096, 8)
    assert mini_profiles.allows_tp(262928, 1)
    for length, tp in (
        (262928, 2),
        (262928, 4),
        (262928, 8),
        (525072, 1),
        (525072, 2),
        (525072, 4),
        (525072, 8),
        (1048576, 1),
        (1048576, 2),
        (1048576, 4),
        (1048576, 8),
    ):
        assert not mini_profiles.allows_tp(length, tp)
    assert not mini_profiles.allows_tp(500000, 1)
    assert not mini_profiles.allows_tp(4096, 3)
    monkeypatch.setenv(mini_profiles.PROFILE_ENV, "512k-shared")
    assert mini_profiles.allows_tp(525072, 2)
    assert mini_profiles.allows_tp(525072, 4)
    assert not mini_profiles.allows_tp(262928, 1)
    monkeypatch.setenv(mini_profiles.PROFILE_ENV, "1m-shared")
    assert mini_profiles.allows_tp(1048576, 2)
    assert mini_profiles.allows_tp(1048576, 8)
    monkeypatch.setenv(mini_profiles.PROFILE_ENV, "256k-chat")
    assert mini_profiles.allows_tp(262928, 2)
    assert mini_profiles.allows_tp(262928, 4)
    assert not mini_profiles.allows_tp(525072, 4)


def _spec(tmp_path, length, tp, sampler):
    c = dspark.profile()
    hf = NS(
        **c,
        architectures=[dspark.ARCH],
        is_causal=False,
        sample_from_anchor=False,
        draft_block_size=8,
        dspark_block_size=7,
    )
    model = str(tmp_path)
    parallel = NS(
        tensor_parallel_size=tp,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    target = NS(
        model=model,
        quantization=METHOD,
        max_model_len=length,
        logits_processors=None,
        hf_config=NS(model_type="inkling2_loop", text_config=NS(num_loop_passes=3)),
    )
    draft = NS(
        model=model,
        max_model_len=length,
        hf_config=hf,
        dtype="bfloat16",
        quantization=None,
        quantization_config=None,
    )
    return NS(
        model=model,
        method="dspark",
        custom_method=None,
        draft_sample_method=sampler,
        use_local_argmax_reduction=False,
        num_speculative_tokens=7,
        rejection_sample_method="standard",
        enable_adaptive_verification=False,
        prefill_context_kv_only=False,
        kv_cache_dtype="bfloat16",
        quantization=None,
        draft_tensor_parallel_size=tp,
        target_parallel_config=parallel,
        target_model_config=target,
        draft_model_config=draft,
        draft_load_config=None,
        attention_backend=None,
    )


def _config(spec, profile, tp, *, slots=None, batch=None, retention=None, scheduler_cls=None):
    model = spec.target_model_config
    model.dtype = "bfloat16"
    model.hf_config = NS(
        model_type="inkling2_loop",
        text_config=NS(
            **models()[MINI]["config"]["text_config"],
            loop_core_layers=range(6, 18),
            loop_share_cache=False,
            num_loop_passes=3,
        ),
    )
    sched = NS(
        scheduler_cls=profile.scheduler_cls if scheduler_cls is None else scheduler_cls,
        async_scheduling=profile.async_scheduling,
        async_scheduling_depth=profile.async_depth,
        enable_chunked_prefill=True,
        max_num_seqs=profile.slots_for(tp) if slots is None else slots,
        max_num_batched_tokens=profile.batch_tokens if batch is None else batch,
        max_num_scheduled_tokens=(None if profile.scheduler_cls is not None else profile.batch_tokens),
        long_prefill_token_threshold=profile.long_prefill_threshold,
        long_prefill_token_threshold_adaptive=False,
    )
    cache = NS(
        enable_prefix_caching=profile.prefix_caching,
        block_size=32,
        cache_dtype="bfloat16",
        prefix_cache_retention_interval=(
            0 if profile.retention_interval is None else profile.retention_interval
        )
        if retention is None
        else retention,
    )
    if profile.gpu_memory_utilization is not None:
        cache.gpu_memory_utilization = profile.gpu_memory_utilization
    return NS(
        speculative_config=spec,
        model_config=model,
        parallel_config=spec.target_parallel_config,
        scheduler_config=sched,
        cache_config=cache,
        load_config=NS(load_format="safetensors", model_loader_extra_config={}),
    )


def _patch_target(monkeypatch):
    capture = (5, 23, 41, 48)
    monkeypatch.setitem(
        sys.modules,
        "vllm_cdna2.models.inkling2_mini.dspark_config",
        NS(get_eagle3_aux_layers_from_config=lambda spec: capture),
    )
    monkeypatch.setattr("vllm_cdna2.catalog.checkpoint_check", lambda path, hash_weights: [])
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group: [])


@pytest.mark.parametrize(
    "name,tp,sampler",
    [
        ("256k-chat", 2, "probabilistic"),
        ("256k-chat", 4, "probabilistic"),
        ("256k-chat", 8, "probabilistic"),
        ("256k-shared", 2, "greedy"),
        ("256k-shared", 4, "greedy"),
        ("256k-shared", 8, "probabilistic"),
        ("512k-chat", 2, "probabilistic"),
        ("512k-chat", 4, "probabilistic"),
        ("512k-shared", 2, "greedy"),
        ("512k-shared", 4, "greedy"),
        ("512k-shared", 8, "probabilistic"),
        ("1m-chat", 2, "probabilistic"),
        ("1m-chat", 4, "probabilistic"),
        ("1m-shared", 2, "greedy"),
        ("1m-shared", 4, "greedy"),
        ("1m-shared", 8, "probabilistic"),
    ],
)
def test_candidate_profiles_admission(monkeypatch, tmp_path, name, tp, sampler):
    monkeypatch.delenv(mini_profiles.PROFILE_ENV, raising=False)
    profile = mini_profiles.profile(name)
    _patch_target(monkeypatch)
    spec = _spec(tmp_path, profile.max_model_len, tp, sampler)
    capture = (5, 23, 41, 48)
    with pytest.raises(ValueError):
        joint.validate_draft(spec, capture)
    with pytest.raises(ValueError):
        joint.configure_admission(spec)
    monkeypatch.setenv(mini_profiles.PROFILE_ENV, name)
    joint.configure_draft(spec, "TRITON_ATTN")
    joint.validate_draft(spec, capture)
    joint.configure_admission(spec)
    config = _config(spec, profile, tp)
    joint.validate_target(config)
    if profile.scheduler_cls is None:
        assert joint.validate_chats(config) is profile
        with pytest.raises(ValueError):
            joint.validate_shared(config)
    else:
        assert joint.validate_shared(config) is profile
        with pytest.raises(ValueError):
            joint.validate_chats(config)
    for obj, key, bad in (
        (config.scheduler_config, "max_num_seqs", profile.slots_for(tp) + 1),
        (config.scheduler_config, "max_num_batched_tokens", profile.batch_tokens * 2),
        (config.cache_config, "prefix_cache_retention_interval", 8192),
        (config.model_config, "max_model_len", profile.max_model_len - 16),
        (joint, "ARM", "int8"),
    ):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setattr(obj, key, bad)
            joint.validate_target(config)


@pytest.mark.parametrize("name,sampler", [("256k-shared", "greedy"), ("256k-chat", "probabilistic")])
def test_existing_tp1_long_regression(monkeypatch, tmp_path, name, sampler):
    monkeypatch.delenv(mini_profiles.PROFILE_ENV, raising=False)
    profile = mini_profiles.profile(name)
    _patch_target(monkeypatch)
    spec = _spec(tmp_path, profile.max_model_len, 1, sampler)
    joint.configure_draft(spec, "TRITON_ATTN")
    joint.validate_draft(spec, (5, 23, 41, 48))
    joint.configure_admission(spec)
    joint.validate_target(_config(spec, profile, 1))


@pytest.mark.parametrize("length", [525072, 1048576])
def test_candidate_tp1_needs_explicit_profile(monkeypatch, tmp_path, length):
    monkeypatch.delenv(mini_profiles.PROFILE_ENV, raising=False)
    _patch_target(monkeypatch)
    spec = _spec(tmp_path, length, 1, "greedy")
    with pytest.raises(ValueError):
        joint.validate_draft(spec, (5, 23, 41, 48))
    with pytest.raises(ValueError):
        joint.configure_admission(spec)
    monkeypatch.setenv(mini_profiles.PROFILE_ENV, "256k-shared")
    with pytest.raises(ValueError):
        joint.validate_draft(spec, (5, 23, 41, 48))


class DraftManager:
    def __init__(self, calls, **overrides):
        self.calls = calls
        self.block_size = 32
        self.cache_hit_alignment_tokens = 32
        self.retention_interval = 16384
        self.enable_caching = True
        self.dcp_world_size = 1
        self.manager_config = NS(params=NS(sliding_window=1024))
        for key, value in overrides.items():
            setattr(self, key, value)
        self.cache_blocks = self.original

    def original(self, request, num_tokens, retention_interval=None, *, replay_boundaries):
        self.calls.append((request.num_prompt_tokens, num_tokens, retention_interval, replay_boundaries))
        return replay_boundaries


class OtherManager:
    pass


def _coordinator(calls, manager_overrides=None):
    manager = DraftManager(calls, **(manager_overrides or {}))
    return NS(single_type_managers=[manager, OtherManager()]), manager


@pytest.mark.parametrize(
    "profile_name,boundary,prompt",
    [
        ("256k-shared", 262144, 262144 + 512),
        ("512k-shared", 524288, 524288 + 512),
        ("1m-shared", 1047776, 1047776 + 512),
    ],
)
def test_retain_draft_history_profile_boundaries(monkeypatch, profile_name, boundary, prompt):
    monkeypatch.delenv(mini_profiles.PROFILE_ENV, raising=False)
    calls = []
    coordinator, _ = _coordinator(calls)
    profile = mini_profiles.profile(profile_name)
    assert joint.retain_draft_history(coordinator, DraftManager, profile=profile) == 1
    manager = coordinator.single_type_managers[0]
    request = NS(num_prompt_tokens=prompt)
    existing = (64, 128)
    result = manager.cache_blocks(
        request, 16, retention_interval=profile.retention_interval, replay_boundaries=existing
    )
    assert result == (64, 128, boundary)
    assert existing == (64, 128)
    assert calls == [(prompt, 16, profile.retention_interval, (64, 128, boundary))]
    # Another request on the same manager, including an edited/rolled-back
    # boundary list or a refilled slot, must not inherit earlier state.
    rollback = (boundary - 32,)
    result = manager.cache_blocks(
        request, 32, retention_interval=profile.retention_interval, replay_boundaries=rollback
    )
    assert result == (boundary - 32, boundary)
    other = NS(num_prompt_tokens=prompt + 32)
    result = manager.cache_blocks(
        other, 32, retention_interval=profile.retention_interval, replay_boundaries=()
    )
    assert result == ()
    assert len(calls) == 3


def test_retain_draft_history_derivation_and_validation(monkeypatch):
    monkeypatch.delenv(mini_profiles.PROFILE_ENV, raising=False)
    calls = []
    coordinator, manager = _coordinator(calls)
    assert joint.retain_draft_history(coordinator, DraftManager) == 1
    result = manager.cache_blocks(
        NS(num_prompt_tokens=262144 + 512), 8, retention_interval=16384, replay_boundaries=()
    )
    assert result == (262144,)

    calls.clear()
    coordinator, manager = _coordinator(calls)
    assert joint.retain_draft_history(coordinator, DraftManager, "512k-shared") == 1
    result = manager.cache_blocks(
        NS(num_prompt_tokens=524288 + 512), 8, retention_interval=16384, replay_boundaries=()
    )
    assert result == (524288,)

    calls.clear()
    coordinator, manager = _coordinator(calls)
    assert joint.retain_draft_history(coordinator, DraftManager, 524288) == 1
    result = manager.cache_blocks(
        NS(num_prompt_tokens=524288 + 512), 8, retention_interval=16384, replay_boundaries=()
    )
    assert result == (524288,)

    monkeypatch.setenv(mini_profiles.PROFILE_ENV, "1m-shared")
    calls.clear()
    coordinator, manager = _coordinator(calls)
    assert joint.retain_draft_history(coordinator, DraftManager) == 1
    result = manager.cache_blocks(
        NS(num_prompt_tokens=1047776 + 512), 8, retention_interval=16384, replay_boundaries=()
    )
    assert result == (1047776,)

    monkeypatch.setenv(mini_profiles.PROFILE_ENV, "1m-chat")
    coordinator, manager = _coordinator(calls)
    with pytest.raises(ValueError, match="replay|branch"):
        joint.retain_draft_history(coordinator, DraftManager)
    monkeypatch.delenv(mini_profiles.PROFILE_ENV, raising=False)

    for bad in (0, 12345, 262144 + 32, -262144, True):
        coordinator, _ = _coordinator(calls)
        with pytest.raises(ValueError):
            joint.retain_draft_history(coordinator, DraftManager, replay_boundary=bad)
    for profile in ("256k-chat", "4k", "missing"):
        coordinator, _ = _coordinator(calls)
        with pytest.raises(ValueError):
            joint.retain_draft_history(coordinator, DraftManager, profile=profile)
    coordinator, _ = _coordinator(calls)
    with pytest.raises(ValueError, match="boundary"):
        joint.retain_draft_history(coordinator, DraftManager, "512k-shared", replay_boundary=262144)
    with pytest.raises(ValueError):
        joint.retain_draft_history(coordinator, DraftManager, object())


@pytest.mark.parametrize(
    "overrides",
    [
        {"block_size": 16},
        {"cache_hit_alignment_tokens": 64},
        {"retention_interval": 0},
        {"enable_caching": False},
        {"manager_config": NS(params=NS(sliding_window=2048))},
        {"dcp_world_size": 2},
    ],
)
def test_retain_draft_history_rejects_wrong_geometry(monkeypatch, overrides):
    monkeypatch.delenv(mini_profiles.PROFILE_ENV, raising=False)
    calls = []
    coordinator, _ = _coordinator(calls, overrides)
    with pytest.raises(ValueError, match="geometry"):
        joint.retain_draft_history(coordinator, DraftManager, profile="256k-shared")
    assert calls == []


def test_retain_draft_history_rejects_missing_managers(monkeypatch):
    monkeypatch.delenv(mini_profiles.PROFILE_ENV, raising=False)
    coordinator = NS(single_type_managers=[OtherManager()])
    with pytest.raises(ValueError, match="geometry"):
        joint.retain_draft_history(coordinator, DraftManager, profile="256k-shared")


def test_retain_draft_history_wraps_multiple_managers(monkeypatch):
    monkeypatch.delenv(mini_profiles.PROFILE_ENV, raising=False)
    calls = []
    first = DraftManager(calls)
    second = DraftManager(calls)
    coordinator = NS(single_type_managers=[first, second, OtherManager()])
    assert joint.retain_draft_history(coordinator, DraftManager, profile="512k-shared") == 2
    request = NS(num_prompt_tokens=524288 + 512)
    assert first.cache_blocks(request, 8, retention_interval=16384, replay_boundaries=()) == (524288,)
    assert second.cache_blocks(request, 8, retention_interval=16384, replay_boundaries=(32,)) == (
        32,
        524288,
    )
    assert len(calls) == 2


def test_retain_draft_history_rejects_selected_profile_mismatch(monkeypatch):
    monkeypatch.setenv(mini_profiles.PROFILE_ENV, "1m-shared")
    calls = []
    coordinator, _ = _coordinator(calls)
    with pytest.raises(ValueError, match="does not match"):
        joint.retain_draft_history(coordinator, DraftManager, profile="512k-shared")
    with pytest.raises(ValueError, match="boundary"):
        joint.retain_draft_history(coordinator, DraftManager, replay_boundary=524288)


def test_serve_constants_follow_profiles():
    assert serve.MINI_256K == mini_profiles.profile("256k-chat").max_model_len == 262928
    assert serve.MINI_CHAT_INPUT == mini_profiles.profile("256k-chat").input_tokens == 262144
    assert serve.MINI_1M == mini_profiles.profile("1m-shared").max_model_len == 1048576
    assert joint.SHARED_WINDOW == mini_profiles.profile("256k-shared").max_model_len
    assert joint.LONG == 262144 + 512 + 256
    assert joint.CHAT_SLOTS == 2 and joint.CHAT_BATCH == 4096 and joint.CHAT_CONTENDED == 64
