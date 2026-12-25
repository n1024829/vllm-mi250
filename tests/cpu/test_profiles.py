from types import SimpleNamespace as NS

import pytest

from vllm_cdna2 import plugin, runtime
from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint


@pytest.mark.parametrize(
    "name,warps,projection", [("default", 2, "lut-32x128+lut-32x64"), ("untuned", 4, "grouped")]
)
def test_profile(monkeypatch, name, warps, projection):
    monkeypatch.setenv("VLLM_CDNA2_PROFILE", name)
    monkeypatch.delenv("VLLM_CDNA2_FUSION", raising=False)
    tuning = runtime.profile()
    assert tuning.warps == warps and tuning.projection == projection
    assert tuning.fusion is None
    assert runtime.linear_settings().get((0, 8600, 2304)) == ((32, 2, False) if name == "default" else None)


@pytest.mark.parametrize("first,second", [("default", "untuned"), ("untuned", "default")])
def test_switch_profiles_without_reset(monkeypatch, first, second):
    monkeypatch.delenv("VLLM_CDNA2_FUSION", raising=False)
    monkeypatch.setenv("VLLM_CDNA2_PROFILE", first)
    from vllm_cdna2.kernels.common import attention

    names = (
        "rel_attention",
        "rel_decode_attention",
        "plan_decode_attention",
        "plan_target_decode_attention",
        "gated_rel_attention",
        "gate_sink",
        "block_decode_attention",
        "compute_log_scaling_tau",
    )
    calls = {name: getattr(attention, name) for name in names}
    for module, factor in (("parity", 2), ("untuned", 4)):
        reader = NS(**{name: lambda x, *, y, f=factor, n=name: (n, f * x + y) for name in names})
        monkeypatch.setattr(attention, module, reader, raising=False)

    for name in (first, second, first):
        monkeypatch.setenv("VLLM_CDNA2_PROFILE", name)
        tuned = name == "default"
        settings = runtime.linear_settings()
        if tuned:
            assert settings[0, 8600, 2304] == (32, 2, False)
        else:
            assert settings == {}
        assert attention.attention is (attention.parity if tuned else attention.untuned)
        for op, call in calls.items():
            assert call(3, y=1) == (op, 7 if tuned else 13)

    monkeypatch.setenv("VLLM_CDNA2_PROFILE", "invalid")
    for resolve in (runtime.linear_settings, attention.gate_sink):
        with pytest.raises(ValueError, match="VLLM_CDNA2_PROFILE"):
            resolve()


@pytest.mark.parametrize("flag", ["A", "B", "activation"])
def test_only_explicit_experiments(monkeypatch, flag):
    monkeypatch.setenv("VLLM_CDNA2_FUSION", flag)
    monkeypatch.setenv("VLLM_CDNA2_PROFILE", "default")
    assert runtime.profile().fusion == flag
    monkeypatch.setenv("VLLM_CDNA2_PROFILE", "untuned")
    with pytest.raises(ValueError):
        runtime.profile()


def test_disabled_is_inert(monkeypatch):
    monkeypatch.setenv("VLLM_CDNA2_ENABLE", "0")
    monkeypatch.setenv("VLLM_CDNA2_NANO", "1")
    monkeypatch.setenv("VLLM_CDNA2_PROFILE", "invalid")
    monkeypatch.setattr(plugin, "_register", lambda: pytest.fail("unexpected plugin registration"))
    plugin.register()
    monkeypatch.setenv("VLLM_CDNA2_ENABLE", "1")
    with pytest.raises(ValueError):
        plugin.register()


def test_independent_profile(monkeypatch):
    spec = NS(method="dspark", draft_sample_method="probabilistic")
    sched = NS(
        scheduler_cls=None,
        async_scheduling=True,
        async_scheduling_depth=2,
        enable_chunked_prefill=True,
        max_num_seqs=2,
        max_num_batched_tokens=4096,
        max_num_scheduled_tokens=4096,
        long_prefill_token_threshold=64,
        long_prefill_token_threshold_adaptive=False,
    )
    cache = NS(enable_prefix_caching=True, prefix_cache_retention_interval=0, gpu_memory_utilization=0.92)
    cfg = NS(
        speculative_config=spec,
        model_config=NS(max_model_len=262928),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
        ),
        scheduler_config=sched,
        cache_config=cache,
    )
    assert joint.ARM is None
    joint.validate_chats(cfg)
    for obj, key, bad in (
        (spec, "draft_sample_method", "greedy"),
        (cfg.parallel_config, "tensor_parallel_size", 4),
        (cache, "enable_prefix_caching", False),
        (cache, "prefix_cache_retention_interval", 16384),
        (cache, "gpu_memory_utilization", 0.99),
        (sched, "scheduler_cls", joint.SHARED_SCHEDULER),
        (sched, "max_num_seqs", 4),
        (sched, "max_num_batched_tokens", 128),
        (sched, "async_scheduling_depth", 3),
        (sched, "max_num_scheduled_tokens", 128),
        (sched, "long_prefill_token_threshold", 128),
        (sched, "long_prefill_token_threshold", 0),
        (sched, "long_prefill_token_threshold_adaptive", True),
        (joint, "ARM", "int8"),
    ):
        with monkeypatch.context() as patch, pytest.raises(ValueError, match="independent"):
            patch.setattr(obj, key, bad)
            joint.validate_chats(cfg)


def test_flash_cpu_snapshot():
    from vllm_cdna2.models.mistral5_flash import snapshot

    assert snapshot(draft=True)


def test_package_data():
    from vllm_cdna2.catalog import DATA

    assert (DATA / "dspark-workloads.json").is_file()
    assert (DATA / "nano-upstream.lock.json").is_file()
    assert (DATA.parent / "models/mistral5_nano/LICENSE-SLEEF.txt").is_file()


def test_shared_contract(monkeypatch):
    sampler = "probabilistic"
    assert joint.SHARED_WINDOW == 262928
    model = NS(max_model_len=262928, logits_processors=None)
    spec = NS(
        method="dspark",
        draft_sample_method=sampler,
        target_model_config=model,
        model="mini",
        draft_model_config=NS(model="mini", max_model_len=262928),
        draft_load_config=None,
        target_parallel_config=NS(data_parallel_size=1),
    )
    sched = NS(
        scheduler_cls=joint.SHARED_SCHEDULER,
        async_scheduling=True,
        async_scheduling_depth=2,
        enable_chunked_prefill=True,
        max_num_seqs=4,
        max_num_batched_tokens=4096,
    )
    cache = NS(enable_prefix_caching=True, prefix_cache_retention_interval=16384)
    parallel = NS(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
    )
    cfg = NS(
        speculative_config=spec,
        model_config=model,
        parallel_config=parallel,
        scheduler_config=sched,
        cache_config=cache,
    )
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group: [])
    joint.configure_admission(spec)
    assert model.logits_processors == ([joint.POLICY] if sampler == "probabilistic" else None)
    joint.validate_shared(cfg)
    for obj, key, bad in (
        (joint, "ARM", "int8"),
        (parallel, "tensor_parallel_size", 4),
        (model, "max_model_len", 262912),
        (sched, "scheduler_cls", None),
        (sched, "async_scheduling", False),
        (sched, "async_scheduling_depth", 3),
        (sched, "enable_chunked_prefill", False),
        (sched, "max_num_seqs", 5),
        (sched, "max_num_batched_tokens", 512),
        (cache, "enable_prefix_caching", False),
        (cache, "prefix_cache_retention_interval", 0),
    ):
        with monkeypatch.context() as patch, pytest.raises(ValueError):
            patch.setattr(obj, key, bad)
            joint.validate_shared(cfg)
