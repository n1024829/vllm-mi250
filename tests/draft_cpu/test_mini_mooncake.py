"""Draft CPU admission and rollback tests for Mini Mooncake offload."""

import sys
from types import SimpleNamespace as NS

import pytest

from tests.helpers import mini_mooncake as helper
from vllm_cdna2 import mooncake as contract
from vllm_cdna2.models.inkling2_mini import mini_kv
from vllm_cdna2.models.inkling2_mini import mini_kv_dspark as joint


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in (
        contract.ENV_FLAG,
        joint.ENV,
        "VLLM_CDNA2_MINI_WIDTH",
        "VLLM_CDNA2_MINI_INT8_KV",
        "VLLM_CDNA2_DSPARK_VARIANT",
        "VLLM_CDNA2_DSPARK_FUSION",
        "VLLM_CDNA2_EVIDENCE_DIR",
        "VLLM_CDNA2_CONV_TAIL",
        "VLLM_USE_RUST_FRONTEND",
    ):
        monkeypatch.delenv(name, raising=False)
    capture = (5, 23, 41, 48)
    monkeypatch.setitem(
        sys.modules,
        "vllm_cdna2.models.inkling2_mini.dspark_config",
        NS(get_eagle3_aux_layers_from_config=lambda spec: capture),
    )
    monkeypatch.setattr("vllm_cdna2.catalog.checkpoint_check", lambda path, hash_weights: [])
    monkeypatch.setattr("importlib.metadata.entry_points", lambda group: [])
    monkeypatch.setattr(joint, "ARM", None)


def snapshot(config):
    spec = config.speculative_config
    hf = spec.draft_model_config.hf_config
    return {
        "target_dtype": str(config.model_config.dtype),
        "target_quant": spec.target_model_config.quantization,
        "target_logits": tuple(spec.target_model_config.logits_processors or ()),
        "cache_dtype": config.cache_config.cache_dtype,
        "method": spec.method,
        "tokens": spec.num_speculative_tokens,
        "sampler": spec.draft_sample_method,
        "rejection": spec.rejection_sample_method,
        "spec_kv": spec.kv_cache_dtype,
        "spec_quant": spec.quantization,
        "draft_dtype": str(spec.draft_model_config.dtype),
        "draft_quant": spec.draft_model_config.quantization,
        "draft_arch": tuple(hf.architectures),
        "draft_hidden": hf.hidden_size,
        "draft_layers": hf.num_hidden_layers,
        "draft_local": tuple(hf.local_layer_ids),
        "draft_block": hf.draft_block_size,
        "draft_tokens": hf.dspark_block_size,
        "draft_window": hf.sliding_window_size,
        "draft_targets": tuple(hf.target_layer_ids),
        "draft_bound": hf.max_position_embeddings,
        "draft_markov": (hf.markov_rank, hf.markov_head_type),
        "draft_precision": str(hf.torch_dtype),
        "draft_causal": hf.is_causal,
        "draft_anchor": hf.sample_from_anchor,
        "draft_q_bias": hf.q_bias,
        "draft_o_bias": hf.o_bias,
        "num_lookahead": config.num_lookahead_tokens,
        "num_prefill_lookahead": config.num_prefill_lookahead_tokens,
        "num_hash_lookahead": config.num_hash_lookahead_tokens,
        "spec_projects_context_kv": spec.speculator_config.projects_context_kv,
        "spec_num_lookahead": spec.speculator_config.num_lookahead_tokens,
        "spec_num_hash_lookahead": spec.speculator_config.num_hash_lookahead_tokens,
        "spec_num_prefill_lookahead": spec.speculator_config.num_prefill_lookahead_tokens,
        "spec_draft_kv_depends_on_lookahead": spec.speculator_config.draft_kv_depends_on_lookahead,
    }


def test_default_rejects_transfer_and_opt_in_rolls_back(monkeypatch):
    target = helper.mini_config(depth=0, max_model_len=4096)
    reference = helper.mini_config(depth=0, max_model_len=4096, has_transfer=False)
    assert mini_kv.validate(reference, "1") is None
    assert joint.validate_offload(reference) is None
    assert joint.validate_offload(helper.mini_config(depth=7, max_model_len=4096, has_transfer=False)) is None
    for value in (None, "0"):
        if value is None:
            monkeypatch.delenv(contract.ENV_FLAG, raising=False)
        else:
            monkeypatch.setenv(contract.ENV_FLAG, value)
        with pytest.raises(ValueError, match="VLLM_CDNA2_MOONCAKE=1"):
            joint.validate_offload(target)
        with pytest.raises(ValueError, match="kv_transfer_config"):
            mini_kv.validate(target, "1")
        with pytest.raises(ValueError, match="VLLM_CDNA2_MOONCAKE=1"):
            joint.validate_target(helper.mini_config(depth=7, max_model_len=4096))
    monkeypatch.setenv(contract.ENV_FLAG, "yes")
    with pytest.raises(contract.MooncakeContractError, match="must be 0 or 1"):
        joint.validate_offload(target)

    monkeypatch.setenv(contract.ENV_FLAG, "1")
    for depth, max_model_len, shared in (
        (0, 4096, False),
        (7, 4096, False),
        (7, 262928, False),
        (7, 262928, True),
    ):
        config = helper.mini_config(depth=depth, max_model_len=max_model_len, shared_profile=shared)
        settings = joint.validate_offload(config)
        assert settings.namespace == "tenant-a"
        if depth:
            joint.validate_target(config)
    assert mini_kv.validate(target, "1", allow_transfer=True) is None
    with pytest.raises(ValueError, match="kv_transfer_config"):
        mini_kv.validate(target, "1")

    # Disabling the flag returns to the prior rejection/reference path.
    monkeypatch.delenv(contract.ENV_FLAG)
    with pytest.raises(ValueError, match="VLLM_CDNA2_MOONCAKE=1"):
        joint.validate_target(helper.mini_config(depth=7, max_model_len=4096))
    with pytest.raises(ValueError, match="VLLM_CDNA2_MOONCAKE=1"):
        joint.validate_offload(target)
    assert mini_kv.validate(reference, "1") is None
    assert joint.validate_target(helper.mini_config(depth=7, max_model_len=4096, has_transfer=False)) is None


@pytest.mark.parametrize(
    "depth,max_model_len,shared",
    [(7, 4096, False), (7, 262928, False), (7, 262928, True)],
)
def test_official_dspark_profiles_pass_validation_without_mutation(monkeypatch, depth, max_model_len, shared):
    monkeypatch.setenv(contract.ENV_FLAG, "1")
    config = helper.mini_config(depth=depth, max_model_len=max_model_len, shared_profile=shared)
    expected = snapshot(config)
    settings = joint.validate_offload(config)
    assert settings.namespace == "tenant-a"
    joint.validate_target(config)
    joint.configure_admission(config.speculative_config)
    assert snapshot(config) == expected
    hf = config.speculative_config.draft_model_config.hf_config
    assert expected["draft_window"] == 1024 and expected["draft_targets"] == (5, 23, 41, 48)
    assert expected["draft_arch"] == ("Inkling2DSparkModel",)
    assert expected["draft_local"] == (0, 2)
    assert expected["target_quant"] == "cdna2_inkling2"
    assert expected["draft_quant"] is None
    assert expected["spec_quant"] is None
    assert expected["draft_dtype"] == "torch.bfloat16"
    assert expected["draft_precision"] == "bfloat16"
    assert expected["draft_causal"] is False and expected["draft_anchor"] is False
    assert expected["spec_kv"] == "bfloat16" and expected["cache_dtype"] == "bfloat16"
    assert tuple(helper.model_config()["mtp_config"]["local_layer_ids"]) == (0, 2)
    assert hf.draft_block_size == 8 and hf.dspark_block_size == 7
    assert expected["num_lookahead"] == expected["spec_num_lookahead"] == 8
    assert expected["num_prefill_lookahead"] == expected["spec_num_prefill_lookahead"] == 1
    assert expected["num_hash_lookahead"] == expected["spec_num_hash_lookahead"] == 0
    assert expected["spec_projects_context_kv"] is True
    assert expected["spec_draft_kv_depends_on_lookahead"] is False


def _direct_transfer(role):
    return NS(
        kv_connector="MooncakeConnector",
        kv_role=role,
        kv_connector_module_path=None,
        kv_load_failure_policy="fail",
        kv_connector_extra_config={"kv_lease_duration": 120},
    )


def _combined_transfer(role):
    store_role = "kv_both" if role == "kv_producer" else "kv_consumer"
    return NS(
        kv_connector="MultiConnector",
        kv_role=role,
        kv_connector_module_path=None,
        kv_load_failure_policy="fail",
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "MooncakeConnector",
                    "kv_role": role,
                    "kv_connector_extra_config": {"kv_lease_duration": 120},
                },
                {
                    "kv_connector": contract.CONNECTOR_NAME,
                    "kv_role": store_role,
                    "kv_connector_extra_config": {
                        "namespace": "tenant-a",
                        "reuse_pd_transfer_engine": True,
                        "lookup_timeout_s": 0.5,
                    },
                },
            ]
        },
    )


@pytest.mark.parametrize(
    "depth,max_model_len,shared",
    [(7, 4096, False), (7, 262928, False), (7, 262928, True)],
)
@pytest.mark.parametrize(
    "kind,role",
    [
        ("direct", "kv_producer"),
        ("direct", "kv_consumer"),
        ("combined", "kv_producer"),
        ("combined", "kv_consumer"),
    ],
)
def test_mini_direct_and_combined_opt_in_preserve_dspark_and_rollback(
    monkeypatch, depth, max_model_len, shared, kind, role
):
    transfer = _direct_transfer(role) if kind == "direct" else _combined_transfer(role)
    monkeypatch.setenv(contract.ENV_FLAG, "1")
    config = helper.mini_config(depth=depth, max_model_len=max_model_len, shared_profile=shared)
    config.kv_transfer_config = transfer
    expected = snapshot(config)
    settings = joint.validate_offload(config)
    assert settings.mode == ("pd" if kind == "direct" else "multi")
    assert settings.role == role
    assert settings.pd.role == role and settings.pd.kv_lease_duration == 120.0
    if kind == "combined":
        assert settings.namespace == "tenant-a"
        assert settings.store_role == ("kv_both" if role == "kv_producer" else "kv_consumer")
        assert settings.reuse_pd_transfer_engine is True
        assert settings.store.lookup_policy() == {
            "lookup_timeout_s": 0.5,
            "failure_threshold": 3,
            "cooldown_s": 30.0,
            "probe_window_s": 0.5,
        }
    else:
        assert settings.namespace is None
    joint.validate_target(config)
    assert snapshot(config) == expected
    # Disabling the opt-in returns to the prior Mini rejection/reference path.
    monkeypatch.delenv(contract.ENV_FLAG)
    with pytest.raises(ValueError, match="VLLM_CDNA2_MOONCAKE=1"):
        joint.validate_offload(config)
    with pytest.raises(ValueError, match="kv_transfer_config"):
        mini_kv.validate(config, "1", allow_transfer=True)
    reference = helper.mini_config(
        depth=depth, max_model_len=max_model_len, shared_profile=shared, has_transfer=False
    )
    assert joint.validate_offload(reference) is None
    target_reference = helper.mini_config(depth=0, max_model_len=4096, has_transfer=False)
    assert mini_kv.validate(target_reference, "1") is None


@pytest.mark.parametrize("kind,role", [("direct", "kv_producer"), ("combined", "kv_consumer")])
def test_mini_target_only_direct_and_combined_rollback(monkeypatch, kind, role):
    transfer = _direct_transfer(role) if kind == "direct" else _combined_transfer(role)
    monkeypatch.setenv(contract.ENV_FLAG, "1")
    config = helper.mini_config(depth=0, max_model_len=4096)
    config.kv_transfer_config = transfer
    settings = joint.validate_offload(config)
    assert settings.mode == ("pd" if kind == "direct" else "multi")
    assert settings.role == role
    monkeypatch.delenv(contract.ENV_FLAG)
    with pytest.raises(ValueError, match="VLLM_CDNA2_MOONCAKE=1"):
        joint.validate_offload(config)
    reference = helper.mini_config(depth=0, max_model_len=4096, has_transfer=False)
    assert joint.validate_offload(reference) is None
    assert mini_kv.validate(reference, "1") is None


def test_opt_in_rejects_unsupported_geometry_and_profile_combinations(monkeypatch):
    monkeypatch.setenv(contract.ENV_FLAG, "1")

    def config_for(**overrides):
        config = helper.mini_config(depth=7, max_model_len=262928, shared_profile=True)
        for key, value in overrides.items():
            if key in ("cache_config", "scheduler_config", "parallel_config", "model_config"):
                for subkey, subvalue in value.items():
                    setattr(getattr(config, key), subkey, subvalue)
            else:
                setattr(config, key, value)
        return config

    cases = [
        (config_for(model_config=dict(dtype="torch.float16")), "BF16 model"),
        (config_for(cache_config=dict(cache_dtype="fp8")), "BF16 KV"),
        (config_for(cache_config=dict(block_size=64)), "block_size=32"),
        (config_for(cache_config=dict(prefix_caching_hash_algo="xxhash")), "hash"),
        (config_for(cache_config=dict(enable_prefix_caching=False)), "prefix caching enabled"),
        (config_for(parallel_config=dict(tensor_parallel_size=2)), "TP1"),
        (config_for(model_config=dict(max_model_len=8192)), "4K"),
        (config_for(scheduler_config=dict(max_num_batched_tokens=512)), "4096 batched"),
        (config_for(scheduler_config=dict(max_num_seqs=3)), "two or four"),
        (config_for(scheduler_config=dict(max_num_seqs=2)), "chats profile"),
        (config_for(scheduler_config=dict(scheduler_cls=None)), "shared profile"),
    ]
    for config, message in cases:
        with pytest.raises(contract.MooncakeContractError, match=message):
            joint.validate_offload(config)
        with pytest.raises((contract.MooncakeContractError, ValueError), match=message):
            joint.validate_target(config)

    def draft_config(**hf_overrides):
        config = config_for()
        spec = helper.draft_spec(max_model_len=262928)
        hf = spec.draft_model_config.hf_config
        for key, value in hf_overrides.items():
            setattr(hf, key, value)
        config.speculative_config = spec
        return config

    draft_cases = [
        (draft_config(num_hidden_layers=4), "num_hidden_layers"),
        (draft_config(local_layer_ids=[0, 1]), "local layer"),
        (draft_config(sliding_window_size=512), "sliding_window_size"),
        (draft_config(draft_block_size=7), "block geometry"),
        (draft_config(target_layer_ids=[5, 23, 41]), "target feature"),
        (draft_config(torch_dtype="float16"), "bfloat16 checkpoint"),
        (draft_config(sample_from_anchor=True), "non-causal"),
        (draft_config(is_causal=True), "non-causal"),
        (draft_config(q_bias=True), "q_bias"),
    ]
    for config, message in draft_cases:
        with pytest.raises(contract.MooncakeContractError, match=message):
            joint.validate_offload(config)
        with pytest.raises((contract.MooncakeContractError, ValueError), match=message):
            joint.validate_target(config)

    config = config_for()
    config.speculative_config.quantization = "int8"
    with pytest.raises(contract.MooncakeContractError, match="quantization"):
        joint.validate_offload(config)
    config = config_for()
    config.speculative_config.draft_model_config.quantization = "int8"
    with pytest.raises(contract.MooncakeContractError, match="unquantized"):
        joint.validate_offload(config)
    config = config_for()
    config.model_config.hf_config.text_config.hidden_size = 4096
    with pytest.raises(contract.MooncakeContractError, match="hidden_size"):
        joint.validate_offload(config)
    # 4K profile supports DSpark but not prefix caching.
    four_k = helper.mini_config(depth=7, max_model_len=4096)
    four_k.cache_config.enable_prefix_caching = True
    with pytest.raises(contract.MooncakeContractError, match="prefix caching disabled"):
        joint.validate_offload(four_k)
    # 256K requires DSpark; target-only is rejected.
    target_256 = helper.mini_config(depth=0, max_model_len=262928)
    with pytest.raises(contract.MooncakeContractError, match="256K"):
        joint.validate_offload(target_256)
    # Greedy drafting is not an official 256K profile.
    greedy = helper.mini_config(depth=7, max_model_len=262928, shared_profile=True)
    greedy.speculative_config.draft_sample_method = "greedy"
    with pytest.raises(contract.MooncakeContractError, match="probabilistic"):
        joint.validate_offload(greedy)


def test_mini_kv_validation_keeps_geometry_rules_with_opt_in(monkeypatch):
    target = helper.mini_config(depth=0, max_model_len=4096)
    monkeypatch.delenv(contract.ENV_FLAG, raising=False)
    with pytest.raises(ValueError, match="kv_transfer_config"):
        mini_kv.validate(target, "1")
    monkeypatch.setenv(contract.ENV_FLAG, "1")
    with pytest.raises(ValueError, match="kv_transfer_config"):
        mini_kv.validate(target, "1")
    assert mini_kv.validate(target, "1", allow_transfer=True) is None

    def mutated(**changes):
        config = helper.mini_config(depth=0, max_model_len=4096)
        for key, value in changes.items():
            if key.startswith("text_"):
                setattr(config.model_config.hf_config.text_config, key[5:], value)
            else:
                setattr(config, key, value)
        return config

    for bad in (
        mutated(cache_config=NS(**{**vars(target.cache_config), "block_size": 64})),
        mutated(model_config=NS(**{**vars(target.model_config), "dtype": "torch.float16"})),
        mutated(
            model_config=NS(
                **{
                    **vars(target.model_config),
                    "hf_config": NS(
                        **{
                            **vars(target.model_config.hf_config),
                            "model_type": "other",
                        }
                    ),
                }
            )
        ),
        mutated(speculative_config=object()),
        mutated(
            model_config=NS(
                **{
                    **vars(target.model_config),
                    "hf_config": NS(
                        **{
                            **vars(target.model_config.hf_config),
                            "text_config": NS(
                                **{
                                    **vars(target.model_config.hf_config.text_config),
                                    "hidden_size": 4096,
                                }
                            ),
                        }
                    ),
                }
            )
        ),
    ):
        with pytest.raises(ValueError):
            mini_kv.validate(bad, "1", allow_transfer=True)
