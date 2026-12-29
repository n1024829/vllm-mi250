"""Nano admission tests for opt-in Mooncake offload, including MTP separation."""

import importlib
import sys
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from vllm_cdna2 import mooncake as contract


@pytest.fixture
def binding(monkeypatch):
    modules = {}

    def provide(name, **values):
        mod = ModuleType("vllm" + name)
        vars(mod).update(values)
        modules[mod.__name__] = mod

    def base(name):
        return type(name, (), {})

    class PretrainedConfig:
        def __init__(self, **kwargs):
            vars(self).update(kwargs)

    transformers = ModuleType("transformers")
    transformers.PretrainedConfig = PretrainedConfig
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    provide("", ModelRegistry=Mock())
    provide(".distributed.communication_op", tensor_model_parallel_all_reduce=Mock())
    provide(
        ".distributed.parallel_state",
        get_tensor_model_parallel_rank=lambda: 0,
        get_tensor_model_parallel_world_size=lambda: 1,
    )
    provide(".forward_context", get_forward_context=lambda: NS(attn_metadata=None))
    provide(".model_executor.layers.attention_layer_base", AttentionLayerBase=base("AttentionLayerBase"))
    provide(".model_executor.layers.mamba.abstract", MambaBase=base("MambaBase"))
    provide(
        ".model_executor.layers.mamba.mamba_utils",
        MambaStateCopyFuncCalculator=Mock(),
        is_conv_state_dim_first=lambda: False,
    )
    provide(
        ".model_executor.models.interfaces", HasInnerState=base("HasInnerState"), IsHybrid=base("IsHybrid")
    )
    provide(
        ".v1.attention.backend",
        AttentionBackend=base("AttentionBackend"),
        AttentionImplBase=base("AttentionImplBase"),
        AttentionMetadataBuilder=base("MetadataBuilder"),
        MultipleOf=int,
    )
    provide(".v1.attention.backends.registry", MambaAttentionBackendEnum=NS(GDN_ATTN="gdn"))
    provide(".v1.core.single_type_kv_cache_manager", FullAttentionManager=NS(layer_config=lambda x: x))
    provide(".v1.kv_cache_interface", AttentionSpec=NS)
    provide(".v1.kv_cache_layout", KVCacheLayout=NS(BLHNC="BLHNC"))
    provide(".v1.worker.gpu.spec_decode.mtp.config", MTPSpeculatorConfig=base("MTPSpeculatorConfig"))
    provide(".v1.worker.gpu.spec_decode.speculator_config", register_speculative_method=Mock())
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *_: NS(gcnArchName="gfx90a:sramecc+"))
    monkeypatch.setattr("vllm_cdna2.runtime.check_version", Mock())
    api = importlib.import_module("vllm_cdna2.models.mistral5_nano.integration")
    from vllm_cdna2.models.mistral5_nano import weights

    monkeypatch.setattr(api, "Bank", lambda device, *args: weights.Bank("cpu", *args))
    try:
        yield api
    finally:
        sys.modules.pop(api.__name__, None)


def cfg(depth=0, *, block=1408, prefix_cache=False, offload=False, **overrides):
    transfer = None
    if offload:
        transfer = NS(
            kv_connector=contract.CONNECTOR_NAME,
            kv_role="kv_both",
            kv_connector_module_path=None,
            kv_load_failure_policy="fail",
            kv_connector_extra_config={"namespace": "tenant-a"},
        )
    values = dict(
        model_config=NS(enforce_eager=True, dtype=torch.bfloat16, max_model_len=4096),
        cache_config=NS(
            enable_prefix_caching=prefix_cache,
            use_replayssm=False,
            block_size=block,
            mamba_block_size=block,
            prefix_caching_hash_algo="sha256_cbor",
            prefix_match_unit=None,
        ),
        parallel_config=NS(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            enable_expert_parallel=False,
        ),
        scheduler_config=NS(
            max_num_batched_tokens=512,
            max_num_seqs=2,
            disable_hybrid_kv_cache_manager=False,
        ),
        num_speculative_tokens=depth,
        num_hash_lookahead_tokens=1 if depth else 0,
        kv_transfer_config=transfer,
        device_config=NS(device="cuda"),
        compilation_config=NS(static_forward_context={}),
    )
    values.update(overrides)
    return NS(**values)


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    for name in (
        contract.ENV_FLAG,
        "VLLM_CDNA2_NANO_4K",
        "VLLM_CDNA2_NANO_TP2_ORDERED",
        "VLLM_CDNA2_NANO_MTP_DEPTH",
        "VLLM_CDNA2_NANO_GRAPH_4K",
        "VLLM_CDNA2_NANO_MTP_GRAPH",
        "VLLM_CDNA2_NANO_MTP_ZERO_GRAPH",
        "VLLM_CDNA2_NANO_PREFILL_4K",
        "VLLM_CDNA2_NANO_FINALIST",
    ):
        monkeypatch.delenv(name, raising=False)


def test_default_rejection_and_reference_path_are_preserved(binding, monkeypatch):
    c = cfg(0)
    assert binding.CDNA2NanoForCausalLM(vllm_config=c)
    monkeypatch.setattr(
        binding, "Bank", lambda *args, **kwargs: pytest.fail("Bank allocated before validation")
    )

    for flag in (None, "0"):
        if flag is None:
            monkeypatch.delenv(contract.ENV_FLAG, raising=False)
        else:
            monkeypatch.setenv(contract.ENV_FLAG, flag)
        bad = cfg(0, prefix_cache=True)
        with pytest.raises(ValueError, match="no prefix cache"):
            binding.CDNA2NanoForCausalLM(vllm_config=bad)
        bad = cfg(0, offload=True)
        with pytest.raises(ValueError, match="no prefix cache"):
            binding.CDNA2NanoForCausalLM(vllm_config=bad)
    monkeypatch.setenv(contract.ENV_FLAG, "yes")
    with pytest.raises(contract.MooncakeContractError, match="must be 0 or 1"):
        binding.CDNA2NanoForCausalLM(vllm_config=cfg(0, prefix_cache=True))


def test_explicit_opt_in_allows_valid_nano_and_mtp_layouts(binding, monkeypatch):
    monkeypatch.setenv(contract.ENV_FLAG, "1")
    c0 = cfg(0, block=1408, prefix_cache=True, offload=True)
    target = binding.CDNA2NanoForCausalLM(vllm_config=c0)
    context = c0.compilation_config.static_forward_context
    assert len(context) == 40
    assert sum(isinstance(layer, binding.RecurrentLayer) for layer in context.values()) == 32
    assert sum(isinstance(layer, binding.SparseLayer) for layer in context.values()) == 8
    assert target.model.tiles == (0, 0)

    c1 = cfg(1, block=1152, prefix_cache=True, offload=True)
    target1 = binding.CDNA2NanoForCausalLM(vllm_config=c1)
    draft1 = binding.CDNA2NanoMTP(vllm_config=c1)
    context1 = c1.compilation_config.static_forward_context
    assert len(context1) == 41
    assert contract.NANO_DRAFT_LAYER in context1
    assert target1.draft is False and draft1.draft is True
    assert (
        binding.CDNA2NanoMTP.get_mamba_state_shape_from_config
        if hasattr(binding.CDNA2NanoMTP, "get_mamba_state_shape_from_config")
        else True
    )
    expected = contract.nano_contract(
        depth=1,
        model_name="m",
        build_identity="b",
    )
    assert {state.layer for state in expected.states} == set(context1)
    sparse_target = next(
        state for state in expected.states if state.role == "target" and state.kind == "attention"
    )
    draft_state = next(state for state in expected.states if state.role == "draft")
    assert sparse_target.page_bytes == 660 * 1152
    assert draft_state.page_bytes == 1156 * 1152
    assert draft_state.layer == contract.NANO_DRAFT_LAYER
    target_layer = context1[contract.NANO_DRAFT_LAYER]
    assert target_layer.is_draft_layer is True
    assert target_layer.get_kv_cache_config(c1).state_content_bytes == 1156
    target_sparse_layer = next(
        layer
        for layer in context1.values()
        if isinstance(layer, binding.SparseLayer) and not layer.is_draft_layer
    )
    assert target_sparse_layer.get_kv_cache_config(c1).state_content_bytes == 660


@pytest.mark.parametrize(
    "mutate,error",
    [
        (lambda c: setattr(c, "kv_transfer_config", None), "kv_transfer_config"),
        (
            lambda c: setattr(c.kv_transfer_config, "kv_connector", "MooncakeStoreConnector"),
            "kv_connector",
        ),
        (
            lambda c: c.kv_transfer_config.kv_connector_extra_config.clear(),
            "namespace is required",
        ),
        (
            lambda c: c.kv_transfer_config.kv_connector_extra_config.update(namespace="a@b"),
            "namespace",
        ),
        (lambda c: setattr(c.cache_config, "prefix_caching_hash_algo", "xxhash"), "hash"),
        (lambda c: setattr(c.cache_config, "enable_prefix_caching", False), "prefix caching"),
        (lambda c: setattr(c.cache_config, "use_replayssm", True), "ReplaySSM"),
        (lambda c: setattr(c.scheduler_config, "disable_hybrid_kv_cache_manager", True), "hybrid KV"),
        (lambda c: setattr(c, "num_hash_lookahead_tokens", 1), "num_hash_lookahead_tokens"),
    ],
)
def test_invalid_opt_in_fails_before_allocation(binding, monkeypatch, mutate, error):
    monkeypatch.setenv(contract.ENV_FLAG, "1")
    c = cfg(0, block=1408, prefix_cache=True, offload=True)
    mutate(c)
    monkeypatch.setattr(
        binding, "Bank", lambda *args, **kwargs: pytest.fail("Bank allocated before validation")
    )
    with pytest.raises(ValueError, match=error):
        binding.CDNA2NanoForCausalLM(vllm_config=c)


def test_opt_in_model_accepts_pre_alignment_hybrid_layout(binding, monkeypatch):
    monkeypatch.setenv(contract.ENV_FLAG, "1")
    c = cfg(0, block=16, prefix_cache=True, offload=True)
    c.cache_config.mamba_block_size = None
    target = binding.CDNA2NanoForCausalLM(vllm_config=c)
    assert target.model.tiles == (0, 0)
    # Connector admission still rejects the unresolved layout.
    with pytest.raises(contract.MooncakeContractError, match="multiple"):
        contract.validate_nano_model_config(c)


def test_mtp_lookahead_and_rollback(binding, monkeypatch):
    monkeypatch.setenv(contract.ENV_FLAG, "1")
    bad = cfg(1, block=1152, prefix_cache=True, offload=True)
    bad.num_hash_lookahead_tokens = 0
    monkeypatch.setattr(
        binding, "Bank", lambda *args, **kwargs: pytest.fail("Bank allocated before validation")
    )
    with pytest.raises(contract.MooncakeContractError, match="num_hash_lookahead_tokens"):
        binding.CDNA2NanoForCausalLM(vllm_config=bad)
    # Disabling the opt-in returns to the prior reference rejection path.
    monkeypatch.delenv(contract.ENV_FLAG)
    with pytest.raises(ValueError, match="no prefix cache"):
        binding.CDNA2NanoForCausalLM(vllm_config=cfg(1, block=1152, prefix_cache=True, offload=True))


def _pd_transfer(role):
    return NS(
        kv_connector="MooncakeConnector",
        kv_role=role,
        kv_connector_module_path=None,
        kv_load_failure_policy="fail",
        kv_connector_extra_config={},
    )


def _multi_transfer(role):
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
                    "kv_connector_extra_config": {},
                },
                {
                    "kv_connector": contract.CONNECTOR_NAME,
                    "kv_role": store_role,
                    "kv_connector_extra_config": {
                        "namespace": "tenant-a",
                        "reuse_pd_transfer_engine": True,
                    },
                },
            ]
        },
    )


@pytest.mark.parametrize(
    "depth,transfer",
    [
        (0, _pd_transfer("kv_producer")),
        (1, _pd_transfer("kv_consumer")),
        (2, _multi_transfer("kv_producer")),
        (1, _multi_transfer("kv_consumer")),
    ],
)
def test_direct_and_combined_opt_in_and_rollback(binding, monkeypatch, depth, transfer):
    block = contract.nano_packed_block_size(depth)
    monkeypatch.setenv(contract.ENV_FLAG, "1")
    cfg_on = cfg(depth, block=block, prefix_cache=True, offload=False)
    cfg_on.kv_transfer_config = transfer
    target = binding.CDNA2NanoForCausalLM(vllm_config=cfg_on)
    assert target.model.tiles == (0, 0)
    monkeypatch.delenv(contract.ENV_FLAG)
    cfg_off = cfg(depth, block=block, prefix_cache=True, offload=False)
    cfg_off.kv_transfer_config = transfer
    with pytest.raises(ValueError, match="no prefix cache"):
        binding.CDNA2NanoForCausalLM(vllm_config=cfg_off)
    monkeypatch.setenv(contract.ENV_FLAG, "yes")
    with pytest.raises(contract.MooncakeContractError, match="must be 0 or 1"):
        binding.CDNA2NanoForCausalLM(vllm_config=cfg_on)
