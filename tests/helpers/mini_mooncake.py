"""Synthetic pinned Mini Mooncake contracts for CPU and draft tests."""

from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace as NS

from vllm_cdna2 import mooncake as contract
from vllm_cdna2.catalog import MINI, models
from vllm_cdna2.models.inkling2_mini.mini_kv_dspark import POLICY

MODEL = "Inkling-2-Mini"


def model_config():
    return models()[MINI]["config"]


def text_config(**overrides):
    text = deepcopy(model_config()["text_config"])
    values = dict(text)
    values.update(
        loop_core_layers=range(6, 18),
        loop_share_cache=False,
        num_loop_passes=3,
        local_layer_ids=list(text["local_layer_ids"]),
    )
    values.update(overrides)
    return NS(**values)


def draft_hf_config(**overrides):
    config = model_config()
    draft = dict(deepcopy(config["mtp_config"]))
    block = draft.pop("block_size")
    draft.update(
        draft_block_size=block,
        dspark_block_size=block - 1,
        vocab_size=config["text_config"]["unpadded_vocab_size"],
        padded_vocab_size=config["text_config"]["vocab_size"],
        final_logit_softcapping=config["text_config"]["final_logit_softcapping"],
        architectures=["Inkling2DSparkModel"],
        model_type="inkling2_dspark",
        is_causal=False,
        sample_from_anchor=False,
    )
    values = NS(**draft)
    if overrides:
        vars(values).update(overrides)
    return values


def draft_spec(
    *,
    model=MODEL,
    max_model_len=4096,
    draft_sample_method="probabilistic",
    hf_kwargs=None,
    **overrides,
):
    hf = draft_hf_config(**(hf_kwargs or {}))
    target_hf = NS(
        model_type="inkling2_loop",
        architectures=["Inkling2LoopForConditionalGeneration"],
        text_config=text_config(),
        _commit_hash="rev-1",
        quantization_config=None,
    )
    target = NS(
        model=model,
        max_model_len=max_model_len,
        dtype="torch.bfloat16",
        quantization="cdna2_inkling2",
        hf_config=target_hf,
        logits_processors=[POLICY] if draft_sample_method == "probabilistic" else None,
    )
    draft_model = NS(
        model=model,
        dtype="torch.bfloat16",
        quantization=None,
        hf_config=hf,
        max_model_len=max_model_len,
    )
    target_parallel = NS(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        data_parallel_size=1,
    )
    spec = NS(
        method="dspark",
        custom_method=None,
        model=model,
        num_speculative_tokens=7,
        draft_sample_method=draft_sample_method,
        rejection_sample_method="standard",
        enable_adaptive_verification=False,
        prefill_context_kv_only=False,
        use_local_argmax_reduction=False,
        kv_cache_dtype="bfloat16",
        quantization=None,
        draft_lm_head_quantization=None,
        dspark_draft_topk=None,
        num_speculative_tokens_per_batch_size=None,
        draft_tensor_parallel_size=1,
        draft_load_config=None,
        attention_backend="TRITON_ATTN",
        target_model_config=target,
        draft_model_config=draft_model,
        target_parallel_config=target_parallel,
        speculator_config=NS(
            projects_context_kv=True,
            num_lookahead_tokens=contract.MINI_DFLASH_LOOKAHEAD,
            num_hash_lookahead_tokens=0,
            num_prefill_lookahead_tokens=1,
            draft_kv_depends_on_lookahead=False,
            num_scheduled_spec_tokens=contract.MINI_DRAFT_TOKENS,
            uses_target_hidden_states=True,
        ),
    )
    if overrides:
        vars(spec).update(overrides)
    return spec


def transfer_config(*, namespace="tenant-a", **overrides):
    transfer = NS(
        kv_connector=contract.CONNECTOR_NAME,
        kv_role="kv_both",
        kv_connector_module_path=None,
        kv_load_failure_policy="fail",
        kv_connector_extra_config={} if namespace is None else {"namespace": namespace},
    )
    if overrides:
        vars(transfer).update(overrides)
    return transfer


def mini_config(
    *,
    depth=7,
    max_model_len=None,
    prefix_cache=None,
    namespace="tenant-a",
    has_transfer=True,
    hash_algo="sha256_cbor",
    **overrides,
):
    if max_model_len is None:
        max_model_len = contract.MINI_MAX_MODEL_LEN_4K if depth == 0 else 262928
    if prefix_cache is None:
        prefix_cache = max_model_len == contract.MINI_MAX_MODEL_LEN_256K
    long = max_model_len == contract.MINI_MAX_MODEL_LEN_256K
    max_seqs = 4 if (not long or overrides.get("shared_profile")) else 2
    retention = 16384 if long and max_seqs == 4 else 0
    scheduler_cls = (
        "vllm_cdna2.models.inkling2_mini.mini_shared.SharedPrefixScheduler"
        if long and max_seqs == 4
        else None
    )
    batch = 4096 if long else 512
    scheduler = NS(
        disable_hybrid_kv_cache_manager=False,
        async_scheduling=True,
        async_scheduling_depth=2,
        enable_chunked_prefill=True,
        max_num_seqs=max_seqs,
        max_num_batched_tokens=batch,
        max_num_scheduled_tokens=batch if long else None,
        long_prefill_token_threshold=64 if long and max_seqs == 2 else None,
        long_prefill_token_threshold_adaptive=False if long and max_seqs == 2 else None,
        scheduler_cls=scheduler_cls,
    )
    cache = NS(
        enable_prefix_caching=prefix_cache,
        use_replayssm=False,
        prefix_caching_hash_algo=hash_algo,
        block_size=32,
        cache_dtype="bfloat16",
        kv_cache_dtype_skip_layers=None,
        prefix_match_unit=None,
        prefix_cache_retention_interval=retention,
        gpu_memory_utilization=0.92,
        get_resolved_kv_cache_layout=lambda: NS(name="LBNHC"),
    )
    parallel = NS(
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        decode_context_parallel_size=1,
        prefill_context_parallel_size=1,
        data_parallel_size=1,
        enable_expert_parallel=False,
    )
    model = NS(
        model=f"org/{MODEL}",
        dtype="torch.bfloat16",
        max_model_len=max_model_len,
        logits_processors=[POLICY] if depth else None,
        hf_config=NS(
            model_type="inkling2_loop",
            architectures=["Inkling2LoopForConditionalGeneration"],
            text_config=text_config(),
            _commit_hash="rev-1",
        ),
    )
    spec = draft_spec(max_model_len=max_model_len) if depth else None
    config = NS(
        model_config=model,
        cache_config=cache,
        scheduler_config=scheduler,
        parallel_config=parallel,
        speculative_config=spec,
        kv_transfer_config=transfer_config(namespace=namespace) if has_transfer else None,
        load_config=NS(load_format="safetensors", model_loader_extra_config={}),
        watermark_config=None,
        lora_config=None,
        num_hash_lookahead_tokens=0,
        num_lookahead_tokens=contract.MINI_DFLASH_LOOKAHEAD if depth else 0,
        num_prefill_lookahead_tokens=1 if depth else 0,
        max_concurrent_batches=2,
    )
    for key, value in overrides.items():
        if key == "shared_profile":
            continue
        if key in ("cache_config", "scheduler_config", "parallel_config", "model_config"):
            target = getattr(config, key)
            for subkey, subvalue in value.items():
                setattr(target, subkey, subvalue)
        else:
            setattr(config, key, value)
    return config


def layout_config(
    *,
    depth=7,
    max_model_len=None,
    user_build="build-a",
    hash_algo="sha256_cbor",
    model_name=MODEL,
    model_identity="rev-1",
    **kwargs,
):
    if max_model_len is None:
        max_model_len = contract.MINI_MAX_MODEL_LEN_4K if depth == 0 else contract.MINI_MAX_MODEL_LEN_256K
    return contract.mini_contract(
        depth=depth,
        max_model_len=max_model_len,
        model_name=model_name,
        model_identity=model_identity,
        build_identity=user_build,
        hash_algo=hash_algo,
        **kwargs,
    )


@dataclass(frozen=True)
class SlidingWindowParams:
    sliding_window: int
    extra_retained_tokens: int = 0
    bounded_replay: bool = False
    rebuilt_by_replay: bool = False


@dataclass(frozen=True)
class FullParams:
    pass


@dataclass(frozen=True)
class DFlashParams(SlidingWindowParams):
    num_speculative_tokens: int = 0
    max_in_flight_steps: int = 1
    num_lookahead_tokens: int = 0


def manager_params(options):
    values = dict(options)
    keys = {key for key, _ in options}
    if "num_speculative_tokens" in keys:
        return DFlashParams(**values)
    if "sliding_window" in keys:
        return SlidingWindowParams(**values)
    return FullParams()


def fake_spec(state):
    spec = type("AttentionSpec", (), {})()
    spec.state_content_bytes = None
    if state.kind == "conv":
        spec.state_content_size_bytes = contract.MINI_CONV_CONTENT_BYTES
        spec.head_size = contract.MINI_CONV_HEAD_SIZE
    else:
        spec.state_content_size_bytes = contract.MINI_ATTENTION_CONTENT_BYTES
        spec.head_size = contract.MINI_ATTENTION_HEAD_SIZE
    spec.page_size_bytes = state.page_bytes
    spec.dtype = "torch.bfloat16"
    spec.num_heads = contract.MINI_NUM_HEADS
    spec.max_tp_shards = None
    spec.tokens_per_state = 1
    return spec


def fake_groups(layout):
    groups = []
    for group in layout.groups:
        specs = {state.layer: fake_spec(state) for state in group.states}
        manager = type(group.manager, (), {})
        groups.append(
            NS(
                kv_cache_specs=specs,
                layer_names=list(group.layers),
                manager_cls=manager,
                manager_config=NS(params=manager_params(group.options)),
                prefix_cacheable=group.prefix_cacheable,
                block_size=group.block_size,
                page_size_bytes=group.page_bytes,
            )
        )
    return groups


def fake_kv_cache_config(layout):
    groups = fake_groups(layout)
    return NS(
        kv_cache_groups=groups,
        num_blocks=4,
        prefix_cacheable_group_ids=tuple(range(len(groups))),
        transfer_group_ids=tuple(range(len(groups))),
        hash_block_size=layout.hash_block_size,
        cache_hit_alignment_tokens=layout.cache_hit_alignment_tokens,
        kv_cache_layout=NS(name=layout.kv_cache_layout or "BLHNC"),
    )


def fake_request(layout, *, blocks=2, tamper=False, **overrides):
    tokens = tuple(range(blocks * layout.hash_block_size + 1))
    hashes = list(
        contract.block_hash_chain(
            layout.hash_algo,
            tokens,
            layout.hash_block_size,
            lookahead_tokens=layout.hash_lookahead_tokens,
        )
    )
    if tamper:
        hashes[0] = hashes[0][:-1] + bytes([hashes[0][-1] ^ 1])
    values = dict(
        all_token_ids=tokens,
        block_hashes=hashes,
        lora_request=None,
        prompt_embeds=None,
        mm_features=[],
        cache_salt=None,
    )
    values.update(overrides)
    return NS(**values)
