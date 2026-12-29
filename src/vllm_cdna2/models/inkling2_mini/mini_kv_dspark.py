"""Mini DSpark serving and benchmark contracts. The ordinary runtime uses BF16 KV."""

import os
from pathlib import Path
from types import SimpleNamespace

from vllm_cdna2 import mooncake
from vllm_cdna2.io import save
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2_mini import mini_kv, mini_width

ARM = None
ENV = "VLLM_CDNA2_MINI_KV_DSPARK"
SAMPLERS = ("greedy", "probabilistic")
WIDTHS = (8, 16, 24, 32)
TABLE = dict(expert={f"{n}/nvfp4": "packed_both" for n in WIDTHS}, linear={})
LONG = 262144 + 512 + 256
SHARED_WINDOW = 262928  # Includes 16 positions for in-flight verification.
SHARED_SCHEDULER = "vllm_cdna2.models.inkling2_mini.mini_shared.SharedPrefixScheduler"
CHAT_BATCH = 4096  # Allocation ceiling and solo prefill budget.
CHAT_CONTENDED = 64  # Per request when more than one is running or waiting.
CHAT_SLOTS = 2  # One TP1 replica per MI250 die.
CHAT_MEMORY = 0.92
POLICY = "vllm_cdna2.models.inkling2_mini.dspark_config:MiniSamplingPolicy"


def direct(spec):
    """The ordinary plugin opts in via JSON. Preserve the isolated benchmark contracts."""
    if spec is None or spec.method != "dspark":
        return False
    if ARM is None:
        return spec.draft_sample_method == "probabilistic"
    return ARM == "bf16" and ENV not in os.environ and "VLLM_CDNA2_EVIDENCE_DIR" not in os.environ


def configure_draft(spec, triton_attn):
    """Resolve the stock DSpark defaults before vLLM constructs a draft quantiser."""
    from vllm_cdna2.plugin import METHOD

    target, draft = spec.target_model_config, spec.draft_model_config
    # DSpark.default_model copies the target method when 'model' is omitted.
    # Inkling2DSparkConfig.from_target has already extracted a dense BF16 MTP.
    if (
        spec.model == target.model == draft.model
        and target.quantization == METHOD
        and spec.quantization == draft.quantization == METHOD
        and draft.hf_config.architectures == [dspark.ARCH]
        and getattr(draft.hf_config, "quantization_config", None) is None
        and getattr(draft, "quantization_config", None) is None
    ):
        spec.quantization = draft.quantization = None
    if spec.attention_backend is None:
        spec.attention_backend = triton_attn
    if spec.attention_backend != triton_attn:
        raise ValueError("Mini DSpark requires TRITON_ATTN for the draft")


def configure_admission(spec):
    target = spec.target_model_config
    shared = ARM in (None, "bf16") and target.max_model_len == SHARED_WINDOW
    if (
        spec.model != spec.draft_model_config.model
        or spec.draft_load_config is not None
        or spec.draft_model_config.max_model_len != target.max_model_len
        or (target.max_model_len > 4096 and not shared)
        or spec.target_parallel_config.data_parallel_size != 1
    ):
        raise ValueError("Use one local BF16 draft with a Mini 4K or packed 256K profile")
    if spec.draft_sample_method == "probabilistic":
        from importlib.metadata import entry_points

        if os.environ.get("VLLM_USE_RUST_FRONTEND", "0") != "0":
            raise ValueError("Mini probabilistic DSpark requires the Python frontend for request validation")
        if (target.logits_processors and target.logits_processors != [POLICY]) or entry_points(
            group="vllm.logits_processors"
        ):
            raise ValueError("Mini probabilistic DSpark cannot combine custom logits processors")
        # InputProcessor reads this list after the speculative config is resolved.
        target.logits_processors = [POLICY]


def validate_sampling(params):
    """Reject incompatible requests in the frontend, before allocating a worker slot."""
    defaults = dict(
        temperature=1.0,
        top_p=1.0,
        min_p=0.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        repetition_penalty=1.0,
        min_tokens=0,
    )
    for name, value in defaults.items():
        if getattr(params, name) != value:
            raise ValueError(f"Mini probabilistic DSpark requires {name}={value}")
    if params.top_k not in (-1, 0):
        raise ValueError("Mini probabilistic DSpark requires top_k disabled (0 or -1)")
    for name in ("allowed_token_ids", "logit_bias", "bad_words", "watermarking"):
        if getattr(params, name):
            raise ValueError(f"Mini probabilistic DSpark does not support {name}")
    for name in ("structured_outputs", "thinking_token_budget", "trace_decode_token_ids"):
        if getattr(params, name) is not None:
            raise ValueError(f"Mini probabilistic DSpark does not support {name}")


def settings(spec=None):
    if direct(spec):
        if spec.draft_sample_method not in SAMPLERS or any(
            key in os.environ
            for key in (
                ENV,
                mini_width.ENV,
                "VLLM_CDNA2_MINI_INT8_KV",
                "VLLM_CDNA2_DSPARK_VARIANT",
                "VLLM_CDNA2_DSPARK_FUSION",
            )
        ):
            raise ValueError("Remove Mini benchmark overrides for direct DSpark serving")
        return spec.draft_sample_method
    sampler = os.environ.get(ENV)
    flag = os.environ.get("VLLM_CDNA2_MINI_INT8_KV")
    if (
        ARM not in ("bf16", "int8")
        or sampler not in SAMPLERS
        or flag != ("1" if ARM == "int8" else None)
        or not os.environ.get("VLLM_CDNA2_EVIDENCE_DIR")
        or any(
            key in os.environ
            for key in (mini_width.ENV, "VLLM_CDNA2_DSPARK_VARIANT", "VLLM_CDNA2_DSPARK_FUSION")
        )
    ):
        raise ValueError("Expected isolated packed Mini DSpark site, sampler and matching target KV")
    return sampler


def validate_draft(spec, capture):
    sampler = settings(spec)
    if (
        spec is None
        or spec.custom_method
        or spec.use_local_argmax_reduction
        or mini_width.schedule(spec) is not None
        or getattr(spec, "dspark_draft_topk", None) is not None
        or getattr(spec, "draft_lm_head_quantization", None) is not None
    ):
        raise ValueError("Expected full-vocabulary bundled Mini DSpark with fixed width")
    dspark.validate_spec(spec, capture, sampler=sampler)


def retain_draft_history(coordinator, draft_type):
    """Publish the known branch point on this scheduler's local draft managers."""
    draft = [m for m in coordinator.single_type_managers if type(m) is draft_type]
    if not draft or any(
        m.block_size != 32
        or m.cache_hit_alignment_tokens != 32
        or m.retention_interval != 16384
        or not m.enable_caching
        or m.manager_config.params.sliding_window != 1024
        or m.dcp_world_size != 1
        for m in draft
    ):
        raise ValueError("Unexpected local draft cache geometry")

    def wrap(original):
        def cache(request, num_tokens, retention_interval=None, *, replay_boundaries):
            # DSpark normally keeps only the producer's prompt tails. The
            # shorter sibling needs more earlier context. Use the manager's
            # own mask and keep all normal null-page and hash checks.
            if request.num_prompt_tokens == 262144 + 512:
                replay_boundaries = (*replay_boundaries, 262144)
            return original(
                request,
                num_tokens,
                retention_interval=retention_interval,
                replay_boundaries=replay_boundaries,
            )

        return cache

    for manager in draft:
        manager.cache_blocks = wrap(manager.cache_blocks)
    return len(draft)


def validate_shared(config):
    sched, cache = config.scheduler_config, config.cache_config
    if (
        ARM not in (None, "bf16")
        or not direct(config.speculative_config)
        or config.model_config.max_model_len != SHARED_WINDOW
        or sched.scheduler_cls != SHARED_SCHEDULER
        or not sched.async_scheduling
        or sched.async_scheduling_depth != 2
        or not sched.enable_chunked_prefill
        or sched.max_num_seqs != 4
        or sched.max_num_batched_tokens != 4096
        or not cache.enable_prefix_caching
        or cache.prefix_cache_retention_interval != 16384
    ):
        raise ValueError("Use the packed Mini shared 256K profile with draft history retention")


def validate_chats(config):
    """Independent conversations extend the last prompt using stock async scheduling."""
    sched, cache = config.scheduler_config, config.cache_config
    spec = config.speculative_config
    if (
        ARM not in (None, "bf16")
        or not direct(spec)
        or spec.draft_sample_method != "probabilistic"
        or config.model_config.max_model_len != SHARED_WINDOW
        or sched.scheduler_cls is not None
        or not sched.async_scheduling
        or sched.async_scheduling_depth != 2
        or not sched.enable_chunked_prefill
        or sched.max_num_seqs != CHAT_SLOTS
        or sched.max_num_batched_tokens != CHAT_BATCH
        or sched.max_num_scheduled_tokens not in (None, CHAT_BATCH)
        or sched.long_prefill_token_threshold != CHAT_CONTENDED
        or sched.long_prefill_token_threshold_adaptive
        or not cache.enable_prefix_caching
        or cache.prefix_cache_retention_interval != 0
        or cache.gpu_memory_utilization != CHAT_MEMORY
    ):
        raise ValueError("Use the packed Mini 256K independent chat profile")


def validate_offload(config):
    """Admit opt-in Mini Mooncake transfer strictly; keep default rejection."""
    offload = mooncake.opt_in()
    if getattr(config, "kv_transfer_config", None) is not None and not offload:
        raise ValueError("Mini kv_transfer_config requires explicit VLLM_CDNA2_MOONCAKE=1 opt-in")
    if offload:
        return mooncake.validate_mini_model_config(config)
    return None


def validate_target(config):
    from vllm_cdna2.models.inkling2_mini.dspark_config import get_eagle3_aux_layers_from_config

    spec = config.speculative_config
    if spec is None:
        raise ValueError("DSpark is required for this Mini KV site")
    validate_offload(config)
    offload = mooncake.opt_in()
    validate_draft(spec, get_eagle3_aux_layers_from_config(spec))
    # Apply the ordinary wheel's geometry and precision rules to the target
    # alone. The separate draft above never uses the target's INT8 allocator.
    mini_kv.validate(
        SimpleNamespace(
            speculative_config=None,
            parallel_config=config.parallel_config,
            cache_config=config.cache_config,
            model_config=config.model_config,
            scheduler_config=config.scheduler_config,
            kv_transfer_config=getattr(config, "kv_transfer_config", None),
        ),
        "1",
        allow_transfer=offload,
    )
    length = config.model_config.max_model_len
    long = length == LONG
    sched, cache = config.scheduler_config, config.cache_config
    if direct(spec):
        if spec.draft_sample_method == "probabilistic" and config.model_config.logits_processors != [POLICY]:
            raise ValueError("Missing Mini probabilistic request validation")
        if length == SHARED_WINDOW and sched.scheduler_cls is None:
            validate_chats(config)
        elif length == SHARED_WINDOW:
            validate_shared(config)
        elif (
            cache.enable_prefix_caching
            or length > 4096
            or not 1 <= sched.max_num_seqs <= 4
            or sched.max_num_batched_tokens > 512
        ):
            raise ValueError(
                "Use the Mini 4K serving profile with prefix caching disabled, "
                "up to four slots and a 512-token batch budget"
            )
        if (
            config.load_config.load_format not in ("auto", "safetensors")
            or config.load_config.model_loader_extra_config
            or getattr(config, "watermark_config", None)
            or getattr(config, "lora_config", None)
        ):
            raise ValueError("Use the default safetensors loader without watermarking or LoRA")
        from vllm_cdna2.catalog import checkpoint_check

        if missing := checkpoint_check(config.model_config.model, hash_weights=True):
            raise ValueError(f"Invalid Mini target snapshot: {missing}")
        return
    if (
        length not in (4096, LONG)
        or sched.max_num_seqs != 4
        or sched.max_num_batched_tokens != (4096 if long else 512)
        or cache.enable_prefix_caching != long
        or (long and cache.prefix_cache_retention_interval != 16384)
    ):
        raise ValueError("Unexpected Mini DSpark context, cache or scheduler")


def sampler_record(worker):
    sampler = settings(worker.speculative_config)
    slots = worker.scheduler_config.max_num_seqs if direct(worker.speculative_config) else 4
    logits = worker.draft_logits
    want = sampler == "probabilistic"
    shape = None if logits is None else list(logits.values.shape)
    if (
        worker.speculative_config.draft_sample_method != sampler
        or worker.speculative_config.rejection_sample_method != "standard"
        or worker.use_draft_logits != want
        or worker.use_local_argmax_reduction
        or worker.num_query_per_req != 8
        or worker.num_speculative_steps != 7
        or worker.draft_watermarker is not None
        or (logits is not None) != want
        or (
            want
            and (
                shape != [slots, 7, dspark.profile()["vocab_size"]]
                or getattr(logits, "row_mapping", None) is not None
                or str(logits.values.dtype) != "torch.bfloat16"
            )
        )
    ):
        raise ValueError("Wrong Mini DSpark sampling or draft logits buffer")
    return dict(target=ARM or "bf16", sampler=sampler, rejection="standard", logits_shape=shape)


def layout(arm):
    """Expected [KV heads, tokens per block, elements per cell] on bound tensors."""
    if arm not in ("bf16", "int8"):
        raise ValueError("Unknown target KV format")
    mixed = arm == "int8"
    bf16 = ("bfloat16", (8, 32, 256))
    return dict(
        full=("int8", (8, 64, 264)) if mixed else bf16,
        local=bf16,
        draft=bf16,
        # vLLM doubles the control's 4-token conv block when unifying pages.
        conv=("bfloat16", (8, 8, 1024)),
    )


def check_caches(layers, draft, arm):
    expected = layout(arm)
    tensors = {name: [] for name in expected}
    for layer in layers:
        kind = "local" if layer.attn.is_local else "full"
        tensors[kind].extend(owner.kv_cache for owner in (layer.attn, *layer.attn.pass_caches))
        tensors["conv"].extend(owner.kv_cache for owner in layer.conv_states)
    tensors["draft"] = [layer.self_attn.attn.kv_cache for layer in draft.model.layers]
    counts = {name: len(group) for name, group in tensors.items()}
    if counts != dict(full=8, local=40, draft=3, conv=48):
        raise ValueError("Missing target or draft caches")
    for kind, group in tensors.items():
        for x in group:
            if (
                x.ndim != 4
                or x.shape[0] < 1
                or x.stride(-1) != 1
                or (str(x.dtype).removeprefix("torch."), tuple(x.shape[1:])) != expected[kind]
            ):
                raise ValueError(f"Wrong {kind} KV binding: {x.dtype} {x.shape}")
    return counts


def record_caches(worker, layers):
    counts = check_caches(layers, worker.model, ARM)
    worker._verifier_launches.flush()
    save(
        Path(os.environ["VLLM_CDNA2_EVIDENCE_DIR"]) / "joint.json",
        dict(worker._joint_sampler, bound=counts, layout=layout(ARM)),
    )
