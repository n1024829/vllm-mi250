"""Mini DSpark serving and benchmark contracts. The ordinary runtime uses BF16 KV."""

import os
from pathlib import Path
from types import SimpleNamespace

from vllm_cdna2 import mooncake
from vllm_cdna2.io import save
from vllm_cdna2.models.inkling2 import dspark
from vllm_cdna2.models.inkling2_mini import mini_kv, mini_profiles, mini_width

ARM = None
ENV = "VLLM_CDNA2_MINI_KV_DSPARK"
SAMPLERS = ("greedy", "probabilistic")
WIDTHS = (8, 16, 24, 32)
TABLE = dict(expert={f"{n}/nvfp4": "packed_both" for n in WIDTHS}, linear={})
PROFILE_ENV = mini_profiles.PROFILE_ENV
_4K = mini_profiles.profile("4k")
_256K_CHAT = mini_profiles.profile("256k-chat")
_256K_SHARED = mini_profiles.profile("256k-shared")
LONG = _256K_CHAT.input_tokens + _256K_CHAT.suffix_tokens + _256K_CHAT.reply_tokens
SHARED_WINDOW = _256K_SHARED.max_model_len  # Includes 16 positions for in-flight verification.
SHARED_SCHEDULER = mini_profiles.SHARED_SCHEDULER
CHAT_BATCH = _256K_CHAT.batch_tokens
CHAT_CONTENDED = _256K_CHAT.long_prefill_threshold
CHAT_SLOTS = _256K_CHAT.slots_for(1)
CHAT_MEMORY = _256K_CHAT.gpu_memory_utilization
POLICY = "vllm_cdna2.models.inkling2_mini.dspark_config:MiniSamplingPolicy"
GREEDY_IMAGE_POLICY = "vllm_cdna2.models.inkling2_mini.dspark_config:MiniImageGreedyPolicy"


def direct(spec):
    """The ordinary plugin opts in via JSON. Preserve the isolated benchmark contracts."""
    if spec is None or spec.method != "dspark":
        return False
    if ARM is None:
        return (
            spec.draft_sample_method in SAMPLERS
            and "VLLM_CDNA2_DSPARK_FUSION" not in os.environ
            and mini_width.ENV not in os.environ
        )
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


def _tp(spec):
    return getattr(getattr(spec, "target_parallel_config", None), "tensor_parallel_size", 1)


def _spec_profile(spec):
    length = getattr(getattr(spec, "target_model_config", None), "max_model_len", 4096)
    tp = _tp(spec)
    if not mini_profiles.allows_tp(length, tp):
        raise ValueError("Mini DSpark context/TP requires a supported explicit profile")
    return mini_profiles.selected_profile()


def _sampling_policy(spec, target):
    mm = getattr(target, "multimodal_config", None)
    if mm is not None and mm.get_limit_per_prompt("image"):
        image = mm.limit_per_prompt.get("image")
        if (
            _tp(spec) != 1
            or target.max_model_len != _4K.max_model_len
            or spec.model != target.model
            or mm.enable_mm_embeds
            or image is None
            or (image.count, image.width, image.height) != (1, 640, 640)
        ):
            raise ValueError("Use bundled Mini DSpark with the one-image TP1 4K profile")
        # Rendering can cache an image before sampler rejection prevents delivery
        # to the engine. A later sender cache hit would omit the missing pixels.
        if mm.mm_processor_cache_gb != 0:
            raise ValueError("Mini image DSpark requires --mm-processor-cache-gb 0")
        if spec.draft_sample_method == "greedy":
            return GREEDY_IMAGE_POLICY
    return POLICY if spec.draft_sample_method == "probabilistic" else None


def configure_admission(spec):
    target = spec.target_model_config
    parallel = spec.target_parallel_config
    tp = _tp(spec)
    selected = _spec_profile(spec)
    if selected is not None and ARM not in (None, "bf16"):
        raise ValueError("Packed Mini DSpark benchmark paths require TP1")
    if (
        spec.model != spec.draft_model_config.model
        or spec.draft_load_config is not None
        or spec.draft_model_config.max_model_len != target.max_model_len
        or getattr(parallel, "data_parallel_size", 1) != 1
        or tp not in (1, 2)
        or getattr(parallel, "pipeline_parallel_size", 1) != 1
        or getattr(parallel, "decode_context_parallel_size", 1) != 1
        or getattr(parallel, "prefill_context_parallel_size", 1) != 1
        or getattr(spec, "draft_tensor_parallel_size", tp) != tp
        or (
            tp > 1
            and (
                ARM is not None
                or getattr(spec, "kv_cache_dtype", "bfloat16") not in ("auto", "bfloat16")
                or any(
                    key in os.environ
                    for key in (
                        ENV,
                        mini_width.ENV,
                        "VLLM_CDNA2_MINI_INT8_KV",
                        "VLLM_CDNA2_DSPARK_VARIANT",
                        "VLLM_CDNA2_DSPARK_FUSION",
                    )
                )
            )
        )
    ):
        raise ValueError("Use one local BF16 draft with a supported Mini context profile")
    policy = _sampling_policy(spec, target)
    if policy:
        from importlib.metadata import entry_points

        sampler = spec.draft_sample_method
        if os.environ.get("VLLM_USE_RUST_FRONTEND", "0") != "0":
            raise ValueError(f"Mini {sampler} DSpark requires the Python frontend for request validation")
        if (target.logits_processors and target.logits_processors != [policy]) or entry_points(
            group="vllm.logits_processors"
        ):
            raise ValueError(f"Mini {sampler} DSpark cannot combine custom logits processors")
        # InputProcessor reads this list after the speculative config is resolved.
        target.logits_processors = [policy]


def validate_sampling(params, *, greedy=False):
    """Reject incompatible requests in the frontend, before allocating a worker slot."""
    sampler = "greedy" if greedy else "probabilistic"
    defaults = dict(
        temperature=0.0 if greedy else 1.0,
        top_p=1.0,
        min_p=0.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        repetition_penalty=1.0,
        min_tokens=0,
    )
    for name, value in defaults.items():
        if getattr(params, name) != value:
            raise ValueError(f"Mini {sampler} DSpark requires {name}={value}")
    if params.top_k not in (-1, 0):
        raise ValueError(f"Mini {sampler} DSpark requires top_k disabled (0 or -1)")
    for name in ("allowed_token_ids", "logit_bias", "bad_words", "watermarking"):
        if getattr(params, name):
            raise ValueError(f"Mini {sampler} DSpark does not support {name}")
    for name in ("structured_outputs", "thinking_token_budget", "trace_decode_token_ids"):
        if getattr(params, name) is not None:
            raise ValueError(f"Mini {sampler} DSpark does not support {name}")


def settings(spec=None):
    tp = _tp(spec)
    if direct(spec):
        if tp not in (1, 2):
            raise ValueError("Mini DSpark direct serving supports TP1 or TP2")
        if tp > 1 and ARM is not None:
            raise ValueError("Packed Mini DSpark benchmark paths require TP1")
        _spec_profile(spec)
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
        or tp != 1
        or any(
            key in os.environ
            for key in (
                mini_profiles.PROFILE_ENV,
                mini_width.ENV,
                "VLLM_CDNA2_DSPARK_VARIANT",
                "VLLM_CDNA2_DSPARK_FUSION",
            )
        )
    ):
        raise ValueError("Expected isolated packed Mini DSpark site, sampler and matching target KV")
    return sampler


def validate_draft(spec, capture):
    sampler = settings(spec)
    tp = _tp(spec)
    if (
        spec is None
        or spec.custom_method
        or spec.use_local_argmax_reduction
        or mini_width.schedule(spec) is not None
        or getattr(spec, "dspark_draft_topk", None) is not None
        or getattr(spec, "draft_lm_head_quantization", None) is not None
        or tp not in (1, 2)
        or (tp > 1 and (ARM is not None or "VLLM_CDNA2_MINI_INT8_KV" in os.environ))
    ):
        raise ValueError("Expected full-vocabulary bundled Mini DSpark with fixed width")
    dspark.validate_spec(spec, capture, sampler=sampler)


def _profile_boundary(profile, replay_boundary=None):
    if profile is None:
        raise ValueError("A Mini DSpark profile is required for draft history retention")
    if profile.replay_boundary is None or profile.replay_prompt_tokens is None:
        raise ValueError(f"Profile {profile.name} has no draft replay branch")
    if replay_boundary is not None:
        if type(replay_boundary) is not int or replay_boundary != profile.replay_boundary:
            raise ValueError("Unsupported Mini DSpark draft replay boundary")
    boundary = profile.replay_boundary
    if (
        type(boundary) is not int
        or boundary < 1
        or boundary % mini_profiles.BLOCK_SIZE
        or boundary != profile.input_tokens
    ):
        raise ValueError("Invalid Mini DSpark draft replay boundary")
    return profile, boundary


def retain_draft_history(coordinator, draft_type, profile=None, *, replay_boundary=None):
    """Publish the profile branch point on this scheduler's local draft managers."""
    selected = mini_profiles.selected_profile()
    if type(profile) is int and replay_boundary is None:
        replay_boundary, profile = profile, None
    if isinstance(profile, str):
        profile = mini_profiles.profile(profile)
    elif profile is not None and not isinstance(profile, mini_profiles.MiniDSparkProfile):
        raise ValueError("Expected a Mini DSpark profile")
    if profile is not None and selected is not None and profile.name != selected.name:
        raise ValueError("Mini DSpark profile selection does not match the active profile")
    if profile is None:
        if selected is not None:
            profile = selected
        elif replay_boundary is not None:
            matches = [
                candidate
                for candidate in mini_profiles.PROFILES.values()
                if candidate.replay_boundary == replay_boundary
            ]
            if len(matches) != 1:
                raise ValueError("Unsupported Mini DSpark draft replay boundary")
            profile = matches[0]
        else:
            profile = _256K_SHARED
    profile, boundary = _profile_boundary(profile, replay_boundary)
    draft = [m for m in coordinator.single_type_managers if type(m) is draft_type]
    if not draft or any(
        m.block_size != mini_profiles.BLOCK_SIZE
        or m.cache_hit_alignment_tokens != mini_profiles.BLOCK_SIZE
        or m.retention_interval != profile.retention_interval
        or not m.enable_caching
        or m.manager_config.params.sliding_window != profile.draft_sliding_window
        or m.dcp_world_size != 1
        for m in draft
    ):
        raise ValueError("Unexpected local draft cache geometry")

    def wrap(original):
        def cache(request, num_tokens, retention_interval=None, *, replay_boundaries):
            # DSpark normally keeps only the producer's prompt tails. The
            # shorter sibling needs more earlier context. Use the manager's
            # own mask and keep all normal null-page and hash checks.
            if request.num_prompt_tokens == profile.replay_prompt_tokens:
                replay_boundaries = (*replay_boundaries, boundary)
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


def _long_profile_for(config, kind):
    tp = getattr(getattr(config, "parallel_config", None), "tensor_parallel_size", 1)
    length = config.model_config.max_model_len
    selected = mini_profiles.selected_profile()
    if selected is not None:
        if selected.max_model_len != length or tp not in selected.allowed_tp:
            raise ValueError("Mini DSpark profile does not match context or TP")
        if kind == "chat" and selected.scheduler_cls is not None:
            raise ValueError("Mini DSpark profile is not an independent chat profile")
        if kind == "shared" and selected.scheduler_cls is None:
            raise ValueError("Mini DSpark profile is not a shared-prefix profile")
        return selected
    name = "256k-chat" if kind == "chat" else "256k-shared"
    candidate = mini_profiles.profile(name)
    if length != candidate.max_model_len or tp not in candidate.implicit_tp:
        raise ValueError("Mini DSpark long context requires an explicit profile")
    return candidate


def _validate_long_profile(config, profile):
    tp = getattr(getattr(config, "parallel_config", None), "tensor_parallel_size", 1)
    spec = config.speculative_config
    sched, cache = config.scheduler_config, config.cache_config
    return not (
        ARM not in (None, "bf16")
        or not direct(spec)
        or tp not in profile.allowed_tp
        or config.model_config.max_model_len != profile.max_model_len
        or sched.scheduler_cls != profile.scheduler_cls
        or not sched.async_scheduling
        or getattr(sched, "async_scheduling_depth", None) != profile.async_depth
        or not sched.enable_chunked_prefill
        or sched.max_num_seqs != profile.slots_for(tp)
        or sched.max_num_batched_tokens != profile.batch_tokens
        or getattr(sched, "max_num_scheduled_tokens", None) not in (None, profile.batch_tokens)
        or not cache.enable_prefix_caching
        or getattr(cache, "prefix_cache_retention_interval", None) != profile.retention_interval
        or (
            profile.long_prefill_threshold is not None
            and (
                getattr(sched, "long_prefill_token_threshold", None) != profile.long_prefill_threshold
                or getattr(sched, "long_prefill_token_threshold_adaptive", False)
            )
        )
        or (
            profile.gpu_memory_utilization is not None
            and getattr(cache, "gpu_memory_utilization", None) != profile.gpu_memory_utilization
        )
        or (profile.probabilistic_only and spec.draft_sample_method != "probabilistic")
    )


def validate_shared(config):
    try:
        profile = _long_profile_for(config, "shared")
    except ValueError as exc:
        raise ValueError(
            "Use the packed Mini shared long-context profile with draft history retention"
        ) from exc
    if not _validate_long_profile(config, profile):
        raise ValueError(f"Use the packed Mini {profile.name} shared profile with draft history retention")
    return profile


def validate_chats(config):
    """Independent conversations extend the last prompt using stock async scheduling."""
    try:
        profile = _long_profile_for(config, "chat")
    except ValueError as exc:
        raise ValueError("Use the packed Mini independent long-context chat profile") from exc
    if not _validate_long_profile(config, profile):
        raise ValueError(f"Use the packed Mini {profile.name} independent chat profile")
    return profile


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
    parallel = config.parallel_config
    tp = parallel.tensor_parallel_size
    if (
        tp not in (1, 2)
        or getattr(parallel, "pipeline_parallel_size", 1) != 1
        or getattr(parallel, "decode_context_parallel_size", 1) != 1
        or getattr(parallel, "prefill_context_parallel_size", 1) != 1
        or getattr(parallel, "data_parallel_size", 1) != 1
        or _tp(spec) != tp
        or spec.draft_tensor_parallel_size != tp
    ):
        raise ValueError("Invalid Mini DSpark TP/PP/CP/DP configuration")
    if tp > 1:
        if ARM is not None or "VLLM_CDNA2_MINI_INT8_KV" in os.environ:
            raise ValueError("Packed Mini DSpark benchmark paths require TP1")
        if getattr(config.cache_config, "cache_dtype", "bfloat16") not in (
            "auto",
            "bfloat16",
        ) or getattr(config.cache_config, "kv_cache_dtype_skip_layers", None):
            raise ValueError("Mini DSpark TP2 requires BF16 KV")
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
        dspark=ARM is None,
    )
    length = config.model_config.max_model_len
    long = length == LONG
    sched, cache = config.scheduler_config, config.cache_config
    if direct(spec):
        selected = mini_profiles.selected_profile()
        if selected is not None and (selected.max_model_len != length or tp not in selected.allowed_tp):
            raise ValueError("Mini DSpark profile does not match context or TP")
        policy = _sampling_policy(spec, config.model_config)
        if policy and config.model_config.logits_processors != [policy]:
            raise ValueError(f"Missing Mini {spec.draft_sample_method} request validation")
        if length == _4K.max_model_len:
            if selected is not None and selected.name != _4K.name:
                raise ValueError("Selected Mini DSpark profile requires its own context length")
            if (
                cache.enable_prefix_caching
                or not 1 <= sched.max_num_seqs <= _4K.slots
                or sched.max_num_batched_tokens > _4K.batch_tokens
            ):
                raise ValueError(
                    "Use the Mini 4K serving profile with prefix caching disabled, "
                    "up to four slots and a 512-token batch budget"
                )
        elif selected is not None or length == SHARED_WINDOW:
            if sched.scheduler_cls is None:
                validate_chats(config)
            else:
                validate_shared(config)
        else:
            raise ValueError("Use a supported Mini DSpark context profile")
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
        length not in (_4K.max_model_len, LONG)
        or sched.max_num_seqs != _4K.slots
        or sched.max_num_batched_tokens != (_256K_SHARED.batch_tokens if long else _4K.batch_tokens)
        or cache.enable_prefix_caching != long
        or (long and cache.prefix_cache_retention_interval != _256K_SHARED.retention_interval)
    ):
        raise ValueError("Unexpected Mini DSpark context, cache or scheduler")


def sampler_record(worker):
    sampler = settings(worker.speculative_config)
    slots = worker.scheduler_config.max_num_seqs if direct(worker.speculative_config) else 4
    logits = getattr(worker, "draft_logits", None)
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


def layout(arm, tp_size=1):
    """Expected [KV heads, tokens per block, elements per cell] on bound tensors.

    Derived from pinned vLLM 0.35 page unification. Target/draft attention
    pages hold ``(8 // tp) * 32 * 256`` BF16 elements. Inkling2 conv states
    replicate the hidden streams across ranks (``hidden_size * tp``), keeping
    the packed head width at 1024/2048 for TP1/TP2; with the 4-token kernel
    window their pages hold ``(8 // tp) * 4 * head_width`` elements. Unifying
    to the larger page gives 128 KiB pages at TP1 and 64 KiB pages at TP2,
    scaling the smaller page's block size by the integer ratio.
    """
    if arm not in ("bf16", "int8"):
        raise ValueError("Unknown target KV format")
    if tp_size not in mini_profiles.ALLOWED_TP:
        raise ValueError("Mini DSpark supports TP1 or TP2")
    heads = 8 // tp_size
    if arm == "int8":
        if tp_size != 1:
            raise ValueError("Mixed INT8 Mini KV supports TP1 only")
        bf16 = ("bfloat16", (heads, 32, 256))
        return dict(
            full=("int8", (heads, 64, 264)),
            local=bf16,
            draft=bf16,
            conv=("bfloat16", (heads, 8, 1024)),
        )
    return bf16_page_geometry(tp_size)


def bf16_page_geometry(tp_size):
    """Page arithmetic only. Live cache admission stays in layout()."""
    if type(tp_size) is not int or tp_size not in (1, 2, 4):
        raise ValueError("Unsupported Mini page geometry")
    heads = 8 // tp_size
    raw_conv_width = 2 * 128 + 2 * ((2304 * tp_size) // 8)
    conv_width = 1 << (raw_conv_width - 1).bit_length()
    attn_page = heads * 32 * 256 * 2
    conv_page = heads * 4 * conv_width * 2
    page = max(attn_page, conv_page)
    if page % attn_page or page % conv_page:
        raise ValueError("Unsupported Mini TP page geometry")
    attn_block = 32 * (page // attn_page)
    conv_block = 4 * (page // conv_page)
    attention = ("bfloat16", (heads, attn_block, 256))
    return dict(
        full=attention,
        local=attention,
        draft=attention,
        conv=("bfloat16", (heads, conv_block, conv_width)),
    )


def check_caches(layers, draft, arm, tp_size=1):
    expected = layout(arm, tp_size)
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


def record_caches(worker, layers, tp_size=1):
    if ARM is not None and tp_size != 1:
        raise ValueError("Packed Mini DSpark benchmark paths require TP1")
    arm = ARM or "bf16"
    counts = check_caches(layers, worker.model, arm, tp_size)
    worker._verifier_launches.flush()
    save(
        Path(os.environ["VLLM_CDNA2_EVIDENCE_DIR"]) / "joint.json",
        dict(worker._joint_sampler, bound=counts, layout=layout(arm, tp_size)),
    )
