"""Mini DSpark benchmark contracts. Only the isolated wheel builder sets ARM."""
import os
from pathlib import Path
from types import SimpleNamespace

from . import dspark, mini_kv, mini_width
from .io import save

ARM = None
ENV = "CDNA2_MINI_KV_DSPARK"
SAMPLERS = ("greedy", "probabilistic")
WIDTHS = (8, 16, 24, 32)
TABLE = dict(expert={f"{n}/nvfp4": "packed_both" for n in WIDTHS}, linear={})
LONG = 262144 + 512 + 256


def settings():
    sampler = os.environ.get(ENV)
    flag = os.environ.get("CDNA2_MINI_INT8_KV")
    if (ARM not in ("bf16", "int8") or sampler not in SAMPLERS
            or flag != ("1" if ARM == "int8" else None)
            or not os.environ.get("CDNA2_EVIDENCE_DIR")
            or any(key in os.environ for key in
                   (mini_width.ENV, "CDNA2_DSPARK_VARIANT", "CDNA2_DSPARK_FUSION"))):
        raise ValueError("Expected isolated packed Mini DSpark site, sampler and matching target KV")
    return sampler


def validate_draft(spec, capture):
    sampler = settings()
    if (spec is None or spec.custom_method or spec.use_local_argmax_reduction
            or mini_width.schedule(spec) is not None or getattr(spec, "dspark_draft_topk", None) is not None
            or getattr(spec, "draft_lm_head_quantization", None) is not None):
        raise ValueError("Expected full-vocabulary bundled Mini DSpark with fixed width")
    dspark.validate_spec(spec, capture, sampler=sampler)


def validate_target(config):
    from .dspark_config import get_eagle3_aux_layers_from_config
    spec = config.speculative_config
    if spec is None:
        raise ValueError("DSpark is required for this Mini KV site")
    validate_draft(spec, get_eagle3_aux_layers_from_config(spec))
    # Apply the ordinary wheel's geometry and precision rules to the target
    # alone. The separate draft above never uses the target's INT8 allocator.
    mini_kv.validate(SimpleNamespace(
        speculative_config=None, parallel_config=config.parallel_config,
        cache_config=config.cache_config, model_config=config.model_config,
        scheduler_config=config.scheduler_config, kv_transfer_config=getattr(config, "kv_transfer_config", None)
    ), "1")
    length = config.model_config.max_model_len
    long = length == LONG
    sched, cache = config.scheduler_config, config.cache_config
    if (length not in (4096, LONG) or sched.max_num_seqs != 4
            or sched.max_num_batched_tokens != (4096 if long else 512)
            or cache.enable_prefix_caching != long
            or (long and cache.prefix_cache_retention_interval != 16384)):
        raise ValueError("Unexpected Mini DSpark context, cache or scheduler")


def sampler_record(worker):
    sampler = settings()
    logits = worker.draft_logits
    want = sampler == "probabilistic"
    shape = None if logits is None else list(logits.values.shape)
    if (worker.speculative_config.draft_sample_method != sampler
            or worker.speculative_config.rejection_sample_method != "standard"
            or worker.use_draft_logits != want or worker.use_local_argmax_reduction
            or worker.num_query_per_req != 8 or worker.num_speculative_steps != 7
            or worker.draft_watermarker is not None or (logits is not None) != want
            or (want and (shape != [4, 7, dspark.profile()["vocab_size"]]
                          or str(logits.values.dtype) != "torch.bfloat16"))):
        raise ValueError("Wrong Mini DSpark sampling or draft logits buffer")
    return dict(target=ARM, sampler=sampler, rejection="standard", logits_shape=shape)


def layout(arm):
    """Expected [KV heads, tokens per block, elements per cell] on bound tensors."""
    if arm not in ("bf16", "int8"):
        raise ValueError("Unknown target KV format")
    mixed = arm == "int8"
    bf16 = ("bfloat16", (8, 32, 256))
    return dict(full=("int8", (8, 64, 264)) if mixed else bf16, local=bf16, draft=bf16,
                # vLLM doubles the control's 4-token conv block when unifying pages.
                conv=("bfloat16", (8, 8, 1024)))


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
            if (x.ndim != 4 or x.shape[0] < 1 or x.stride(-1) != 1
                    or (str(x.dtype).removeprefix("torch."), tuple(x.shape[1:])) != expected[kind]):
                raise ValueError(f"Wrong {kind} KV binding: {x.dtype} {x.shape}")
    return counts


def record_caches(worker, layers):
    counts = check_caches(layers, worker.model, ARM)
    worker._verifier_launches.flush()
    save(Path(os.environ["CDNA2_EVIDENCE_DIR"]) / "joint.json",
         dict(worker._joint_sampler, bound=counts, layout=layout(ARM)))
