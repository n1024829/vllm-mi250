"""Offline metadata only. Ergo has no registered target backend in 0.35."""

from vllm_cdna2.catalog import DATA, models
from vllm_cdna2.io import read
from vllm_cdna2.models.inkling2.dspark import layer_shapes


def shapes(c):
    h, v, r = c["hidden_size"], c["vocab_size"], c["markov_rank"]
    return {
        "fc.weight": (h, h * len(c["dflash_config"]["target_layer_ids"])),
        "hidden_norm.weight": (h,),
        "norm.weight": (h,),
        "markov_head.markov_w1.weight": (v, r),
        "markov_head.markov_w2.weight": (v, r),
        "confidence_head.proj.weight": (1, h + r),
        "confidence_head.proj.bias": (1,),
        **layer_shapes(c, separate_context=False),
    }


def configuration(lock=None):
    pinned = read(DATA / "ergo-dspark.lock.json")
    lock = pinned if lock is None else lock
    target = models()["Amazon-FMR/Ergo"]
    t, c = target["config"], lock["config"]
    if (
        lock["target"] != target["id"]
        or lock["target_revision"] != target["revision"]
        or lock["id"] != "Amazon-FMR/Ergo-dspark"
        or lock["revision"] != pinned["revision"]
        or lock["files"] != pinned["files"]
        or c != pinned["config"]
        or c["model_type"] != "qwen3"
        or c["architectures"] != ["DSparkDraftModel"]
        or c["num_target_layers"] != t["num_hidden_layers"]
        or c["block_size"] != 8
        or c["draft_vocab_size"] != t["vocab_size"]
        or c["dflash_config"]["target_layer_ids"] != [1, 16, 31, 46, 61]
        or c["markov_head_type"] != "vanilla"
        or c["markov_rank"] != 256
        or any(
            c[k] != t[k]
            for k in (
                "hidden_size",
                "head_dim",
                "vocab_size",
                "bos_token_id",
                "eos_token_id",
                "pad_token_id",
                "rope_theta",
            )
        )
    ):
        raise ValueError("Unexpected Amazon Ergo target or DSpark draft")
    return dict(
        method="dspark",
        target=target["id"],
        target_revision=target["revision"],
        draft=lock["id"],
        revision=lock["revision"],
        num_speculative_tokens=c["block_size"],
        architecture="Qwen3DSparkModel",
        serving=False,
    )


def check_registry(registry, speculative):
    # The raw architecture alone is also the DeepSeek-V4 registry key.
    if (
        'initial_architecture == "DSparkDraftModel"' not in speculative
        or 'hf_config.model_type == "qwen3"' not in speculative
        or 'hf_config.update({"architectures": ["Qwen3DSparkModel"]})' not in speculative
        or '"Qwen3DSparkModel": ("qwen3_dspark", "Qwen3DSparkForCausalLM")' not in registry
        or '"DSparkDraftModel": ("vllm.models.deepseek_v4"' not in registry
        # Newer releases register the target separately. The draft still
        # needs the Qwen3 rewrite above. Target serving remains disabled.
        or (
            "ErgoForCausalLM" in registry
            and '"ErgoForCausalLM": ("vllm.models.ergo", "ErgoForCausalLM")' not in registry
        )
    ):
        raise ValueError("Review stock Ergo target and Qwen3 DSpark draft resolution")
    return configuration()
