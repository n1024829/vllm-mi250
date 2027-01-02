"""Admission rules for the isolated Mini KV wheel. Stock builds never select it."""

from vllm_cdna2 import mooncake
from vllm_cdna2.catalog import MINI, models
from vllm_cdna2.models.inkling2_mini import mini_profiles


def validate(config, enabled, *, allow_transfer: bool = False, dspark=False):
    parallel, cache = config.parallel_config, config.cache_config
    text = config.model_config.hf_config.text_config
    expected = models()[MINI]["config"]["text_config"]
    if getattr(config, "kv_transfer_config", None) is not None and (
        not allow_transfer or not mooncake.opt_in()
    ):
        raise ValueError(
            "Mini kv_transfer_config requires explicit VLLM_CDNA2_MOONCAKE=1 opt-in and contract validation"
        )
    fields = (
        "num_hidden_layers",
        "hidden_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "swa_num_attention_heads",
        "swa_num_key_value_heads",
        "swa_head_dim",
        "sliding_window_size",
        "sconv_kernel_size",
        "rel_extent",
        "d_rel",
    )
    allowed_tp = mini_profiles.ALLOWED_TP if dspark else (1,)
    if (
        enabled != "1"
        or config.speculative_config is not None
        or type(parallel.tensor_parallel_size) is not int
        or parallel.tensor_parallel_size not in allowed_tp
        or parallel.pipeline_parallel_size != 1
        or getattr(parallel, "data_parallel_size", 1) != 1
        or getattr(parallel, "decode_context_parallel_size", 1) != 1
        or getattr(parallel, "prefill_context_parallel_size", 1) != 1
        or config.model_config.hf_config.model_type != "inkling2_loop"
        or str(config.model_config.dtype).removeprefix("torch.") != "bfloat16"
        or cache.cache_dtype not in ("auto", "bfloat16")
        or cache.block_size != 32
        or getattr(cache, "kv_cache_dtype_skip_layers", None)
        or getattr(config.scheduler_config, "disable_hybrid_kv_cache_manager", False)
        or text.loop_share_cache
        or text.num_loop_passes != 3
        or text.loop_core_layers != range(6, 18)
        or sorted(text.local_layer_ids) != expected["local_layer_ids"]
        or any(getattr(text, k) != expected[k] for k in fields)
    ):
        if dspark:
            raise ValueError(
                "Expected opt-in Mini DSpark TP1/TP2/TP4, BF16 model, 32-token base and hybrid KV"
            )
        raise ValueError("Expected opt-in ordinary Mini TP1, BF16 model, 32-token base and hybrid KV")
