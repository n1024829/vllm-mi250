"""vLLM layer cache interface for both the first and subsequent loop passes."""


def get_kv_cache_config(self, vllm_config):
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, SlidingWindowManager
    from vllm.v1.kv_cache_interface import AttentionSpec

    if vllm_config.cache_config.cache_dtype not in ("auto", "bfloat16"):
        raise ValueError("CDNA 2 Inkling requires BF16 KV")
    spec = AttentionSpec(block_size=vllm_config.cache_config.block_size,
                         num_kv_heads=self.num_kv_heads, head_size=self.head_dim,
                         dtype=vllm_config.model_config.dtype)
    # Extra pass caches already carry None for full attention. The first
    # pass carries the model window even for global layers.
    window = self.sliding_window if getattr(self, "is_local", True) else None
    if window is not None:
        return SlidingWindowManager.layer_config(spec, sliding_window=window)
    return FullAttentionManager.layer_config(spec)
