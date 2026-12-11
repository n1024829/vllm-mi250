"""vLLM layer cache interface for both the first and subsequent loop passes."""


def validate_loop_config(config):
    """The AMD loop backend consumes two AttnRes blocks and owns a cache per pass."""
    if config.loop_share_cache:
        raise ValueError("loop_share_cache is not supported by the CDNA 2 backend")
    core = config.loop_core_layers
    block = config.n_layers_per_attn_res_block
    if block < 1 or core.start % block or len(core) != 2 * block:
        raise ValueError("Inkling2 loop core must span two aligned AttnRes blocks")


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


def inspect_pass_caches(layers, config):
    """Check the actual constructed modules, before the engine binds storage."""
    if len(layers) != config.num_hidden_layers or config.loop_share_cache:
        raise ValueError("Unexpected Mini layer count or shared loop cache")
    ids, names, counts = set(), set(), []
    for i, layer in enumerate(layers):
        visits = len(config.layer_visit_ids(i))
        kv = [layer.attn, *layer.attn.pass_caches]
        conv = layer.conv_states
        if len(kv) != visits or len(conv) != visits:
            raise ValueError(f"Missing pass cache at layer {i}")
        for owner in (*kv, *conv):
            if id(owner) in ids or owner.prefix in names:
                raise ValueError(f"Shared pass cache at layer {i}")
            ids.add(id(owner))
            names.add(owner.prefix)
        counts.append(visits)
    return counts
