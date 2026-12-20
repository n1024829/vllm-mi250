"""Bind one reader module per worker so probes observe the actual launch."""

from vllm_cdna2.runtime import profile

if profile().tuned:
    from . import parity as attention
else:
    from . import untuned as attention

__all__ = ["attention"]

rel_attention = attention.rel_attention
rel_decode_attention = attention.rel_decode_attention
plan_decode_attention = attention.plan_decode_attention
gated_rel_attention = attention.gated_rel_attention
gate_sink = attention.gate_sink
block_decode_attention = attention.block_decode_attention
compute_log_scaling_tau = attention.compute_log_scaling_tau
