"""Opt-in native thinking allowance for Mini's greedy, model-EOS responses.

Select with --logits-processors cdna2.response_policy:MiniResponsePolicy.
This module is loaded only by a candidate vLLM 0.35 server. The original
SamplingParams and parser stay intact. A separate instance of the pinned
thinking processor uses the same THINK/END rules as an explicit allowance.
The allowance resets for each block. Subsequent blocks can still truncate
the response, which must pass the ordinary framing and content checks.
"""

from copy import copy

from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

from .mini_frames import END, EOS, THINK


def _allowance(params):
    # Restrict forcing to unmasked, greedy native frames. In particular, leave
    # fixed-length streams, teacher scores and explicit budgets to vLLM.
    if (params.thinking_token_budget is not None or params.max_tokens is None
            or params.ignore_eos or params.skip_special_tokens or params.eos_token_id != EOS
            or params.temperature != 0 or params.min_tokens or params.stop or params.stop_token_ids
            or params.structured_outputs is not None or params.allowed_token_ids is not None
            or params.logit_bias or params.bad_words or params.trace_decode_token_ids is not None
            or params.prompt_logprobs is not None):
        return None
    return max(0, params.max_tokens - 64)


class MiniResponsePolicy(LogitsProcessor):
    """Use vLLM's own per-slot token and speculative-prefix accounting."""

    def __init__(self, vllm_config, req_states):
        # Keep the frontend's import path free of worker-only dependencies.
        from vllm.v1.worker.gpu.sample.thinking_budget import ThinkingBudgetState

        cfg = vllm_config.reasoning_config
        if (vllm_config.model_config.hf_config.model_type != "inkling2_loop"
                or cfg is None or cfg.reasoning_parser != "inkling"
                or cfg.reasoning_start_token_ids != [THINK]
                or cfg.reasoning_end_token_ids != [END]
                or cfg.natural_reasoning_end_token_ids != [END]):
            raise ValueError("Mini response policy requires native Inkling2 Loop reasoning markers")
        self.state = ThinkingBudgetState(req_states, cfg)

    def add_request(self, req_idx, sampling_params):
        # Even an excluded request must clear the previous slot's allowance.
        # The sampler's own state independently handles explicit client budgets.
        local = copy(sampling_params)
        local.thinking_token_budget = _allowance(sampling_params)
        return self.state.add_request(req_idx, local)

    def apply_staged_writes(self):
        self.state.apply_staged_writes()

    def apply(self, logits, ctx):
        self.state.apply(logits, ctx)
        return logits
