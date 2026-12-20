"""Opt-in native thinking allowance for Mini's greedy, model-EOS responses.

Select with --logits-processors vllm_cdna2.models.inkling2_mini.response_policy:MiniResponsePolicy.
This module is loaded only by a candidate vLLM 0.35 server. The original
SamplingParams and parser stay intact. A separate instance of the pinned
thinking processor uses the same THINK/END rules as an explicit allowance.
The allowance resets for each block. Subsequent blocks can still truncate
the response, which must pass the ordinary framing and content checks.
MiniZeroBudgetPolicy is a separate experiment that prevents zero-allowance
requests from opening empty thinking blocks.
"""

from copy import copy

from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor

from vllm_cdna2.models.inkling2_mini.mini_frames import END, EOS, THINK


def _eligible(params):
    # Restrict both policies to unmasked, greedy native frames.
    return not (
        params.max_tokens is None
        or params.ignore_eos
        or params.skip_special_tokens
        or params.eos_token_id != EOS
        or params.temperature != 0
        or params.min_tokens
        or params.stop
        or params.stop_token_ids
        or params.structured_outputs is not None
        or params.allowed_token_ids is not None
        or params.logit_bias
        or params.bad_words
        or params.trace_decode_token_ids is not None
        or params.prompt_logprobs is not None
    )


def _allowance(params):
    if params.thinking_token_budget is not None or not _eligible(params):
        return None
    return max(0, params.max_tokens - 64)


class MiniResponsePolicy(LogitsProcessor):
    """Use vLLM's own per-slot token and speculative-prefix accounting."""

    def __init__(self, vllm_config, req_states):
        # Keep the frontend's import path free of worker-only dependencies.
        from vllm.v1.worker.gpu.sample.thinking_budget import ThinkingBudgetState

        cfg = vllm_config.reasoning_config
        if (
            vllm_config.model_config.hf_config.model_type != "inkling2_loop"
            or cfg is None
            or cfg.reasoning_parser != "inkling"
            or cfg.reasoning_start_token_ids != [THINK]
            or cfg.reasoning_end_token_ids != [END]
            or cfg.natural_reasoning_end_token_ids != [END]
        ):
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


class MiniZeroBudgetPolicy(MiniResponsePolicy):
    """Reserve 64 as before, masking only THINK when the resulting budget is zero."""

    def __init__(self, vllm_config, req_states):
        super().__init__(vllm_config, req_states)
        self.device = req_states.device
        self.zero = [False] * req_states.max_num_reqs
        self.mask = None

    def add_request(self, req_idx, sampling_params):
        # Preserve native END forcing for an already-open block, including
        # resumed requests. Always replace both pieces of recycled slot state.
        active = super().add_request(req_idx, sampling_params)
        budget = sampling_params.thinking_token_budget
        if budget is None:
            budget = _allowance(sampling_params)
        self.zero[req_idx] = budget == 0 and _eligible(sampling_params)
        return active or self.zero[req_idx]

    def apply_staged_writes(self):
        super().apply_staged_writes()
        if any(self.zero):
            import torch
            from vllm.utils.torch_utils import async_tensor_h2d

            self.mask = async_tensor_h2d(self.zero, device=self.device, dtype=torch.bool)
        else:
            self.mask = None

    def apply(self, logits, ctx):
        logits = super().apply(logits, ctx)
        if self.mask is not None:
            # Includes every expanded row of an eligible request. Never lift
            # an existing mask or choose TEXT, a call, an answer or a stop.
            rows = self.mask.index_select(0, ctx.expanded_idx_mapping)
            logits[:, THINK].masked_fill_(rows, -float("inf"))
        return logits
