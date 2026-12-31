"""Opt-in static DSpark experiments. Keep network and verifier geometry separate."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Width:
    draft: int
    verify: int

    @property
    def schedule(self):
        return [(1, 16, 4)] if self.draft != self.verify else None


ARMS = {"seven": Width(7, 7), "trim4": Width(7, 4), "direct4": Width(4, 4)}
ENV = "VLLM_CDNA2_MINI_WIDTH"


def schedule(spec):
    rows = getattr(spec, "num_speculative_tokens_per_batch_size", None)
    return None if rows is None else [tuple(row) for row in rows]


def width(name=None):
    if name is None:
        return ARMS["seven"]
    if name not in ARMS:
        raise ValueError("Unknown Mini width experiment")
    return ARMS[name]


def configure(spec, arm, capture):
    """Validate the publisher's geometry before adapting the in-memory config."""
    from copy import copy

    from vllm_cdna2.models.inkling2.dspark import validate_spec

    sizes = width(arm)
    if spec.num_speculative_tokens != sizes.draft or schedule(spec) != sizes.schedule:
        raise ValueError("Unexpected Mini draft width or scheduler policy")
    if getattr(spec.target_parallel_config, "tensor_parallel_size", 1) != 1:
        raise ValueError("Mini width diagnostics require TP1")
    original = copy(spec)
    original.num_speculative_tokens = 7
    validate_spec(original, capture)
    if sizes.draft == 4:
        hf = spec.draft_model_config.hf_config
        hf.draft_block_size = 5
        hf.dspark_block_size = 4


def check_worker(worker, name):
    sizes = width(name)
    config = worker.vllm_config
    spec = config.speculative_config
    if (
        worker.num_query_per_req != sizes.draft + 1
        or worker.num_speculative_steps != sizes.draft
        or config.cache_config.enable_prefix_caching
        or config.model_config.max_model_len != 4096
        or config.scheduler_config.max_num_seqs != 16
        or config.scheduler_config.max_num_batched_tokens != 512
        or schedule(spec) != sizes.schedule
        or spec.draft_model_config.hf_config.draft_block_size != sizes.draft + 1
    ):
        raise ValueError("Unexpected runtime Mini width, cache or scheduler settings")
    return dict(width_arm=name, verified_width=sizes.verify, draft_rows=sizes.draft + 1)
