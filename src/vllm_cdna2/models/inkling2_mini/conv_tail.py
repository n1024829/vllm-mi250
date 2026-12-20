"""Mini-only convolution history. Hold the last taps and prefix checkpoints.

Only the isolated wheel selects this manager. No scheduler modifications.
"""

import os
from dataclasses import dataclass
from pathlib import Path

from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager, SlidingWindowManager

from vllm_cdna2.io import save
from vllm_cdna2.models.inkling2_mini.mini_kv import validate


class ConvTailManager(DFlashSlidingWindowManager):
    """Keep ordinary sliding-window hit rules, including shared or periodic boundaries."""

    @dataclass(frozen=True, slots=True)
    class Params(DFlashSlidingWindowManager.Params):
        keep_prefix: bool = False

    find_longest_cache_hit = classmethod(SlidingWindowManager.find_longest_cache_hit.__func__)
    reachable_block_mask = classmethod(SlidingWindowManager.reachable_block_mask.__func__)

    @classmethod
    def max_admission_blocks(cls, config, block_size, max_in_flight_tokens, max_model_len):
        p = config.params
        if (
            block_size != 8
            or p.sliding_window != 4
            or p.extra_retained_tokens
            or p.num_speculative_tokens
            or p.num_lookahead_tokens
            or p.max_in_flight_steps not in (1, 2)
        ):
            raise ValueError("Unsupported Mini tail geometry")
        # Each live chunk and the preceding committed window can span two
        # pages. A 32-aligned prefix needs just the page ending at that hit.
        chunks = 2 * (p.max_in_flight_steps + 1)
        checkpoints = (max_in_flight_tokens + 31) // 32 + 1 if p.keep_prefix else 0
        dense = SlidingWindowManager.max_admission_blocks(
            config, block_size, max_in_flight_tokens, max_model_len
        )
        return min(dense, chunks + checkpoints)

    def __init__(self, kv_cache_group, **kwargs):
        super().__init__(kv_cache_group, **kwargs)
        if (
            self.block_size != 8
            or self.scheduler_block_size != 32
            or self.dcp_world_size != 1
            or self._null_block.block_id != 0
            or self.enable_caching != self.manager_config.params.keep_prefix
        ):
            raise ValueError("Expected 8-token conv pages, null page 0 and 32-token scheduling")
        self._reported = False

    def _checkpoints(self, start, end):
        if not self.enable_caching:
            return range(0)
        if self.cache_hit_alignment_tokens != 32:
            raise ValueError("Unexpected prefix hit alignment")
        # Every possible hybrid hit has its three preceding taps in a single page.
        # Keep even partial pages destined for a boundary across split writes.
        return range(start + (3 - start) % 4, end, 4)

    def get_num_blocks_to_allocate(
        self,
        request_id,
        num_tokens,
        new_computed_blocks,
        total_computed_tokens,
        num_local_computed_tokens,
        num_tokens_main_model,
        apply_admission_cap=False,
        prefill_end=0,
    ):
        if num_tokens != num_tokens_main_model or total_computed_tokens != num_local_computed_tokens:
            raise ValueError("Speculation and KV transfer are unsupported")
        if apply_admission_cap:
            return self.get_num_blocks_to_reserve(request_id, num_tokens)
        base = super().get_num_blocks_to_allocate(
            request_id,
            num_tokens,
            new_computed_blocks,
            total_computed_tokens,
            num_local_computed_tokens,
            num_tokens_main_model,
            False,
            prefill_end,
        )
        start = len(self.req_to_blocks.get(request_id, ())) + len(new_computed_blocks)
        end = self._num_unbacked_leading_blocks(num_tokens_main_model)
        return base + len(self._checkpoints(start, end))

    def allocate_new_blocks(self, request_id, num_tokens, num_tokens_main_model):
        if num_tokens != num_tokens_main_model or request_id in self._partial_hit_reqs:
            raise ValueError("Unexpected speculative or partial allocation")
        start = len(self.req_to_blocks.get(request_id, ()))
        end = self._num_unbacked_leading_blocks(num_tokens_main_model)
        checkpoints = self._checkpoints(start, end)
        result = super().allocate_new_blocks(request_id, num_tokens, num_tokens_main_model)
        if checkpoints:
            blocks = self.req_to_blocks[request_id]
            extra = self.block_pool.get_new_blocks(len(checkpoints))
            for index, block in zip(checkpoints, extra, strict=True):
                if not blocks[index].is_null or not result[index - start].is_null:
                    raise ValueError("Attempted to overwrite a live convolution page")
                result[index - start] = blocks[index] = block
            if self._record_new_block_ids:
                self.new_block_ids.extend(b.block_id for b in extra)
        if not self._reported and end - start > len(checkpoints):
            self._reported = True
            if directory := os.environ.get("VLLM_CDNA2_EVIDENCE_DIR"):
                save(
                    Path(directory) / f"conv-tail-{self.kv_cache_group_id}.json",
                    dict(
                        group=self.kv_cache_group_id,
                        pages=len(result),
                        null=end - start - len(checkpoints),
                        checkpoints=len(checkpoints),
                        prefix=self.enable_caching,
                        block=self.block_size,
                        cap=self.max_admission_blocks_per_request,
                    ),
                )
        return result


def layer_config(config, ordinary):
    validate(config, os.environ.get("VLLM_CDNA2_CONV_TAIL"))
    if (
        config.scheduler_config.max_num_seqs != 1
        or config.max_concurrent_batches not in (1, 2)
        or ordinary.manager_config.params.sliding_window != 4
        or ordinary.spec.block_size != 4
    ):
        raise ValueError("Expected ordinary one-request Mini with four-tap convolutions")
    return ConvTailManager.layer_config(
        ordinary.spec,
        sliding_window=4,
        keep_prefix=config.cache_config.enable_prefix_caching,
        max_in_flight_steps=config.max_concurrent_batches,
    )
