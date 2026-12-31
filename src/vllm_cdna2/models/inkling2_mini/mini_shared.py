"""Opt-in scheduler for the packed Mini shared-prefix serving profile."""

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.single_type_kv_cache_manager import DFlashSlidingWindowManager

from vllm_cdna2.models.inkling2_mini.mini_kv_dspark import retain_draft_history, validate_shared


class SharedPrefixScheduler(AsyncScheduler):
    """Keep the local draft tail for readers branching before the producer's suffix."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        profile = validate_shared(self.vllm_config)
        retain_draft_history(self.kv_cache_manager.coordinator, DFlashSlidingWindowManager, profile=profile)
