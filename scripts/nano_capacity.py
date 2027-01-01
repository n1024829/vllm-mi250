"""Instrument a synchronous, single-slot Nano pressure run outside timing."""

from scripts.nano_cache_budget import ceildiv, plan
from vllm_cdna2.models.mistral5_nano.nano_full import require


def reconcile(length, memory):
    """Check a #62 physical receipt, independently of live allocator peaks."""
    keys = ("mapped", "blocks", "peak", "free")
    require(all(type(memory[k]) is int and memory[k] > 0 for k in keys), "Invalid memory counters")
    budget = plan([length], cache_bytes=memory["mapped"])
    blocks = memory["blocks"]
    packed = blocks * budget["block_bytes"]
    granule = budget["mapping_granule_bytes"]
    require(ceildiv(packed, granule) * granule == memory["mapped"], "Unexpected mapping")
    require(blocks >= budget["total_blocks"], "Insufficient committed blocks")
    return dict(
        required=budget["total_blocks"],
        minimum_mapped=budget["allocation_bytes"],
        spare=blocks - budget["total_blocks"],
        mapping_tail=memory["mapped"] - packed,
    )


class Slot:
    """Check the live block table after schedule and before processing output."""

    def __init__(self, scheduler):
        self.scheduler = scheduler
        self.manager = scheduler.kv_cache_manager
        self.blocks = scheduler.kv_cache_config.num_blocks
        self.chunk = scheduler.max_num_scheduled_tokens
        require(
            scheduler.max_num_running_reqs == 1
            and scheduler.max_model_len == 262144
            and self.chunk in (256, 512)
            and not scheduler.cache_config.enable_prefix_caching
            and not scheduler.scheduler_config.async_scheduling
            and not scheduler.num_spec_tokens,
            "Expected synchronous target-only 256K slot",
        )
        self.layout = plan([scheduler.max_model_len])
        groups = scheduler.kv_cache_config.kv_cache_groups
        self.order = sorted(range(len(groups)), key=lambda i: groups[i].block_size)
        require(
            [(groups[i].block_size, groups[i].page_size_bytes) for i in self.order]
            == [(self.layout["block_tokens"], self.layout["block_bytes"])]
            + [(262144, self.layout["recurrent_bytes"] // 4)] * 4,
            "Unexpected packed groups",
        )
        self.release()

    def release(self):
        require(self.manager.block_pool.get_num_free_blocks() == self.blocks - 1, "Leaked blocks")
        self.rid = None
        self.end = 0
        self.pages = ()
        self.states = ()

    def step(self, output, rid):
        require(not output.preempted_req_ids and list(output.num_scheduled_tokens) == [rid], "Wrong owner")
        require(self.rid in (None, rid), "Missing release")
        size = output.num_scheduled_tokens[rid]
        end = self.end + size
        require(0 < size <= self.chunk and end <= 262144, "Invalid progress")
        require(self.scheduler.requests[rid].num_computed_tokens == end, "Stale request position")
        table = self.manager.get_block_ids(rid)
        require(len(table) == len(self.order), "Missing cache group")
        sparse, *states = (table[i] for i in self.order)
        pages = tuple(sparse)
        recurrent = tuple(i for group in states for i in group)
        require(
            len(pages) == ceildiv(end, self.layout["block_tokens"])
            and len(states) == self.layout["recurrent_blocks"]
            and all(len(group) == 1 for group in states),
            "Wrong live geometry",
        )
        ids = pages + recurrent
        require(
            len(set(ids)) == len(ids)
            and all(0 < i < self.blocks for i in ids)
            and self.manager.block_pool.get_num_free_blocks() == self.blocks - 1 - len(ids),
            "Aliased, null or unaccounted block",
        )
        require(
            pages[: len(self.pages)] == self.pages and (not self.states or recurrent == self.states),
            "Live pages changed",
        )
        self.rid, self.end, self.pages, self.states = rid, end, pages, recurrent
