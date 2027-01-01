"""Reconcile both 12524 lanes and reject damaged ownership records."""

from types import SimpleNamespace as NS

import pytest

from scripts.nano_capacity import Slot, reconcile


@pytest.mark.parametrize(
    "blocks,mapped,peak,free",
    [
        (710, 5278531584, 57869930496, 4636803072),
        (837, 6224347136, 57482100736, 3992977408),
    ],
)
def test_physical_receipts(blocks, mapped, peak, free):
    memory = dict(blocks=blocks, mapped=mapped, peak=peak, free=free)
    assert reconcile(262144, memory) == dict(
        required=192,
        minimum_mapped=1428160512,
        spare=blocks - 192,
        mapping_tail=mapped - blocks * 7434240,
    )
    for key, value in (("blocks", 192), ("mapped", mapped + 1), ("free", 0), ("peak", True)):
        with pytest.raises(ValueError):
            reconcile(262144, {**memory, key: value})
    with pytest.raises(ValueError, match="Insufficient"):
        reconcile(262144, dict(memory, blocks=191, mapped=((191 * 7434240 + 2**21 - 1) // 2**21) * 2**21))


def test_reject_stale_or_aliased_pages():
    ids = [[5], [1], [2], [3], [4]]
    pool = NS(get_num_free_blocks=lambda: pool.free, free=191)
    req = NS(num_computed_tokens=512)
    groups = [NS(block_size=1408, page_size_bytes=7434240)]
    groups.extend(NS(block_size=262144, page_size_bytes=7102464) for _ in range(4))
    slot = Slot(
        NS(
            kv_cache_manager=NS(block_pool=pool, get_block_ids=lambda rid: ids),
            kv_cache_config=NS(num_blocks=192, kv_cache_groups=groups),
            requests={"a": req},
            max_num_scheduled_tokens=512,
            max_num_running_reqs=1,
            max_model_len=262144,
            cache_config=NS(enable_prefix_caching=False),
            scheduler_config=NS(async_scheduling=False),
            num_spec_tokens=0,
        )
    )
    step = NS(num_scheduled_tokens={"a": 512}, preempted_req_ids=None)
    pool.free = 186
    slot.step(step, "a")
    with pytest.raises(ValueError, match="Leaked"):
        slot.release()
    with pytest.raises(ValueError, match="owner"):
        slot.step(step, "b")
    with pytest.raises(ValueError, match="Stale"):
        slot.step(step, "a")
    req.num_computed_tokens = 1024
    for bad in (0, 1, 192, 6):
        ids[0][0] = bad
        with pytest.raises(ValueError, match="Aliased|changed"):
            slot.step(step, "a")
    ids[0][0] = 5
    ids[1], ids[2] = ids[2], ids[1]
    with pytest.raises(ValueError, match="changed"):
        slot.step(step, "a")
