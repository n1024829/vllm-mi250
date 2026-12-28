"""Verify packed strides, independent page tails and cache budget boundaries."""

import pytest

from scripts.nano_cache_budget import plan


@pytest.mark.parametrize("depth,block", list(enumerate([1408, 1152, 1216, 1280])))
def test_page_boundaries(depth, block):
    lengths = [1, block - 1, block, block + 1]
    p = plan(lengths, depth=depth)
    assert p["block_tokens"] == block and p["sparse_blocks"] == 5
    assert p["recurrent_blocks"] == 16 * (depth + 1)
    assert p["total_blocks"] == 6 + 16 * (depth + 1)
    assert p["page_tail_bytes"] == (2 * block - 1) * (5280 + 1156 * bool(depth))
    assert p["state_padding_bytes"] >= 0
    assert p["pool_bytes"] == sum(
        p[key]
        for key in ("sparse_bytes", "recurrent_bytes", "page_tail_bytes", "state_padding_bytes", "null_bytes")
    )
    assert (
        p["pool_bytes"] == sum(plan([n], depth=depth)["pool_bytes"] for n in lengths) - 3 * p["block_bytes"]
    )


@pytest.mark.parametrize("users", [1, 2, 4, 8, 16, 32])
def test_full_peer_and_partial_block(users):
    lengths = [4096] * users
    required = plan(lengths)["allocation_bytes"]
    assert plan(lengths)["pool_bytes"] == (7 * users + 1) * 1408 * 5280
    assert plan(lengths, cache_bytes=required - 1)["spare_blocks"] == -1
    assert plan(lengths, cache_bytes=required)["spare_blocks"] == 0
    larger = plan(lengths + [4096])["allocation_bytes"]
    assert plan(lengths, cache_bytes=larger - 1)["extra_full_peers"] == 0
    assert plan(lengths, cache_bytes=larger)["extra_full_peers"] == 1


def test_index_topk_does_not_bound_cache_residency():
    full = plan([1048576])
    assert full["sparse_bytes"] == 1048576 * 5280
    assert full["recurrent_bytes"] == plan([2048])["recurrent_bytes"]
    assert full["sparse_blocks"] == 745


@pytest.mark.parametrize("blocks,mapped", [(664, 4936695808), (700, 5205131264)])
def test_mi210_forward_mapping_receipts(blocks, mapped):
    # 12297: compare physical capacity, not the live demand of four users.
    p = plan([4096] * 4, cache_bytes=mapped)
    assert p["total_blocks"] + p["spare_blocks"] == blocks
    assert (blocks * p["block_bytes"] + 2**21 - 1) // 2**21 * 2**21 == mapped
    assert plan([4096] * 4, cache_bytes=mapped - 1)["spare_blocks"] == p["spare_blocks"] - 1


@pytest.mark.parametrize("granule", [4096, 2**21])
@pytest.mark.parametrize("depth", range(4))
def test_shared_rocm_allocation_and_peer_cutoffs(depth, granule):
    for users in range(1, 9):
        lengths = [4096] * users
        current = plan(lengths, depth=depth, granule=granule)
        needed = (current["pool_bytes"] + granule - 1) & -granule
        assert current["allocation_bytes"] == needed
        assert current["allocation_tail_bytes"] == needed - current["pool_bytes"]
        opts = dict(depth=depth, granule=granule)
        assert plan(lengths, **opts, cache_bytes=needed - 1)["spare_blocks"] == -1
        assert plan(lengths, **opts, cache_bytes=needed)["spare_blocks"] == 0
        if users > 1:
            assert plan(lengths[:-1], **opts, cache_bytes=needed - 1)["extra_full_peers"] == 0
            assert plan(lengths[:-1], **opts, cache_bytes=needed)["extra_full_peers"] == 1


@pytest.mark.parametrize("lengths", [[], [0], [True], [1.5], [1, 1048577]])
def test_bad_lengths(lengths):
    with pytest.raises(ValueError):
        plan(lengths)


@pytest.mark.parametrize(
    "opts",
    [
        dict(depth=True),
        dict(depth=4),
        dict(cache_bytes=-1),
        dict(cache_bytes=1.5),
        dict(granule=0),
        dict(granule=True),
    ],
)
def test_bad_budget(opts):
    with pytest.raises(ValueError):
        plan([4096], **opts)
