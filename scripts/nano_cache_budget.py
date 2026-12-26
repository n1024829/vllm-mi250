"""Offline per-rank cache demand for the pinned Nano BLHNC hybrid layout."""

import argparse
import json

from vllm_cdna2.models.mistral5_nano.layout import hf_config, layers


def ceildiv(n, d):
    return (n + d - 1) // d


def plan(lengths, *, depth=0, cache_bytes=None, granule=2**21):
    """Model resident positions including any lookahead, no prefix sharing.

    Each length is an independent capacity bound. cache_bytes is the physical
    budget for the cache after all non-cache allocations and reserves. The
    default mapping granule fits the single-segment MI210 receipts in 12297.
    Supply the actual buffer granularity for other runtime configurations.
    """
    maximum = hf_config()["max_position_embeddings"]
    if type(depth) is not int or depth not in range(4):
        raise ValueError("Expected depth 0 through 3")
    if not lengths or not all(type(n) is int and 1 <= n <= maximum for n in lengths):
        raise ValueError("Invalid resident token count")
    if cache_bytes is not None and (type(cache_bytes) is not int or cache_bytes < 0):
        raise ValueError("Invalid cache budget")
    if type(granule) is not int or granule <= 0:
        raise ValueError("Invalid mapping granule")

    types = [kind for _, kind, _ in layers()]
    if (types.count("M"), types.count("*")) != (32, 8):
        raise ValueError("Recheck packed groups for new Nano geometry")
    # Index key and scale plus K/V (target FP8 groups, draft BF16).
    target = 8 * (128 + 4 + 512 + 4 * 4)
    draft = 128 + 4 + 512 * 2 if depth else 0
    state = (3 + depth) * 16896 * 2 + 24 * 64 * 128 * 4
    # Default 16-token backend alignment, 64-token packing granularity.
    # Eight states per group must fit the attention group's block stride.
    block = 64 * ceildiv(8 * state, 64 * (target + draft))
    stride = block * (target + draft)
    groups = ceildiv(32, stride // state)
    state_blocks = len(lengths) * groups * (depth + 1)
    kv_blocks = sum(ceildiv(n, block) for n in lengths)
    blocks = 1 + state_blocks + kv_blocks  # reserve block zero
    pool = blocks * stride
    # ExtensibleKVCache.physical_bytes_for rounds each segment independently.
    # This BLHNC plan models one segment shared by all packed layers.
    allocation = ceildiv(pool, granule) * granule
    sparse = sum(lengths) * (target + draft)
    recurrent = state * 32 * len(lengths) * (depth + 1)
    result = dict(
        users=len(lengths),
        depth=depth,
        block_tokens=block,
        block_bytes=stride,
        sparse_blocks=kv_blocks,
        recurrent_blocks=state_blocks,
        total_blocks=blocks,
        pool_bytes=pool,
        mapping_granule_bytes=granule,
        allocation_bytes=allocation,
        allocation_tail_bytes=allocation - pool,
        sparse_bytes=sparse,
        recurrent_bytes=recurrent,
        page_tail_bytes=kv_blocks * stride - sparse,
        state_padding_bytes=state_blocks * stride - recurrent,
        null_bytes=stride,
    )
    if cache_bytes is not None:
        # Signed, so an undersized pool retains the actual deficit.
        spare = cache_bytes // granule * granule // stride - blocks
        result["spare_blocks"] = spare
        result["extra_full_peers"] = max(0, spare) // (groups * (depth + 1) + ceildiv(max(lengths), block))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=0)
    parser.add_argument("--cache-bytes", type=int)
    parser.add_argument("--granule", type=int, default=2**21, help="Physical mapping granule in bytes")
    parser.add_argument("--lengths", type=int, nargs="+", help="one resident length per user")
    args = parser.parse_args()
    vectors = (
        [args.lengths]
        if args.lengths
        else ([n] * users for n in (4096, 32768, 262144, 1048576) for users in (1, 2, 4, 8, 16, 32))
    )
    for vector in vectors:
        print(
            json.dumps(
                dict(
                    lengths=vector,
                    **plan(vector, depth=args.depth, cache_bytes=args.cache_bytes, granule=args.granule),
                )
            )
        )
