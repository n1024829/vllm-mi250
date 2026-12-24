"""Synthetic M2.12 routes. CPU sorting time and logical payloads only."""

from collections import Counter
from statistics import median
from timeit import repeat

import torch

from vllm_cdna2.models.mistral5_nano.candidate import Ordered


def cases():
    ten = torch.arange(10, dtype=torch.int32)
    yield "repeat", ten.repeat(512, 1)
    yield "odd", ten.repeat(17, 1)
    yield "disjoint", torch.arange(170, dtype=torch.int32).reshape(17, 10)
    skew = ten.repeat(17, 1)
    skew[:, 0] = 511
    skew[:, 1:] = torch.arange(153, dtype=torch.int32).reshape(17, 9)
    yield "skew", skew
    rng = torch.Generator().manual_seed(12)
    for n in (512, 504):
        yield (
            "shuffled",
            torch.stack([torch.randperm(512, generator=rng, dtype=torch.int32)[:10] for _ in range(n)]),
        )


def main():
    torch.set_num_threads(2)
    target = object.__new__(Ordered)
    target.expert_dispatch = Counter()
    target.expert_reuse = True
    # Two matrices, each with packed nibbles and one byte per 32 weights.
    per_slot = 2 * 4096 * 768 * 17 // 32
    for case, ids in cases():
        owners, slots = target.expert_routes(ids)
        count = ids.numel()
        pairs = int((owners[::2] == owners[1::2]).sum())
        assert torch.equal(ids.flatten()[slots], owners)
        timings = [t * 1e4 for t in repeat(lambda: target.expert_routes(ids), number=100, repeat=7)]
        print(
            case,
            len(ids),
            pairs,
            count * per_slot,
            (count - pairs) * per_slot,
            "sort us",
            *(round(t, 2) for t in (median(timings), min(timings), max(timings))),
        )


if __name__ == "__main__":
    main()
