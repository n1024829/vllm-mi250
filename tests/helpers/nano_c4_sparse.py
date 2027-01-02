"""Four disjoint Nano page tables with stale tails and a surviving decode row."""

import torch

from vllm_cdna2.models.mistral5_nano.sparse import Batch, Paged, page_bytes


def mixed_steps(device):
    rng = torch.Generator().manual_seed(522)
    size = 1408
    # Leave page zero poisoned, including its scales. Never map unused pages.
    cache = torch.full((9, size, page_bytes(False)), 255, dtype=torch.uint8)
    pages = Paged(cache, False)

    def inputs(n, *shape):
        return torch.randn(n, *shape, generator=rng).bfloat16()

    def batch(table, starts, widths, padding=0):
        req = torch.repeat_interleave(torch.arange(len(widths)), torch.tensor(widths))
        pos = torch.cat([torch.arange(n) + start for n, start in zip(widths, starts, strict=True)])
        slots = table[req, pos // size].long() * size + pos % size

        def pad(x, value):
            return torch.nn.functional.pad(x, (0, padding), value=value)

        return Batch(table, pad(slots, -1), pad(req.int(), -1), pad(pos.int() + 1, 0), int(pos.max()) + 1)

    table = torch.tensor([[6, 2, -1], [4, 8, 3], [7, -1, -1], [1, 5, -1]], dtype=torch.int32)
    starts = [2048, 2816, 0, 63]
    history = batch(table, [0] * 4, starts)
    n = len(history.slots)
    pages.write(history, inputs(n, 128), inputs(n, 512))
    # Cross the 64-query scratch boundary. Cancel the last three owners,
    # keep the first one decoding and reuse dirty pages for new short prompts.
    refill = torch.tensor([[6, 2, -1], [8, -1, -1], [1, -1, -1], [4, -1, -1]], dtype=torch.int32)
    steps = [
        batch(table, starts, [1, 1, 63, 1], padding=1),
        batch(refill, [2049, 0, 0, 0], [1, 14, 1, 1]),
    ]
    result = []
    for step in steps:
        n = len(step.slots)
        tensors = step.table, step.slots, step.requests, step.ends
        m = Batch(*(x.to(device) for x in tensors), step.maximum)
        args = (inputs(n, 16, 256), inputs(n, 512), inputs(n, 4, 128), inputs(n, 128), inputs(n, 4))
        result.append((m, tuple(x.to(device) for x in args)))
    return cache.to(device), result
