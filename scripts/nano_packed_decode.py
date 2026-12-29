"""One-row post-selection attention experiment for Nano #240. No serving changes."""

from dataclasses import dataclass
from math import ceil

TOP = 2048
PAGE = 1408
# Feed the same graph full tiles, tail tiles and the paired reduction boundary.
LENGTHS = {
    128: (128, 1, 7, 8, 15, 16, 17, 63, 64, 65, 127),
    TOP: (4096, 2048, 2049, 255, 256, 257, 1408, 1409, 2047, 3969),
}


@dataclass(frozen=True)
class Case:
    width: int
    length: int
    reverse: bool = False

    def __post_init__(self):
        if (
            type(self.width) is not int
            or self.width not in LENGTHS
            or type(self.length) is not int
            or not 1 <= self.length <= self.maximum
            or type(self.reverse) is not bool
        ):
            raise ValueError("Invalid one-row attention case")

    @property
    def maximum(self):
        return 128 if self.width == 128 else 4096

    @property
    def table(self):
        # Pages 0 and 2 stay poisoned. Reverse ownership between replays.
        blocks = (3, 5, 1) if self.reverse else (5, 1, 3)
        return blocks[: ceil(self.maximum / PAGE)]

    def slot(self, pos):
        block, offset = divmod(pos, PAGE)
        if not 0 <= pos < self.length:
            raise ValueError("Invalid causal position")
        return self.table[block] * PAGE + offset

    def selection(self):
        # Below TOP use causal order. Above TOP spread the selected subset
        # across the full history, then permute its rank order.
        if self.length <= TOP:
            return tuple(range(self.length)) + (-1,) * (TOP - self.length)
        chosen = [((i + 1) * self.length // TOP) - 1 for i in range(TOP)]
        return tuple(chosen[(317 * i + 13) % TOP] for i in range(TOP))


def buffers(width, device):
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5_nano.sparse import Batch, Paged, page_bytes

    first = Case(width, 1)
    raw = torch.empty((6, PAGE, page_bytes(False)), dtype=torch.uint8, device=device)
    pages = Paged(raw, False)
    batch = Batch(
        torch.empty((1, len(first.table)), dtype=torch.int32, device=device),
        torch.empty(1, dtype=torch.int64, device=device),
        torch.zeros(1, dtype=torch.int32, device=device),
        torch.empty(1, dtype=torch.int32, device=device),
        first.maximum,
    )
    q = torch.empty((1, 16, 256), dtype=torch.bfloat16, device=device)
    ids = torch.empty((1, TOP), dtype=torch.int32, device=device)
    lut = torch.arange(256, dtype=torch.uint8).view(cpu.FP8).float().to(device)
    return pages, batch, q, ids, lut


def populate(inputs, case):
    """Update captured buffers in place. Leave every unselected cache row poisoned."""
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu

    pages, batch, q, ids, _ = inputs
    if batch.maximum != case.maximum or pages.draft or pages.p != PAGE:
        raise ValueError("Mismatched graph fixture")
    rng = torch.Generator().manual_seed(240 + case.length + 4096 * int(case.reverse))
    selected = case.selection()
    positions = [case.slot(x) for x in selected if x >= 0]
    page, offset = zip(*(divmod(x, PAGE) for x in positions), strict=True)
    data = torch.randn((len(positions), 512), generator=rng)
    # Distinct scales in all four groups exercise both unpack modes.
    data.view(-1, 4, 128).mul_(torch.tensor([0.25, 2.0, 0.5, 4.0])[None, :, None])
    packed = cpu.fp8_rows(data)
    device = q.device
    pages.cache.fill_(255)
    pages.kv[torch.tensor(page, device=device), torch.tensor(offset, device=device)] = packed.to(device)
    q.copy_(torch.randn(q.shape, generator=rng))
    ids.copy_(torch.tensor([selected], dtype=ids.dtype))
    batch.table.copy_(torch.tensor([case.table], dtype=batch.table.dtype))
    batch.slots.fill_(case.slot(case.length - 1))
    batch.ends.fill_(case.length)
    pages.check(batch)


def launch(inputs, width, packed):
    """Exercise the two real post-selection call sites with the same page table and IDs."""
    pages, batch, q, ids, lut = inputs
    if (
        width not in LENGTHS
        or batch.maximum != Case(width, 1).maximum
        or pages.draft
        or q.shape != (1, 16, 256)
        or ids.shape != (1, TOP)
        or len(batch.slots) != 1
        or type(packed) is not bool
    ):
        raise ValueError("Expected one Nano target query at a supported graph width")

    from vllm_cdna2.models.mistral5_nano.candidate import gather
    from vllm_cdna2.models.mistral5_nano.ordered_attention import attend_rows
    from vllm_cdna2.models.mistral5_nano.prefill_attention import attention_chunk

    if packed:
        return attention_chunk(pages, batch, q, ids, width, lut)
    rows, live = gather(pages, batch, ids, 0, width)
    return attend_rows(q, rows, live, lut, mode="ordered")


def long_step(ordered, pages, batch, q, kv, iq, key, weights, *, observe=None):
    """Replace only the last operation of Ordered.attend in a 4K graph experiment."""
    if (
        ordered.context_limit != 4096
        or batch.maximum != 4096
        or q.shape != (1, 16, 256)
        or len(batch.slots) != 1
        or pages.draft
        or pages.index_mode != "scalar"
        or pages.p != PAGE
    ):
        raise ValueError("Expected one ordered Nano target row at the 4K graph bound")
    pages.write(batch, key, kv)
    ids = pages.select(batch, iq, weights)
    out = launch((pages, batch, q, ids, ordered.lut), TOP, True)
    if observe is not None:
        observe(ids, out)
    return out
