"""Row identity simulations, using the emulator's real paged writer on CPU."""

import pytest
import torch

from vllm_cdna2.catalog import MINI, models
from vllm_cdna2.kernels.common.reference.numerics import visits
from vllm_cdna2.models.inkling2 import dspark_cpu, dspark_emulate

PAGE = 16
HIT = 1088


def owners():
    c = models()[MINI]["config"]["text_config"]
    for layer, loop in visits(c):
        yield ("target", layer, loop), 1024 if layer in c["local_layer_ids"] else None
        yield ("conv", layer, loop), c["sconv_kernel_size"] - 1
    for layer, window in enumerate((1024, None, 1024)):
        yield ("draft", layer, 0), window


def write(pages, table, positions, owner, request, rejected=0):
    """Rows encode absolute position, cache owner and which branch produced them."""
    slots = table[positions // PAGE] * PAGE + positions % PAGE
    slots[table[positions // PAGE] == 0] = -1
    if rejected:
        slots[-rejected:] = -1
    keys = torch.stack([positions, torch.full_like(positions, owner)], dim=-1)[:, None]
    values = torch.stack([torch.full_like(positions, request), -positions], dim=-1)[:, None]
    dspark_emulate.write(None, keys, values, pages, slots)


def verify(pages, table, end, owner, request, window):
    pos = torch.arange(max(0, end - window) if window else 0, end)
    data = pages[table[pos // PAGE], 0, pos % PAGE]
    expected = torch.stack([pos, torch.full_like(pos, owner), (pos >= HIT) * request, -pos], dim=-1)
    torch.testing.assert_close(data, expected, rtol=0, atol=0)


@pytest.mark.parametrize("extra,rejected", [(0, 7), (1, 3), (15, 0)])
def test_all_passes_and_draft_at_branch(extra, rejected):
    # A contiguous shared prefix, request-private tails in two different orders.
    count = HIT // PAGE
    tail = 36
    shared = torch.arange(1, count + 1)
    tables = [
        torch.cat([shared, torch.arange(count + 1 + i * tail, count + 1 + (i + 1) * tail)]) for i in range(2)
    ]
    banks = list(owners())
    assert len(set(k for k, _ in banks)) == len(banks) == 99
    for owner, (key, window) in enumerate(banks, 1):
        pages = torch.full((1 + count + 2 * tail, 1, PAGE, 4), -777)
        a, b = [t.clone() for t in tables]
        if window:
            a[: (HIT - window) // PAGE] = b[: (HIT - window) // PAGE] = 0
        write(pages, a, torch.arange(HIT), owner, 0)
        frozen = pages[: count + 1].clone()
        for i, (table, suffix) in enumerate(((a, 512 + extra), (b, 9 + extra)), 1):
            verify(pages, table, HIT, owner, i, window)
            # The next prefill chunk must overwrite speculative scratch from the first.
            start = HIT
            while start < HIT + suffix:
                end = min(start + 512, HIT + suffix)
                write(pages, table, torch.arange(start, end), owner, i)
                if key[0] == "draft":
                    write(pages, table, torch.arange(end, end + 8), owner, -i)
                start = end
            verify(pages, table, start, owner, i, window)
        for i, table, suffix, reject in ((2, b, 9 + extra, 7 - rejected), (1, a, 512 + extra, rejected)):
            pos = torch.arange(HIT + suffix, HIT + suffix + 8)
            write(pages, table, pos, owner, i, reject)
            end = HIT + suffix + 8 - reject
            verify(pages, table, end, owner, i, window)
            if key[0] == "draft" and reject:
                # A rejected row must never replace the old mask KV with committed context.
                assert pages[table[end // PAGE], 0, end % PAGE, 2] == -i
            write(pages, table, torch.arange(end, end + 8), owner, i)
            verify(pages, table, end + 8, owner, i, window)
        verify(pages, b, HIT + 9 + extra + 1 + rejected + 8, owner, 2, window)
        assert torch.equal(pages[: count + 1], frozen) and (pages[0] == -777).all()


@pytest.mark.parametrize("corruption", ["omit", "stale", "other_request", "wrong_pass", "missing_local"])
def test_sentinel_oracle_rejects_corruption(corruption):
    table = torch.arange(1, HIT // PAGE + 3)
    pages = torch.full((len(table) + 1, 1, PAGE, 4), -777)
    write(pages, table, torch.arange(HIT), 7, 0)
    write(pages, table, torch.arange(HIT, HIT + 8), 7, 1)
    if corruption == "omit":
        table[0] = 0
    elif corruption == "missing_local":
        table[-3] = 0
    else:
        write(
            pages,
            table,
            torch.tensor([HIT + 3]),
            8 if corruption == "wrong_pass" else 7,
            {"stale": -1, "other_request": 2, "wrong_pass": 1}[corruption],
        )
    with pytest.raises(AssertionError):
        verify(pages, table, HIT + 8, 7, 1, 1024 if corruption == "missing_local" else None)


@pytest.mark.parametrize("stop", [1, 2, 5, 8, 9])
def test_natural_eos_can_cut_a_proposal_block(stop):
    def target(ids):
        return torch.tensor(ids), list(range(1, len(ids) + 1))

    def propose(taps, anchor):
        return list(range(anchor + 1, anchor + 8)), {}

    result = dspark_cpu.decode(target, propose, [0], 2, eos=stop)
    assert result["finish"] == "eos" and result["generated"] == list(range(1, stop + 1))
    assert result["parity"] and result["accepted"] == min(stop - 1, 7)
    assert result["proposed"] == (0 if stop == 1 else 7)
