"""Regression cases adapted from vLLM #75400 and Mistral #13 for the Nano page ABI."""

import sys
from types import SimpleNamespace

import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano import sparse


def ints(seq):
    return torch.tensor(seq, dtype=torch.int32)


def test_index_opt_in(monkeypatch):
    pages = torch.zeros(2, 16, 660, dtype=torch.uint8)
    monkeypatch.delenv("VLLM_CDNA2_NANO_INDEX", raising=False)
    assert sparse.Paged(pages, False).index_mode == "scalar"
    monkeypatch.setenv("VLLM_CDNA2_NANO_INDEX", "mfma")
    assert sparse.Paged(pages, False).index_mode == "mfma"
    monkeypatch.setenv("VLLM_CDNA2_NANO_INDEX", "other")
    with pytest.raises(ValueError, match="VLLM_CDNA2_NANO_INDEX"):
        sparse.Paged(pages, False)


@pytest.mark.parametrize("mode", ["scalar", "mfma", "prepared"])
def test_index_dispatch_and_ties_across_tiles(monkeypatch, mode):
    # Follow the device branch on CPU with scores keyed by the global position.
    # The first 2047 keys win. Two keys in different tiles tie for last place.
    monkeypatch.setenv("VLLM_CDNA2_NANO_INDEX", mode)
    cache = sparse.Paged(torch.zeros(2, 16, 660, dtype=torch.uint8), False)
    cache.cache = SimpleNamespace(is_cuda=True)
    calls = []

    packs = []

    def prepare(q):
        assert q.shape == (17, 4, 128) and not q.is_contiguous()
        packs.append(torch.arange(len(q), dtype=torch.uint8)[:, None].repeat(1, 528))
        return packs[-1]

    def score(_, q, w, table, req, ends, out, start, page, mfma, *, prepared):
        assert prepared == (mode == "prepared")
        if prepared:
            assert q.data_ptr() == packs[-1][0 if len(q) == 16 else 16].data_ptr()
        assert page == 16 and mfma == (mode == "mfma")
        assert q.is_contiguous() and w.is_contiguous()
        calls.append((len(q), start, out.shape[1]))
        pos = torch.arange(start, start + out.shape[1])
        out.fill_(0)
        out[:, pos < 2047] = 2
        out[:, (pos == 4095) | (pos == 4096)] = 1
        out.masked_fill_(pos[None] >= ends[:, None], -torch.inf)

    monkeypatch.setitem(
        sys.modules,
        "vllm_cdna2.models.mistral5_nano.ops",
        SimpleNamespace(launch_index=score, prepare_index=prepare),
    )
    m = sparse.Batch(ints([[0]]), torch.arange(17), ints([0] * 16 + [-1]), ints([4111] * 16 + [0]), 4111)
    ids = cache.select(m, torch.ones(17, 4, 256)[:, :, ::2], torch.ones(17, 8)[:, ::2])
    assert len(packs) == int(mode == "prepared")
    assert calls == [(16, 0, 4096), (16, 4096, 16), (1, 0, 4096), (1, 4096, 16)]
    assert (ids[:16, :2047] == torch.arange(2047)).all()
    assert (ids[:16, -1] == 4095).all() and (ids[16] == -1).all()


@pytest.mark.parametrize("length", [2048, 2049, 4095, 4096])
def test_preparation_follows_live_selection(monkeypatch, length):
    monkeypatch.setenv("VLLM_CDNA2_NANO_INDEX", "prepared")
    pages = sparse.Paged(torch.zeros(2, 16, 660, dtype=torch.uint8), False)
    pages.cache = SimpleNamespace(is_cuda=True)
    calls = []

    def prepare(q):
        calls.append(q[0, 0, 0].item())
        return q.contiguous()

    def score(_, q, w, table, req, ends, out, start, page, mfma, *, prepared):
        assert prepared and not mfma and start == 0
        out.zero_()
        out[:, length:] = -torch.inf
        out[0, length - 1] = q[0, 0, 0]

    monkeypatch.setitem(
        sys.modules,
        "vllm_cdna2.models.mistral5_nano.ops",
        SimpleNamespace(launch_index=score, prepare_index=prepare),
    )
    batch = sparse.Batch(ints([[0]]), torch.tensor([0]), ints([0]), ints([length]), length)
    q = torch.ones(1, 4, 128, dtype=cpu.BF)
    weights = torch.ones(1, 4, dtype=cpu.BF)
    direct = list(range(2048))
    first = pages.select(batch, q, weights)
    assert first[0].tolist() == (direct if length == 2048 else [length - 1, *range(2047)])
    batch.slots.fill_(1)
    q.neg_()
    assert pages.select(batch, q, weights)[0].tolist() == direct
    assert calls == ([] if length == 2048 else [1, -1])


@pytest.mark.parametrize("draft", [False, True])
@pytest.mark.parametrize("p", [16, 64, 1152, 1216, 1280, 1408])
def test_packed_rows_causal_lengths_and_overwrite(p, draft):
    torch.manual_seed(46)
    size = sparse.page_bytes(draft)
    stride = p * size + 16
    raw = torch.full((5, stride), 211, dtype=torch.uint8)
    cache = sparse.Paged(raw[:, :-16].view(5, 1, p, size), draft)
    # Request 0 uses page 3. Request 1 is empty. Request 2 uses page 1.
    meta = SimpleNamespace(
        num_actual_tokens=6,
        num_reqs=3,
        query_start_loc=ints([0, 3, 3, 5]),
        seq_lens=ints([3, 0, 2]),
        slot_mapping=torch.tensor([3 * p, 3 * p + 1, 3 * p + 2, p, p + 1, -1]),
        max_seq_len=5,
        block_table_tensor=ints([[3], [2], [1]]),
    )
    batch = sparse.Batch.from_common(meta)
    assert batch.requests.tolist() == [0, 0, 0, 2, 2, -1]
    assert batch.ends.tolist() == [1, 2, 3, 1, 2, 0]
    q, kv, iq, key, weights = [
        torch.randn(6, *shape).to(cpu.BF) for shape in [(16, 256), (512,), (4, 128), (128,), (4,)]
    ]
    y, ids = cache.forward(batch, q, kv, iq, key, weights)
    assert (raw[[0, 2, 4]] == 211).all() and (raw[:, -16:] == 211).all()
    assert not y[5].any() and (ids[5] == -1).all()
    for start, end, b in [(0, 3, 3), (3, 5, 1)]:
        idx = cpu.fp8_rows(key[start:end])
        assert torch.equal(raw[b, : 128 * (end - start)], idx[:, :128].flatten())
        assert torch.equal(cache.scales[b, : end - start].view(torch.uint8), idx[:, 128:].flatten())
        value = kv[start:end]
        expected = value.view(torch.uint8) if draft else cpu.fp8_rows(value)
        assert torch.equal(cache.kv[b, : end - start], expected)
        k, v = (value.float() if draft else cpu.unpack_rows(expected)).chunk(2, -1)
        for i in range(start, end):
            length = i - start + 1
            assert ids[i, :length].tolist() == list(range(length))
            ref = (q[i].float() @ k[:length].T / 16).softmax(-1) @ v[:length]
            torch.testing.assert_close(y[i], ref.to(cpu.BF), rtol=0, atol=0)
    # Rejected suffix overwritten in-place. A stale later row must be invisible.
    saved = raw.clone()
    kv[1] = -kv[1]
    next_batch = sparse.Batch(ints([[3]]), torch.tensor([3 * p + 1]), ints([0]), ints([2]), 5)
    changed, ids = cache.forward(next_batch, *[a[1:2] for a in (q, kv, iq, key, weights)])
    assert ids[0, 2] == -1 and not torch.equal(y[1], changed[0])
    kv[1] = -kv[1]
    cache.forward(next_batch, *[a[1:2] for a in (q, kv, iq, key, weights)])
    assert torch.equal(raw, saved)


@pytest.mark.parametrize("draft", [True, False])
def test_long_scrambled_pages_and_stable_tile_cutoff(draft):
    n, p = 4111, 16
    torch.manual_seed(2026)
    b = (n + p - 1) // p
    pages = torch.randperm(b).int() + 1
    slots = pages[torch.arange(n) // p] * p + torch.arange(n) % p
    cache = sparse.Paged(torch.zeros(b + 1, p, sparse.page_bytes(draft), dtype=torch.uint8), draft)
    m = sparse.Batch(pages[None], slots, ints([0] * n), torch.arange(1, n + 1).int(), n)
    k, kv = torch.randn(n, 128).to(cpu.BF), torch.randn(n, 512).to(cpu.BF)
    cache.write(m, k, kv)
    m = sparse.Batch(m.table, slots[-1:], ints([0]), ints([n]), n)
    iq = torch.randn(1, 4, 128).to(cpu.BF)
    w = torch.randn(1, 4).to(cpu.BF)
    q = torch.randn(1, 16, 256).to(cpu.BF)
    out, indices = cache.forward(m, q, kv[-1:], iq, k[-1:], w)
    oracle = cpu.sparse_indices(iq[0], w[0], cpu.fp8_rows(k), 2048, n)
    assert torch.equal(indices[0], oracle)
    selected = kv[oracle]
    a, v = (selected.float() if draft else cpu.unpack_rows(cpu.fp8_rows(selected))).chunk(2, -1)
    expected = (q[0].float() @ a.T / 16).softmax(-1) @ v
    torch.testing.assert_close(out[0], expected.to(cpu.BF), rtol=0, atol=0)
    assert cache.select(m, iq, w.zero_())[0].tolist() == list(range(2048))


@pytest.mark.parametrize(
    "slot,req,end,page",
    [(16, 0, 0, 1), (16, 0, 2, 1), (16, 1, 1, 1), (16, 0, 1, -1), (32, 0, 1, 2), (-1, 0, 1, 1)],
)
def test_invalid_metadata_never_writes(slot, req, end, page):
    c = sparse.Paged(torch.zeros(2, 16, 660, dtype=torch.uint8), False)
    m = sparse.Batch(ints([[page]]), torch.tensor([slot]), ints([req]), ints([end]), 2)
    with pytest.raises(ValueError):
        c.write(m, torch.ones(1, 128, dtype=cpu.BF), torch.ones(1, 512, dtype=cpu.BF))
    assert not c.cache.any()


def test_revalidate_live_pages_after_remapping_and_rejection():
    cache = sparse.Paged(torch.zeros(4, 16, 660, dtype=torch.uint8), False)
    m = sparse.Batch(ints([[1, 2]]), torch.tensor([31, 32]), ints([0, 0]), ints([16, 17]), 32)
    cache.check(m)
    m.table[0, 1] = 3
    with pytest.raises(ValueError):
        cache.check(m)
    m.slots[1] = 48
    cache.check(m)
    m.ends.sub_(1)
    m.slots.copy_(torch.tensor([30, 31]))
    m.table[0, 1] = -1
    cache.check(m)
