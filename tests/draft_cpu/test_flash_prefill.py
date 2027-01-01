"""Chronological controls for Flash short chunks, grouping and the first decode row."""

import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5 as model
from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_flash import prefill as p


def fixture(seed):
    rng = torch.Generator().manual_seed(seed)
    rows = {k: torch.randn((16, *shape), generator=rng).to(dt) for k, (dt, *shape) in p.FIELDS.items()}
    rows["beta"].sigmoid_()
    rows["decay"] = -rows["decay"].abs()
    rows["ids"] = torch.stack([torch.randperm(512, generator=rng)[:10] for _ in range(16)]).int()
    return rows


def chunk(rows, begin, count):
    result = {}
    for key, tensor in rows.items():
        buf = tensor.new_full((8, *tensor.shape[1:]), -1 if key == "ids" else 7)
        buf[:count] = tensor[begin : begin + count]
        result[key] = buf
    return result


@pytest.mark.parametrize("sizes", [(8, 7, 1), (1, 4, 3, 1), (7, 1, 1), (3, 2, 1)])
def test_chunk_boundaries_and_first_decode(sizes):
    rows = fixture(191)
    state = p.State("cpu")
    state.append(1, 3, chunk(fixture(731), 0, 3))
    other = state.memory[1].clone(), state.pages.cache[1].clone()
    memory = torch.zeros_like(state.memory[0])
    start = 0
    for count in sizes:
        inputs = chunk(rows, start, count)
        y, attn, (slots, owners, end) = state.append(0, count, inputs)
        assert not y[count:].any() and not attn[count:].any()
        expected = model.route_tiles(inputs["ids"].flatten().tolist(), 512, 16)
        assert slots[: end.item()].tolist() == expected[0]
        assert owners[: end.item() // 16].tolist() == expected[1]
        assert end.tolist() == expected[2]
        for j in range(count):
            i = start + j
            out, memory = cpu.gdp_step(memory, *(rows[k][i] for k in ("q", "k", "v", "beta", "decay")))
            assert torch.equal(out, y[j])
            packed = cpu.fp8_rows(rows["kv"][: i + 1])
            k, v = cpu.unpack_rows(packed).chunk(2, -1)
            probs = (rows["query"][i].float() @ k.T / 16).softmax(-1)
            assert torch.equal(attn[j], (probs @ v).bfloat16())
        start += count
        index = cpu.fp8_rows(rows["key"][:start])
        assert torch.equal(state.pages.keys[0, :start], index[:, :128])
        assert torch.equal(state.pages.scales[0, :start].view(torch.uint8), index[:, 128:].flatten())
        assert torch.equal(state.pages.kv[0, :start], packed)
        assert not state.pages.kv[0, start:].any()
        assert torch.equal(state.memory[0], memory)
        assert torch.equal(state.memory[1], other[0]) and torch.equal(state.pages.cache[1], other[1])
    state.reset(0)
    assert state.lengths == [0, 3]
    assert not state.memory[0].any() and not state.pages.cache[0].any()
    assert torch.equal(state.memory[1], other[0]) and torch.equal(state.pages.cache[1], other[1])


def test_repeated_routes_and_invalid_prefixes():
    ids = torch.arange(502, 512, dtype=torch.int32).repeat(8, 1)
    live = torch.ones(8, dtype=torch.bool)
    slots, owners, end = p.grouped(ids, live)
    assert end.item() == 160 and owners[:10].tolist() == list(range(502, 512))
    assert slots[:16].tolist() == list(range(0, 80, 10)) + [80] * 8
    for bad in (-1, 512, 503):
        ids[0, 0] = bad
        with pytest.raises(ValueError, match="route"):
            p.grouped(ids, live)
    for args in [(0, 0, 0), (1, 0, 9), (0, 15, 2), (-1, 0, 1), (False, 0, 1)]:
        with pytest.raises(ValueError, match="interval"):
            p.batch(*args, "cpu")
    bad = chunk(fixture(999), 0, 2)
    bad["query"] = bad["query"][:, :16]
    with pytest.raises(ValueError, match="query"):
        p.State("cpu").append(0, 2, bad)


def test_private_pools(monkeypatch):
    from unittest.mock import Mock

    from vllm_cdna2.models.mistral5_flash.check_prefill import private_pools

    snapshots = {(0, 1): [dict(total_size=64, allocated_size=16)] * 2, (0, 2): []}
    monkeypatch.setattr(
        torch.cuda, "memory_snapshot", lambda mempool_id, include_traces: snapshots[mempool_id]
    )
    graphs = {"a": Mock(), "b": Mock()}
    graphs["a"].pool.return_value = (0, 1)
    graphs["b"].pool.return_value = (0, 2)
    assert private_pools(graphs) == {
        "a": dict(reserved_bytes=128, allocated_bytes=32),
        "b": dict(reserved_bytes=0, allocated_bytes=0),
    }
    for invalid in ((0, 0), (0, 1)):
        graphs["b"].pool.return_value = invalid
        with pytest.raises(ValueError, match="distinct private"):
            private_pools(graphs)


def _samples():
    return [{key: value[:n] for key, value in fixture(n).items()} for n in (8, 7, 4)]


def test_cancellation_replays_replacement_and_neighbor_against_fresh_slots():
    from vllm_cdna2.models.mistral5_flash.check_prefill import checked_chunks

    samples = _samples()
    actual = p.State("cpu")
    reports = [report for _, report in checked_chunks(actual, samples)]
    assert len(reports) == 11
    assert [r["count"] for r in reports[:5]] == [7, 1, 1, 5, 1]
    assert [(r["slot"], r["history"], r["start"], r["count"]) for r in reports[5:]] == [
        (1, 1, 0, 6),
        (0, 0, 0, 7),
        (0, 2, 0, 1),
        (0, 2, 1, 2),
        (1, 1, 6, 1),
        (0, 2, 3, 1),
    ]
    clean = p.State("cpu")
    for slot, sample in enumerate([samples[2], samples[1]]):
        for i in range(len(sample["ids"])):
            clean.append(slot, 1, chunk(sample, i, 1))
    assert clean.lengths == actual.lengths == [4, 7]
    assert torch.equal(actual.memory, clean.memory)
    assert torch.equal(actual.pages.cache, clean.pages.cache)
    assert len(list(checked_chunks(p.State("cpu"), samples[:2]))) == 5


@pytest.mark.parametrize("damage", ["memory", "page", "neighbor", "position"])
def test_cancellation_rejects_stale_or_cross_slot_state(damage):
    from vllm_cdna2.models.mistral5_flash.check_prefill import checked_chunks

    class Broken(p.State):
        def reset(self, slot):
            cancelled = slot == 0 and self.lengths[0] == 7
            super().reset(slot)
            if cancelled:
                if damage == "memory":
                    self.memory[slot].fill_(1)
                elif damage == "page":
                    self.pages.cache[slot, 6].fill_(1)
                elif damage == "neighbor":
                    self.memory[1 - slot].zero_()
                else:
                    self.lengths[slot] = 1

    with pytest.raises(ValueError, match="Stale|inactive|position"):
        list(checked_chunks(Broken("cpu"), _samples()))


def test_multi_bucket_cancel_and_decode_at_last_page_row():
    from vllm_cdna2.models.mistral5_flash.check_prefill import checked_chunks

    samples = [fixture(191), fixture(192), fixture(193)]
    graph = p.State("cpu")
    reports = [report for _, report in checked_chunks(graph, samples)]
    assert [r["count"] for r in reports] == [8, 7, 1, 1, 8, 6, 1, 8, 7, 8, 7, 1, 8, 6, 1, 1]
    assert graph.lengths == [16, 16]
    clean = p.State("cpu")
    for slot, sample in enumerate([samples[2], samples[1]]):
        for i in range(p.PAGE):
            clean.append(slot, 1, chunk(sample, i, 1))
    assert torch.equal(graph.memory, clean.memory)
    assert torch.equal(graph.pages.cache, clean.pages.cache)
    with pytest.raises(ValueError, match="interval"):
        graph.append(0, 1, chunk(samples[0], 0, 1))


def test_history_must_fit_one_page():
    from vllm_cdna2.models.mistral5_flash.check_prefill import schedule

    with pytest.raises(ValueError, match="bounded"):
        list(schedule([fixture(1), {"ids": torch.empty(p.PAGE + 1, 10)}]))
