"""The opt-in path must respect vLLM request, capture and chunk boundaries."""

import sys
from types import SimpleNamespace as NS

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import candidate, layout, model, nano_full
from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables

FLAG = "VLLM_CDNA2_NANO_PREFILL_4K"
PACKAGE = "vllm_cdna2.models.mistral5_nano."


def test_prefill_flag(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.delenv("VLLM_CDNA2_NANO_4K", raising=False)
    assert not candidate.prefill_enabled()
    monkeypatch.setenv(FLAG, "1")
    with pytest.raises(ValueError, match="requires"):
        candidate.prefill_enabled()
    monkeypatch.setenv("VLLM_CDNA2_NANO_4K", "1")
    assert candidate.prefill_enabled()
    monkeypatch.setenv(FLAG, "0")
    assert not candidate.prefill_enabled()
    for bad in ("", "true", " 1", "2"):
        monkeypatch.setenv(FLAG, bad)
        with pytest.raises(ValueError, match="0 or 1"):
            candidate.prefill_enabled()


@pytest.fixture
def ordered(monkeypatch):
    obj = object.__new__(candidate.Ordered)
    obj.prefill = True
    obj.prefill_kernel = "off"
    obj.prefill_count = 0
    obj.lut = None
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    return obj


@pytest.mark.parametrize("kernel", [None, candidate.C4_RECURRENT, candidate.C4_SPARSE])
def test_chunk_history_and_short_peer(monkeypatch, ordered, kernel):
    if kernel:
        ordered.prefill = False
        ordered.prefill_kernel = kernel
    # Exercise the actual scheduling and commit code with a small, order-sensitive
    # recurrence. The runtime tier independently tests the production kernels.
    optimized = []

    def fast(x):
        optimized.append(len(x))

    def window(self, bank, name, x, past, state, *, prefill=None):
        if prefill is not None:
            prefill(x)
        history = torch.cat((past, x))
        outputs = []
        for i, row in enumerate(x):
            state = (state * 3 + row + history[i]) % 997
            outputs.append(state)
        return torch.stack(outputs), history[1:], state[None]

    monkeypatch.setitem(sys.modules, PACKAGE + "prefill", NS(recurrent_chunk=fast))
    monkeypatch.setattr(Tables, "window", window)
    bank = NS(ordered=ordered, serial_projections=True)
    histories = torch.zeros(3, 3, 1, dtype=torch.int64)
    memory = torch.zeros(3, 1, dtype=torch.int64)
    oracle = {slot: [0, 0, 0] for slot in (1, 2)}
    totals = {1: 0, 2: 0}
    for sizes in ([512], [1, 511], [504, 8], [16, 17]):
        slots = [2, 1] if sizes[0] == 1 else [1, 2][: len(sizes)]
        meta = NS(
            non_spec_state_indices_tensor=torch.tensor(slots),
            non_spec_query_start_loc=torch.tensor([0, *sizes]).cumsum(0),
            non_spec_token_indx=None,
            has_initial_state=None,
            spec_state_indices_tensor=None,
        )
        x = torch.arange(1, sum(sizes) + 1)[:, None]
        result = model.gdp(bank, "", x, (histories, memory), meta)
        expected = []
        for slot, rows in zip(slots, x.split(sizes), strict=True):
            for value in rows.flatten().tolist():
                totals[slot] = (3 * totals[slot] + value + oracle[slot][-3]) % 997
                oracle[slot].append(value)
                expected.append(totals[slot])
            assert memory[slot].item() == totals[slot]
            assert histories[slot, :, 0].tolist() == oracle[slot][-3:]
        assert result[:, 0].tolist() == expected
    assert optimized == [512, 511, 504, 17]
    assert ordered.prefill_count == len(optimized)


@pytest.mark.parametrize("capturing", [False, True])
@pytest.mark.parametrize(
    "enabled,kernel",
    [
        (True, "off"),
        (False, "off"),
        (False, "wide16_expert128"),
        (False, candidate.C4_RECURRENT),
        (False, candidate.C4_SPARSE),
    ],
)
def test_dispatch_evidence(monkeypatch, ordered, capturing, enabled, kernel):
    ordered.prefill_kernel = kernel
    ordered.prefill = enabled
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    marker = object()
    monkeypatch.setitem(sys.modules, PACKAGE + "prefill", NS(recurrent_chunk=marker))
    monkeypatch.setattr(Tables, "window", lambda *args, **kwargs: kwargs.get("prefill"))
    monkeypatch.setitem(sys.modules, PACKAGE + "prefill_attention", NS(attention_chunk=lambda *args: marker))
    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_attention", NS(attend_rows=lambda q, *args, **kw: q))
    monkeypatch.setattr(candidate, "gather", lambda *args: (None, None))
    calls = 0
    for n in (1, 17, 512):
        batch = NS(maximum=4096, slots=range(n))
        pages = NS(draft=False, write=lambda *args: None, select=lambda *args: torch.empty(n, 2048))
        q = torch.zeros(n, 16, 256)
        eligible = not capturing and n > 16
        recurrent = eligible and (ordered.prefill or kernel in (candidate.C4_RECURRENT, candidate.C4_SPARSE))
        sparse = eligible and (ordered.prefill or kernel == candidate.C4_SPARSE)
        assert (ordered.window(None, "", q, None, None) is marker) == recurrent
        calls += int(recurrent)
        assert ordered.prefill_count == calls
        assert (ordered.attend(pages, batch, q, None, None, None, None) is marker) == sparse
        calls += int(sparse)
        assert ordered.prefill_count == calls


def test_runner_prefill_deltas(monkeypatch, ordered):
    # Stub computation only. Count real Ordered dispatches across the
    # checkpoint's actual layer pattern and the runner's fixed inputs.
    monkeypatch.setitem(sys.modules, PACKAGE + "prefill", NS(recurrent_chunk=object()))
    monkeypatch.setattr(Tables, "window", lambda *args, **kwargs: None)
    monkeypatch.setitem(sys.modules, PACKAGE + "prefill_attention", NS(attention_chunk=lambda *args: None))
    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_attention", NS(attend_rows=lambda q, *args, **kw: q))
    monkeypatch.setattr(candidate, "gather", lambda *args: (None, None))

    def prompt(length):
        before = ordered.prefill_count
        for start in range(0, length, 512):
            n = min(512, length - start)
            batch = NS(maximum=start + n, slots=range(n))
            pages = NS(draft=False, write=lambda *args: None, select=lambda *args: range(n))
            q = torch.zeros(1).expand(n, 16, 256)
            for _, kind, _ in layout.layers():
                if kind == "M":
                    # The GDP scheduler sends short requests one row at a time.
                    for window in q.split(1 if n <= 16 else n):
                        ordered.window(None, "", window, None, None)
                elif kind == "*":
                    ordered.attend(pages, batch, q, None, None, None, None)
        return ordered.prefill_count - before

    for name in ("english", "code"):
        short = len(nano_full.CASES[name][1])
        assert prompt(short) == 0
        assert prompt(short + 64 - nano_full.CAP) == 40
    assert prompt(4088) == 320


def test_locations_across_scratch_boundary():
    # Second slice contains a long row, a short peer and null padding.
    pages = NS(p=256)
    batch = NS(
        requests=torch.tensor([0] * 65 + [1, -1]),
        ends=torch.tensor([4096] * 65 + [3, 0]),
        maximum=4096,
        table=torch.tensor([list(range(16, 0, -1)), [17] + [999] * 15]),
    )
    ids = torch.full((3, 2048), -1, dtype=torch.int32)
    ids[0] = torch.arange(4095, 2047, -1)
    blocks, pos, pad, live = candidate.locations(pages, batch, ids, 64, 2048, packed=True)
    assert torch.equal((16 - blocks[0]) * 256 + pos[0], ids[0])
    assert pos[1, live[1]].tolist() == [0, 1, 2] and (blocks[1] == 17).all()
    assert pad.tolist() == [False, False, True] and not blocks[2].any()
    ids[0, 0] = 4096
    with pytest.raises(RuntimeError, match="causal"):
        candidate.locations(pages, batch, ids, 64, 2048, packed=True)


def test_packed_locations_reject_holes_and_truncation():
    pages = NS(p=64)
    batch = NS(requests=torch.tensor([0]), ends=torch.tensor([3]), maximum=64, table=torch.tensor([[1]]))
    ids = torch.tensor([[0, -1, 1, 2]])
    with pytest.raises(RuntimeError, match="causal"):
        candidate.locations(pages, batch, ids, 0, 4, packed=True)
    with pytest.raises(RuntimeError, match="causal"):
        candidate.locations(pages, batch, torch.tensor([[0, 1]]), 0, 2, packed=True)


@pytest.mark.parametrize("width", [2, 3, 4])
def test_batched_gdp_selects_one_window_with_all_snapshots(ordered, monkeypatch, width):
    bank = NS(ordered=ordered, batch_mtp_gdp=True, mtp_batched_windows=0)
    calls = []

    def window(self, bank, name, x, past, state, *, verify=False, publish=None):
        assert publish is None
        calls.append((len(x), verify))
        states = state + x.cumsum(0)
        return states, torch.cat([past, x])[1:], states

    monkeypatch.setattr(Tables, "window", window)
    x = torch.arange(1, width + 1).view(-1, 1)
    args = (bank, "", x, torch.zeros(3, 1, dtype=x.dtype), torch.tensor([4]))
    result = ordered.window(*args)
    assert calls == [(width, True)] and bank.mtp_batched_windows == 1
    bank.batch_mtp_gdp = False
    expected = ordered.window(*args)
    assert calls[1:] == [(1, False)] * width
    for actual, ref in zip(result, expected, strict=True):
        assert torch.equal(actual, ref)


def test_four_slot_packed_addresses_after_refill():
    from tests.helpers.nano_c4_sparse import mixed_steps
    from vllm_cdna2.models.mistral5_nano.sparse import TOP, Paged

    cache, steps = mixed_steps("cpu")
    pages = Paged(cache, False)
    for batch, (_, kv, iq, key, weights) in steps:
        pages.write(batch, key, kv)
        ids = pages.select(batch, iq, weights)
        # Long requests must retain a nontrivial ranking. Short peers must
        # use chronological order regardless of their scalar scores.
        assert (ids[0, 1:] < ids[0, :-1]).any()
        for start in range(0, len(ids), 64):
            part = ids[start : start + 64]
            blocks, offsets, pad, live = candidate.locations(pages, batch, part, start, TOP, packed=True)
            for i, selected in enumerate(part):
                end = int(batch.ends[start + i])
                req = int(batch.requests[start + i])
                assert pad[i] == (req == -1)
                assert torch.equal(live[i], torch.arange(TOP) < end)
                if not end:
                    assert not blocks[i].any()
                    continue
                pos = selected.long() if end > TOP else torch.arange(end)
                assert pos.unique().numel() == min(end, TOP)
                assert torch.equal(blocks[i, live[i]], batch.table[req, pos // pages.p])
                assert torch.equal(offsets[i, live[i]], pos % pages.p)
        assert (pages.cache[0] == 255).all()


@pytest.mark.parametrize(
    "n,maximum,packed",
    [
        (1, 4096, False),
        (4, 4096, False),
        (16, 4096, False),
        (17, 32, False),
        (17, 33, True),
        (512, 4096, True),
        (513, 4096, False),
    ],
)
def test_four_sparse_attention_bounds(monkeypatch, ordered, n, maximum, packed):
    ordered.prefill = False
    ordered.prefill_kernel = candidate.C4_SPARSE
    marker = object()
    monkeypatch.setitem(sys.modules, PACKAGE + "prefill_attention", NS(attention_chunk=lambda *args: marker))
    monkeypatch.setitem(sys.modules, PACKAGE + "ordered_attention", NS(attend_rows=lambda q, *args, **kw: q))
    monkeypatch.setattr(candidate, "gather", lambda *args: (None, None))
    batch = NS(maximum=maximum, slots=range(n))
    pages = NS(draft=False, write=lambda *args: None, select=lambda *args: range(n))
    q = torch.empty(n, 16, 256, device="meta")
    assert (ordered.attend(pages, batch, q, None, None, None, None) is marker) == packed
    assert ordered.prefill_count == int(packed)
