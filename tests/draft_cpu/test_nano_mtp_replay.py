"""Forced depth-one outcomes with synthetic projections. No acceptance measurements."""

from types import SimpleNamespace

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import layout, model, mtp_replay, nano_full, rollback, sparse


def test_alignment_and_score_bound():
    matrix = torch.eye(6)
    states = matrix[[1, 3, 4, 2]].bfloat16()

    def cases(rows):
        row = mtp_replay.score_rows(rows, 2, 3, matrix)
        return dict.fromkeys(nano_full.CASES, row)

    expected = cases(states)
    assert expected["english"]["tokens"] == [3, 4, 2]
    assert expected["english"]["finish"] == "stop"
    for bad in [states[:-1], states.float(), states * float("nan")]:
        with pytest.raises(ValueError, match="hidden"):
            cases(bad)
    for bad in [states.roll(1, 0), states * 2]:
        with pytest.raises(ValueError, match="mismatch"):
            nano_full.compare(cases(bad), expected, cap=3)


class Projections:
    """Small residual width, native convolution, FP32 recurrence, attention and router."""

    tp = 1
    serial_projections = True

    def __init__(self):
        self.gate = torch.randn(16, 32, generator=torch.Generator().manual_seed(3))

    def __getitem__(self, key):
        if key.endswith("logit"):
            return torch.zeros(3)
        if "conv1d" in key:
            n = dict(q=3072, k=9216, v=4608)[key.split(".")[-2][0]]
            return torch.full((n, 4), 0.25, dtype=torch.bfloat16)
        if ".decay." in key:
            return torch.zeros(24)
        if key.endswith(".gate.weight"):
            return self.gate
        if key.endswith(".router_biases"):
            return torch.zeros(len(self.gate))
        n = 1536 if key.endswith(".o_norm.weight") else 128 if ".k_norm." in key else 32
        return torch.zeros(n) if key.endswith(".bias") else torch.ones(n)

    def linear(self, x, key, activate=False):
        name = key.split(".")[-1]
        if "indexer" in key:
            n = dict(wq_b=512, wk=128, weights_proj=4)[name]
        elif ".attention." in key and name in ("wk", "wq", "wv"):
            n = dict(wq=4096, wk=256, wv=256)[name] if self.sparse else dict(wq=3072, wk=9216, wv=4608)[name]
        else:
            n = dict(w_beta=72, w_decay=24, wo_gate=1536).get(name, 32)
        return x.repeat(1, (n + x.size(1) - 1) // x.size(1))[:, :n].contiguous()

    def partial(self, x, ids, gains, prefix):
        return (x.float() * gains[:, :1]).bfloat16()


class Requests:
    def __init__(self):
        self.bank = Projections()
        self.recurrent = {}
        self.pages = {}
        self.blocks = [5, 2, 7, 1, 4]
        for i, kind, _ in layout.layers():
            if kind == "M":
                self.recurrent[i] = (
                    torch.zeros(4, 4, 16896, dtype=torch.bfloat16),
                    torch.zeros(4, 24, 64, 128),
                )
            if kind == "*":
                self.pages[i] = sparse.Paged(torch.zeros(8, 64, 660, dtype=torch.uint8), False)

    def step(self, records, x, start, slot=1, incoming=None):
        n = len(x)
        if incoming:
            meta = SimpleNamespace(
                non_spec_state_indices_tensor=None,
                spec_state_indices_tensor=torch.tensor([[slot, 2]]),
                spec_query_start_loc=torch.tensor([0, n]),
                spec_token_indx=None,
                num_accepted_tokens=torch.tensor([incoming]),
            )
        else:
            meta = SimpleNamespace(
                spec_state_indices_tensor=None,
                non_spec_state_indices_tensor=torch.tensor([slot]),
                non_spec_query_start_loc=torch.tensor([0, n]),
                non_spec_token_indx=None,
                has_initial_state=torch.tensor([start > 0]),
            )
        pos = torch.arange(start, start + n)
        table = torch.tensor([[3] if slot == 3 else self.blocks], dtype=torch.int32)
        batch = sparse.Batch(
            table,
            64 * table[0, pos // 64].long() + pos % 64,
            torch.zeros(n, dtype=torch.int32),
            pos.int() + 1,
            start + n,
        )

        def lookup(i):
            self.bank.sparse = i in self.pages
            if self.bank.sparse:
                return self.pages[i], batch
            return self.recurrent[i], meta

        observe = nano_full.layer_observer(records, decisions=64)
        self.bank.observer = rollback.observer(records, observe, decisions=64) if incoming else observe
        assert torch.isfinite(model.target(self.bank, x, lookup, lambda x: x)).all()

    def poison(self, start):
        for conv, memory in self.recurrent.values():
            conv[1, 3 if start else 0 :].fill_(float("nan"))
            memory[2 if start else 1 : 3].fill_(float("nan"))
        for pages in self.pages.values():
            for block in self.blocks[start // 64 :]:
                offset = start % 64 if block == self.blocks[start // 64] else 0
                pages.keys[block, offset:].fill_(255)
                pages.scales[block, offset:].fill_(float("nan"))
                pages.kv[block, offset:].fill_(255)


def serial(rows):
    clean = Requests()
    records = []
    for i, row in enumerate(rows.split(1)):
        clean.step(records, row, i)
    return records


def test_reject_accept_resume_cancel_and_reuse():
    x = torch.randn(10, 32, generator=torch.Generator().manual_seed(42)).bfloat16()
    expected = serial(x[:5])
    active = Requests()
    main, peer = [], []
    active.step(main, x[:1], 0)
    active.step(main, x[[1, 9]], 1, incoming=1)
    active.poison(2)
    active.step(peer, x[5:6], 0, slot=3)
    active.step(main, x[2:4], 2, incoming=1)
    active.step(main, x[4:5], 4, incoming=2)
    windows = rollback.verify(expected, main, 1, 5, 1)
    assert windows[0]["resumed_after_rejection"]
    assert [w["committed"] for w in windows] == [1, 2, 1]

    # Cancel with a two-row window in flight. Reassign its dirty slots to a fresh request.
    active.step(main, x[5:7], 5, incoming=1)
    active.poison(0)
    reused = []
    active.step(reused, x[7:8], 0)
    active.step(peer, x[6:7], 1, slot=3)
    active.step(reused, x[8:10], 1, incoming=1)
    assert peer == serial(x[5:7])
    assert rollback.verify(serial(x[7:10]), reused, 1, 3, 1)[0]["committed"] == 2


def test_native_pairs_follow_committed_target_after_rejection(monkeypatch):
    from vllm_cdna2.models.mistral5 import mistral5_draft

    tokens = [1, 4, 5, 6, 7, 8, 9]
    ready = {"tok_embeddings.weight": torch.eye(10), "output.weight": torch.eye(10)}
    states = torch.eye(10)[tokens[1:]].bfloat16()
    events = [dict(position=2, proposed=[3]), dict(position=3, proposed=[7])]
    routes = torch.tensor([[4, 5]])

    def control(state, *args, **kwargs):
        token, h, cache = state
        assert token == int(h.argmax())
        row = h.new_full((1, 512), token)
        cache = row if cache is None else torch.cat([cache, row])
        end = len(cache)
        return (routes,), (None, torch.eye(10)[[3 if end == 2 else tokens[end + 1]]], cache)

    def native(bank, embedding, h, pages, batch, reduce):
        (end,) = batch.ends.tolist()
        assert int(embedding.argmax()) == tokens[end]
        kv = pages.kv[1].view(torch.bfloat16)
        assert kv[end - 1].isnan().all()
        kv[end - 1].fill_(tokens[end])
        if bank and end == 3:
            kv[1].fill_(3)
        return torch.eye(10)[[3 if end == 2 else tokens[end + 1]]], routes

    monkeypatch.setattr(mistral5_draft, "optimized_step", control)
    monkeypatch.setattr(model, "draft_step", native)
    assert mtp_replay.audit_native(tokens, states, events, False, ready, {}) == 5
    with pytest.raises(ValueError, match="state mismatch"):
        mtp_replay.audit_native(tokens, states, events, True, ready, {})


def long_history(lengths):
    """Keep both caches live across trace chunks. Force misses around every page turn."""
    from vllm_cdna2.models.mistral5 import mistral5_spec

    x = torch.randn(sum(lengths) + 1, 32, generator=torch.Generator().manual_seed(22)).bfloat16()
    clean, active = Requests(), Requests()
    offset = 0
    rejected = set()
    for size in lengths:
        control, records = [], []
        stop = offset + size
        for i in range(offset, stop):
            clean.step(control, x[i : i + 1], i)
        active.step(records, x[offset : offset + 1], offset)
        i, incoming, count = offset + 1, 1, 0
        while i < stop - 1:
            # Leave the final row for a singleton flush before the next trace.
            proposal = -1 if count % 4 < 2 or i == stop - 2 else i + 1
            decision = mistral5_spec.verify([proposal], [i + 1, i + 2])
            active.step(records, x[[i, proposal]], i, incoming=incoming)
            incoming = len(decision.emitted)
            assert decision.emitted == tuple(range(i + 1, i + 1 + incoming))
            i += incoming
            if not decision.accepted:
                active.poison(i)
                rejected.add(i)
            count += 1
        active.step(records, x[i : i + 1], i, incoming=incoming)
        windows = rollback.verify(control, records, offset + 1, size, 1)
        assert sum(w["resumed_after_rejection"] for w in windows) == sum(j >= offset for j in rejected)
        assert any(w["committed"] == 2 for w in windows)
        offset = stop
        print("Matched target rows", stop, "resumed rejections", len(rejected), flush=True)
    for edge in range(64, offset - 1, 64):
        assert {edge, edge + 1} <= rejected


def test_repeated_rejections_beyond_short_trace():
    long_history([14, 16])


if __name__ == "__main__":
    torch.set_num_threads(2)
    long_history([62, 64, 64, 64, 64])
