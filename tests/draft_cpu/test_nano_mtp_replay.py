"""Forced depth-one and depth-two outcomes with synthetic projections. No acceptance measurements."""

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
    def __init__(self, depth=1):
        self.depth = depth
        self.bank = Projections()
        self.recurrent = {}
        self.pages = {}
        for i, kind, _ in layout.layers():
            if kind == "M":
                self.recurrent[i] = (
                    torch.zeros(4, 3 + self.depth, 16896, dtype=torch.bfloat16),
                    torch.zeros(4, 24, 64, 128),
                )
            if kind == "*":
                self.pages[i] = sparse.Paged(torch.zeros(4, 16, 660, dtype=torch.uint8), False)

    def step(self, records, x, start, slot=1, incoming=None):
        n = len(x)
        if incoming:
            meta = SimpleNamespace(
                non_spec_state_indices_tensor=None,
                spec_state_indices_tensor=torch.tensor([[slot, *range(2, 2 + self.depth)]]),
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
        batch = sparse.Batch(
            torch.tensor([[slot]], dtype=torch.int32),
            16 * slot + pos,
            torch.zeros(n, dtype=torch.int32),
            pos.int() + 1,
            start + n,
        )

        def lookup(i):
            self.bank.sparse = i in self.pages
            if self.bank.sparse:
                return self.pages[i], batch
            return self.recurrent[i], meta

        observe = nano_full.layer_observer(records)
        self.bank.observer = rollback.observer(records, observe) if incoming else observe
        assert torch.isfinite(model.target(self.bank, x, lookup, lambda x: x)).all()

    def poison(self, start):
        for conv, memory in self.recurrent.values():
            conv[1, 3 if start else 0 :].fill_(float("nan"))
            memory[2 if start else 1 : 3].fill_(float("nan"))
        for pages in self.pages.values():
            pages.keys[1, start:].fill_(255)
            pages.scales[1, start:].fill_(float("nan"))
            pages.kv[1, start:].fill_(255)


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


@pytest.mark.parametrize("committed", [1, 2, 3])
def test_depth_two_rejection_positions_and_truncated_tail(committed):
    # A rejected draft poisons both its GDP row and the corresponding KV
    # suffix. The next verification must start from the last committed state.
    x = torch.randn(8, 32, generator=torch.Generator().manual_seed(134)).bfloat16()
    active = Requests(depth=2)
    records = []
    active.step(records, x[:1], 0)
    window = x[1:4].clone()
    window[committed:] = x[5:8][: 3 - committed]
    active.step(records, window, 1, incoming=1)
    start = 1 + committed
    for conv, memory in active.recurrent.values():
        conv[1, committed + 2 :].fill_(float("nan"))
        memory[committed + 1 :].fill_(float("nan"))
    for pages in active.pages.values():
        pages.keys[1, start:].fill_(255)
        pages.kv[1, start:].fill_(255)
        pages.scales[1, start:].fill_(float("nan"))
    active.step(records, x[start : start + 2], start, incoming=committed)
    expected = serial(x[: start + 2])
    windows = rollback.verify(expected, records, 1, start + 2, 2)
    assert [w["committed"] for w in windows] == [committed, 2]
    assert windows[0]["resumed_after_rejection"] == (committed < 3)
