"""Offline forced Nano trials. No serving or graph enablement."""

import random
from types import SimpleNamespace

import pytest
import torch

from tests.draft_cpu.test_nano_mtp_replay import Projections
from vllm_cdna2.models.mistral5_nano import model, ordered_graph
from vllm_cdna2.models.mistral5_nano import mtp_depth as depth


def rng(seed):
    return (torch.Generator().manual_seed(seed), torch.Generator().manual_seed(seed + 100))


def identical(left, right):
    return all(torch.equal(a.get_state(), b.get_state()) for a, b in zip(left, right, strict=True))


def sample(pair, width, abort=lambda: False):
    def proposal(prefix):
        x = torch.tensor([0.1, 0.3, 0.6], dtype=torch.float64)
        return x.roll(sum(prefix) % 3)

    def target(ids):
        return torch.stack(
            [
                torch.tensor([0.6, 0.1, 0.3], dtype=torch.float64).roll(sum(ids[:j]) % 3)
                for j in range(len(ids) + 1)
            ]
        )

    return depth.sampled_round(width, proposal, target, pair, cancelled=abort)


def test_request_rng_replay_on_cancellation_and_permutation():
    active = [rng(i) for i in range(4)]
    serial = [rng(i) for i in range(4)]
    outputs = [[] for _ in active]
    randomizer = random.Random(32)
    for step in range(64):
        for slot in randomizer.sample(range(4), 4):
            width = 1 + (step + slot) % 3
            if step % 3 == 1:
                checkpoint = [g.clone_state() for g in active[slot]]
                # Cancel before each proposal, before verification and after verification.
                marks = iter([False] * (step // 3 % (width + 2)) + [True])
                assert sample(active[slot], width, lambda: next(marks)) is None
                assert identical(active[slot], checkpoint)
            outputs[slot].append(sample(active[slot], width))
    for slot, pair in enumerate(serial):
        assert outputs[slot] == [sample(pair, 1 + (step + slot) % 3) for step in range(64)]
        assert identical(active[slot], pair)


@pytest.mark.parametrize("accepted", [0, 1, 2])
def test_rejected_suffix_does_not_advance_future_rng(accepted):
    def trial(pair, width):
        def proposal(prefix):
            return torch.tensor([0.25, 0.75, 0.0])

        def target(ids):
            rows = torch.stack([proposal(()) for _ in range(len(ids) + 1)])
            rows[accepted:] = torch.tensor([0.0, 0.0, 1.0])
            return rows

        return depth.sampled_round(width, proposal, target, pair, cancelled=lambda: False)

    a, b = rng(51), rng(51)
    result = trial(a, 3)
    assert result.accepted == accepted and result.emitted[-1] == 2
    assert result == trial(b, accepted + 1)
    assert identical(a, b)
    assert sample(a, 3) == sample(b, 3)


def test_invalid_verification_does_not_commit_rng():
    with pytest.raises(ValueError, match="different seeds"):
        sample((torch.Generator(), torch.Generator()), 1)
    pair = rng(17)
    with pytest.raises(ValueError, match="normalized"):
        depth.sampled_round(
            3, lambda _: torch.tensor([1.0, 0.0]), lambda _: torch.zeros(4, 2), pair, cancelled=lambda: False
        )
    assert identical(pair, rng(17))


def test_greedy_opportunities_do_not_commit_predicted_states(monkeypatch):
    tokens = list(range(21))
    states = torch.eye(21)[1:]
    w = {"output.weight": torch.eye(21)}
    cfg = {"dim": 21, "vocab_size": 21, "mtp": {"dsa": {"topk": 32}}}

    def prepare(token, h, cache, *args):
        assert int(h.argmax()) == token
        return [(cache or []) + [token]]

    def step(state, *args, head=None):
        token, h, cache = state
        i = len(cache) + 1
        # Teacher path yields one match on even positions, two on odd positions.
        if h.count_nonzero():
            assert cache == list(range(1, i)) and token == i
            nxt = token + 1
        else:
            nxt = token + 1 if token % 2 == 0 else 0
        if head:
            nxt = head(w["output.weight"][[nxt]], w["output.weight"])
        return None, (nxt, torch.zeros_like(h), cache + [token])

    monkeypatch.setattr(depth.draft, "prepare", prepare)
    monkeypatch.setattr(depth.draft, "optimized_step", step)
    hits = depth.opportunities(tokens, states, 2, w, cfg)
    assert hits == [min(1 + i % 2, 19 - i) for i in range(2, 19)]
    for k in (1, 2, 3):
        reference = depth.spec.replay(tokens, states, 2, w, cfg, depth=k)
        actual = depth.simulate([hits], {1: [1] * 4}, k)
        assert actual["accepted"] == reference["summary"]["accepted"]
        assert actual["proposed"] == reference["summary"]["proposed"]


def test_immediate_misses_skip_unusable_draft_suffixes(monkeypatch):
    tokens = list(range(10))
    calls = []

    def step(state, *args):
        token, hidden, cache = state
        assert hidden.argmax() == token
        assert (cache or []) == list(range(1, token))
        calls.append(token)
        return None, (0, torch.full_like(hidden, torch.nan), (cache or []) + [token])

    monkeypatch.setattr(depth.draft, "optimized_step", step)
    cfg = {"dim": 10, "vocab_size": 10, "mtp": {"dsa": {"topk": 32}}}
    hits = depth.opportunities(tokens, torch.eye(10)[1:], 1, {}, cfg)
    assert calls == list(range(1, 8))
    assert hits == [0] * 7
    # The simulation still charges full padded rounds even when the oracle can stop early.
    assert depth.simulate([hits], {1: [1] * 4}, 3)["proposed"] == 18


@pytest.mark.parametrize("costs", [{True: [1] * 4}, {1: [1e308] * 4}, {1: [1e-320] * 4}])
def test_invalid_cost_aggregates(costs):
    with pytest.raises(ValueError):
        depth.simulate([[0, 0]], costs, 0)


def test_adaptive_uses_only_visited_rounds_and_conditionally_reached_counts():
    # With three speculative positions, a first miss gives no evidence on later positions.
    s = depth.simulate([[0] * 7], {1: [1] * 4}, 3)
    assert s["reached"] == [7, 0, 0]
    assert s["proposed"] == 18 and s["accepted"] == 0 and s["tokens"] == 8 and s["rounds"] == 8
    a = depth.simulate([[3, 0, 0, 0, 3, 2, 1]], {1: [1] * 4})
    b = depth.simulate([[3, 3, 3, 3, 3, 2, 1]], {1: [1] * 4})
    assert a == b
    assert a["tokens"] == 8 and a["elapsed"] == 2 and a["widths"] == [0, 0, 0, 2]


def test_batch_size_switch_refill_and_long_histories():
    costs = {1: [1, 1, 1, 1], 2: [1, 3, 4, 5]}
    result = depth.simulate([[0], [0], [3, 2, 1]], costs)
    assert result["widths"] == [2, 0, 0, 1]
    assert result["tokens"] == 8
    rnd = random.Random(81)
    histories = [[rnd.randint(0, min(3, n - j)) for j in range(n)] for n in [4096, 513, 33, 5, 1]]
    table = {i: [1, 1.1, 1.4, 1.5] for i in range(1, 5)}
    for k in (None, 0, 1, 2, 3):
        res = depth.simulate(histories, table, k)
        assert res["tokens"] == sum(len(h) + 1 for h in histories)
        assert res["accepted"] == sum(res["matched"]) <= res["proposed"]
        assert res["rounds"] == sum(res["widths"])


@pytest.mark.parametrize(
    "costs", [{2: [1] * 4}, {1: [1] * 3}, {1: [1, 0, 1, 1]}, {1: [1, 1, float("nan"), 1]}]
)
def test_invalid_costs(costs):
    with pytest.raises(ValueError):
        depth.simulate([[1]], costs)


def test_changing_width_preserves_native_recurrence_and_exact_rollback():
    # Real Nano convolution and FP32 GDP on lightweight synthetic projections.
    bank = Projections()
    bank.sparse = False
    gen = torch.Generator().manual_seed(42)
    rows = torch.randn(36, 32, generator=gen).bfloat16()
    conv = torch.zeros(5, 6, 16896, dtype=torch.bfloat16)
    states = torch.zeros(5, 24, 64, 128)
    slots = [4, 1, 3, 2]
    accepted = 1
    position = 0
    past = conv[4, :3].clone()
    memory = states[4].clone()
    for width in (4, 3, 2):
        for count in range(1, width + 1):
            x = rows[position : position + width].clone()
            x[count:] *= -1
            meta = SimpleNamespace(
                non_spec_state_indices_tensor=None,
                spec_state_indices_tensor=torch.tensor([slots]),
                spec_query_start_loc=torch.tensor([0, width]),
                num_accepted_tokens=torch.tensor([accepted]),
                spec_token_indx=None,
            )
            actual = model.gdp(bank, "layers.0.", x, (conv, states), meta)
            for j in range(count):
                ref, hist, updated = model.gdp_window(
                    bank, "layers.0.attention.", rows[position : position + 1], past, memory
                )
                assert torch.equal(ref[0], actual[j])
                assert torch.equal(updated[0], states[slots[j]])
                assert torch.equal(hist, conv[slots[0], j : j + 3])
                past, memory = hist, updated[0]
                position += 1
            for slot in slots[count:]:
                states[slot].fill_(float("nan"))
            conv[slots[0], count + 2 :].fill_(float("nan"))
            accepted = count


def test_graph_slot_rejects_a_singleton_with_pending_speculation():
    meta = SimpleNamespace(
        non_spec_state_indices_tensor=torch.tensor([1]),
        non_spec_query_start_loc=torch.tensor([0, 1]),
        non_spec_token_indx=None,
        has_initial_state=torch.tensor([True]),
        spec_state_indices_tensor=torch.tensor([[4, 3, 2, 1]]),
    )
    with pytest.raises(ValueError, match="one live decode"):
        ordered_graph.slot(meta, 5)
    meta.spec_state_indices_tensor = None
    assert ordered_graph.slot(meta, 5).tolist() == [1]
