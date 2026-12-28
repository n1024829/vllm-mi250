"""4K numerical and request isolation checks without a GPU runtime."""

from types import SimpleNamespace as NS

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import candidate, model, sparse
from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables


@pytest.mark.parametrize("length", [2047, 2048, 2049, 4095, 4096])
def test_mixed_lengths_and_rejected_suffix(length):
    # The second request owns pages [0,1]. First request uses only page two.
    pages = NS(p=2048, kv=torch.arange(6144).reshape(3, 2048, 1))
    m = NS(
        requests=torch.tensor([1, 0]),
        ends=torch.tensor([length, 3]),
        maximum=length,
        table=torch.tensor([[2, 999], [0, 1]]),
    )
    order = torch.arange(2048).expand(2, 2048).clone()
    order[0, length:] = -1
    if length > 2048:
        order[0] = torch.arange(length - 1, length - 2049, -1)
        order[1].fill_(-1)
    else:
        order[1, 3:] = -1
    rows, live = candidate.gather(pages, m, order, 0, 2048)
    assert rows[0, live[0], 0].tolist() == order[0, : min(length, 2048)].tolist()
    assert rows[1, live[1], 0].tolist() == [4096, 4097, 4098]
    # A rejected future position is still physically present, but cannot be selected.
    order[0, 0] = length
    with pytest.raises(RuntimeError, match="causal"):
        candidate.gather(pages, m, order, 0, 2048)


def test_padding_never_exposes_another_request_or_stale_null_page():
    pages = NS(p=16, kv=torch.full((3, 16, 528), 255, dtype=torch.uint8))
    batch = NS(
        requests=torch.tensor([-1, 1]), ends=torch.tensor([0, 1]), maximum=1, table=torch.tensor([[999], [2]])
    )
    selection = torch.full((2, 16), -1)
    selection[1, 0] = 0
    rows, live = candidate.gather(pages, batch, selection, 0, 16)
    assert not rows[0].any() and live[0].sum() == 1 and live[0, 0]
    assert (rows[1] == 255).all() and (pages.kv == 255).all()


@pytest.mark.parametrize("draft", [False, True])
def test_sparse_exact_cutover_with_real_pages(draft):
    p = 256
    pages = sparse.Paged(torch.zeros(17, p, sparse.page_bytes(draft), dtype=torch.uint8), draft)
    table = torch.arange(16, 0, -1, dtype=torch.int32).reshape(1, -1)
    ends = torch.tensor([2047, 2048, 2049, 4096], dtype=torch.int32)
    pos = ends.long() - 1
    batch = sparse.Batch(table, table[0, pos // p].long() * p + pos % p, torch.zeros_like(ends), ends, 4096)
    pages.check(batch)
    q = torch.ones(4, 4, 128, dtype=torch.bfloat16)
    weights = torch.ones(4, 4, dtype=torch.bfloat16)
    pages.scales.fill_(1.0)
    # Exact ties select the earliest positions. Replace a suffix to change the winner.
    ids = pages.select(batch, q, weights)
    assert ids[0, -1] == -1
    assert torch.equal(ids[1:], torch.arange(2048).expand(3, -1))
    pages.keys[1, -1].fill_(56)
    updated = pages.select(batch, q, weights)
    assert updated[3, 0] == 4095 and torch.equal(updated[:3], ids[:3])
    pages.keys[1, -1].zero_()
    assert torch.equal(pages.select(batch, q, weights), ids)


@pytest.mark.parametrize("accepted", [1, 2])
def test_serial_speculation_resumes_from_correct_prefix(monkeypatch, accepted):
    def step(self, w, a, x, conv, state):
        assert len(x) == 1
        next_state = state * 2 + x[0] + conv[0]
        return next_state[None], torch.cat([conv[1:], x]), next_state[None]

    monkeypatch.setattr(Tables, "window", step)
    bank = NS(ordered=object.__new__(candidate.Ordered), serial_projections=True)
    conv = torch.zeros((4, 4, 1))
    memory = torch.zeros((4, 1))
    conv[1, :3, 0] = torch.tensor([1, 2, 3])
    memory[1] = 5
    meta = NS(
        non_spec_state_indices_tensor=None,
        spec_state_indices_tensor=torch.tensor([[1, 2]]),
        spec_query_start_loc=torch.tensor([0, 2]),
        spec_token_indx=None,
        num_accepted_tokens=torch.tensor([1]),
    )
    x = torch.tensor([[7.0], [9.0]])
    results = model.gdp(bank, "", x, (conv, memory), meta)
    assert results.tolist() == [[18.0], [47.0]]
    assert conv[1, :, 0].tolist() == [2, 3, 7, 9] and memory[:, 0].tolist() == [0, 18, 47, 0]
    meta.num_accepted_tokens.fill_(accepted)
    result = model.gdp(bank, "", torch.tensor([[11.0], [13.0]]), (conv, memory), meta)
    assert result[0, 0].item() == (49 if accepted == 1 else 108)
    assert not conv[[0, 2, 3]].any() and not memory[[0, 3]].any()


def test_ordered_path_is_per_bank(monkeypatch):
    marker = object()

    def window(*args):
        return marker

    w = NS(ordered=NS(window=window))
    x = torch.zeros(1, 1)
    assert model.gdp_window(w, "", x, None, None) is marker
    with pytest.raises(ValueError, match="GDP window"):
        model.gdp_window(NS(ordered=None), "", x[:0], None, None)


def test_long_context_is_independent_and_fail_closed(monkeypatch):
    cfg = NS(
        model_config=NS(max_model_len=8192),
        cache_config=NS(enable_prefix_caching=False),
        scheduler_config=NS(max_num_seqs=1, max_num_batched_tokens=512),
        num_speculative_tokens=0,
    )
    key = "VLLM_CDNA2_NANO_LONG_CONTEXT"
    monkeypatch.delenv(key, raising=False)
    assert candidate.context_limit(cfg, candidate=True) == 4096
    for limit in (8192, 16384, 32768, 65536, 131072, 262144):
        monkeypatch.setenv(key, str(limit))
        cfg.model_config.max_model_len = limit
        assert candidate.context_limit(cfg, candidate=True) == limit
    # The selector itself is valid but must match the configured model limit.
    monkeypatch.setenv(key, "8192")
    with pytest.raises(ValueError, match="single-request"):
        candidate.context_limit(cfg, candidate=True)
    for invalid in ("", "262145", "1048576"):
        monkeypatch.setenv(key, invalid)
        with pytest.raises(ValueError):
            candidate.context_limit(cfg, candidate=True)
    monkeypatch.setenv(key, "262144")
    cfg.scheduler_config.max_num_batched_tokens = 256
    assert candidate.context_limit(cfg, candidate=True) == 262144
    for setting, value in (
        ("VLLM_CDNA2_NANO_FINALIST", "enabled"),
        ("VLLM_CDNA2_NANO_PREFILL_4K", "1"),
        ("VLLM_CDNA2_MOONCAKE", "1"),
    ):
        with monkeypatch.context() as isolated:
            isolated.setenv(setting, value)
            with pytest.raises(ValueError, match="single-request"):
                candidate.context_limit(cfg, candidate=True)
    for obj, field, value in (
        (cfg.cache_config, "enable_prefix_caching", True),
        (cfg, "kv_transfer_config", NS()),
        (cfg.scheduler_config, "max_num_batched_tokens", 128),
        (cfg.scheduler_config, "max_num_batched_tokens", 511),
    ):
        with monkeypatch.context() as isolated:
            isolated.setattr(obj, field, value, raising=False)
            with pytest.raises(ValueError, match="single-request"):
                candidate.context_limit(cfg, candidate=True)
    with monkeypatch.context() as isolated:
        isolated.setenv("VLLM_CDNA2_MOONCAKE", "1")
        isolated.setattr(cfg.cache_config, "enable_prefix_caching", True)
        isolated.setattr(cfg, "kv_transfer_config", NS(), raising=False)
        with pytest.raises(ValueError, match="single-request"):
            candidate.context_limit(cfg, candidate=True)
        isolated.delenv(key)
        assert candidate.context_limit(cfg, candidate=True) == 4096
    for active, slots, depth, graph in [
        (False, 1, 0, "0"),
        (True, 2, 0, "0"),
        (True, 4, 0, "0"),
        (True, 1, 1, "0"),
        (True, 1, 2, "0"),
        (True, 1, 0, "1"),
    ]:
        cfg.scheduler_config.max_num_seqs = slots
        cfg.num_speculative_tokens = depth
        monkeypatch.setenv("VLLM_CDNA2_NANO_GRAPH_4K", graph)
        with pytest.raises(ValueError):
            candidate.context_limit(cfg, candidate=active)


@pytest.mark.parametrize("end", [4097, 8192, 32768, 131072, 262016, 262144])
def test_long_history_scrambled_page_boundary(end):
    p = 1408
    n = (end + p - 1) // p
    pages = NS(p=p)
    table = torch.arange(n, 0, -1, dtype=torch.int32)[None]
    batch = NS(table=table, requests=torch.tensor([0]), ends=torch.tensor([end]), maximum=end)
    ids = torch.linspace(0, end - 1, 2048, dtype=torch.float64).long()[None]
    blocks, offsets, _, live = candidate.locations(pages, batch, ids, 0, 2048)
    assert live.all() and torch.equal((n - blocks) * p + offsets, ids)
    batch.ends.sub_(1)
    with pytest.raises(RuntimeError, match="causal"):
        candidate.locations(pages, batch, ids, 0, 2048)
