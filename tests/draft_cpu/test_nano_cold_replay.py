"""Small CPU caches for the isolated replay experiment. No graph capture required."""

from types import SimpleNamespace as Box

import pytest
import torch

from scripts import nano_cold_replay as trial
from vllm_cdna2.models.mistral5_nano.ordered_graph import Batch, Buffers, layers


def fixtures(n):
    recurrent = Box(
        num_prefills=0,
        num_prefill_tokens=0,
        num_actual_tokens=1,
        num_decodes=1,
        num_spec_decodes=0,
        non_spec_state_indices_tensor=torch.tensor([1]),
        non_spec_query_start_loc=torch.tensor([0, 1]),
        has_initial_state=torch.tensor([True]),
        spec_state_indices_tensor=None,
        non_spec_token_indx=None,
        num_accepted_tokens=None,
    )
    sparse = Batch(
        torch.tensor([[1]], dtype=torch.int32),
        torch.tensor([129]),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([2], dtype=torch.int32),
        2,
    )
    pools = {}
    for i, kind, _ in layers():
        if kind == "M":
            pools[i] = (torch.ones(4, 3, 2), torch.ones(4, 2)), recurrent
        elif kind != "-":
            pools[i] = Box(cache=torch.zeros(4, 128, 1), p=128, draft=False, index_mode="scalar"), sparse
    buffers = Buffers()
    buffers.update(pools.__getitem__)
    recurrent.num_prefills = 1
    recurrent.num_prefill_tokens = recurrent.num_actual_tokens = n
    recurrent.num_decodes = 0
    recurrent.non_spec_state_indices_tensor.fill_(2)
    recurrent.has_initial_state.fill_(False)
    recurrent.non_spec_query_start_loc[-1] = n
    sparse.table[0, 0] = 3
    sparse.is_prefilling = torch.tensor([True])
    sparse.ends = torch.arange(1, n + 1, dtype=torch.int32)
    sparse.requests = torch.zeros(n, dtype=torch.int32)
    sparse.slots = torch.arange(384, 384 + n)
    sparse.maximum = n
    return buffers, pools, recurrent, sparse


@pytest.mark.parametrize("observe", [False, True])
@pytest.mark.parametrize("n", [6, 7])
def test_one_live_slot_and_ordinary_prompt_head(n, observe):
    b, pools, _, _ = fixtures(n)
    plan = trial._prepare(b, pools.__getitem__, n)
    recorded = []
    completed = []
    state, pages = plan
    assert len(state) == 32 and len(pages) == 1

    class Body:
        calls = 0

        def run(self, fn, x):
            j = self.calls
            assert len(completed) == j
            self.calls += 1
            for conv, memory, slot, dst in state:
                if dst is not None:
                    assert dst.item() == 2
                assert slot == 2 and (conv[slot] == j).all() and (memory[slot] == j).all()
                conv[slot] += 1
                memory[slot] += 1
            dst = pages[0][1]
            assert dst.ends.item() == j + 1 and dst.slots.item() == 384 + j
            assert dst.requests.item() == 0 and dst.table.item() == 3
            return x * 2

    body = Body()
    owner = Box(synchronize=lambda: completed.append(body.calls))
    graph = Box(body=body, owner=owner, failed=False, replay_count=17, pending_head=False)
    dispatch = Box(note_replays=recorded.append)
    ordered = Box(fusion=dispatch, experiments=dispatch)
    x = torch.arange(n)[:, None]
    audited = []

    def record(j, y):
        assert completed[-1] == j + 1
        audited.append((j, y.item()))

    out = trial._run(graph, ordered, x, plan, record if observe else None)
    assert torch.equal(out, x * 2)
    assert completed == list(range(1, n + 1))
    assert audited == ([(i, 2 * i) for i in range(n)] if observe else [])
    assert graph.replay_count == 17 + n and graph.body.calls == n and recorded == [1] * (2 * n)
    assert not graph.failed and not graph.pending_head
    for conv, memory, _, _ in state:
        for t in (conv, memory):
            assert (t[[0, 1, 3]] == 1).all() and (t[2] == n).all()


@pytest.mark.parametrize(
    "fault",
    [
        "rows",
        "width",
        "initial",
        "decodes",
        "spec",
        "partial",
        "pending",
        "padding",
        "slot",
        "offset",
        "continued",
        "ends",
        "page",
        "mapping",
        "dtype",
        "users",
        "reallocated",
        "regrouped",
        "index",
        "draft",
    ],
)
def test_reject_before_cache_writes(fault):
    n = 6
    b, pools, m, s = fixtures(n)
    i = max(k for k, (_, meta) in pools.items() if meta is s)
    pool = pools[i][0]
    if fault == "rows":
        n = 5
    elif fault == "width":
        b.limit = 2048
    elif fault == "initial":
        m.has_initial_state.fill_(True)
    elif fault == "decodes":
        m.num_decodes = 1
    elif fault == "spec":
        m.spec_state_indices_tensor = torch.tensor([[1, 2]])
    elif fault == "partial":
        m.num_actual_tokens -= 1
    elif fault == "pending":
        m.num_accepted_tokens = torch.tensor([1])
    elif fault == "padding":
        m.non_spec_state_indices_tensor.fill_(0)
    elif fault == "slot":
        m.non_spec_state_indices_tensor.fill_(4)
    elif fault == "offset":
        m.non_spec_query_start_loc[0] = 1
    elif fault == "continued":
        s.is_prefilling.fill_(False)
    elif fault == "ends":
        s.ends[0] = 2
    elif fault == "page":
        s.table[0, 0] = 4
    elif fault == "mapping":
        s.slots[-1] = s.slots[0]
    elif fault == "dtype":
        s.slots = s.slots.float()
    elif fault == "users":
        s.requests[-1] = 1
    elif fault == "reallocated":
        pool.cache = pool.cache.clone()
    elif fault == "regrouped":
        pools[i] = (pool, Box(**vars(s)))
    elif fault == "index":
        pool.index_mode = "mfma"
    else:
        for store, meta in pools.values():
            if meta is s:
                store.draft = True
    with pytest.raises(ValueError):
        trial._prepare(b, pools.__getitem__, n)
    for store, meta in pools.values():
        if meta is m:
            assert all((t == 1).all() for t in store)


@pytest.mark.parametrize("fault", ["copy", "capture", "missing", "completion"])
def test_failed_replay_is_terminal(fault):
    b, pools, _, _ = fixtures(6)
    plan = trial._prepare(b, pools.__getitem__, 6)

    class Body:
        calls = 0

        def run(self, fn, x):
            if self.calls == 1 and fault != "completion":
                if fault == "copy":
                    raise RuntimeError("Copy failed")
                if fault == "capture":
                    return fn(x)
                return x
            self.calls += 1
            return x

    def synchronize():
        if fault == "completion" and body.calls == 2:
            raise RuntimeError("Completion failed")

    body = Body()
    g = Box(body=body, owner=Box(synchronize=synchronize), failed=False, replay_count=0)
    dispatch = Box(note_replays=lambda count: None)
    with pytest.raises(RuntimeError):
        trial._run(g, Box(fusion=dispatch, experiments=dispatch), torch.ones(6, 1), plan, None)
    assert g.failed and g.replay_count == 1
