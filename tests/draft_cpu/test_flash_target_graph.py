import pytest
import torch

from vllm_cdna2.io import digest
from vllm_cdna2.models.mistral5 import mistral5 as model
from vllm_cdna2.models.mistral5_flash.attention_graph import PAGE
from vllm_cdna2.models.mistral5_flash.check_target_graph import compare
from vllm_cdna2.models.mistral5_flash.target_graph import Target, validate


def test_target_layout():
    cfg = model.fixture("flash")[0]["config"]
    plan = validate(cfg)
    assert len(plan) == 56
    assert sum(moe for _, _, moe in plan) == 36
    for change in (
        dict(n_heads=16),
        dict(moe=cfg["moe"] | {"router_bias_space": "score"}),
        dict(dsa=cfg["dsa"] | {"topk": PAGE - 1}),
    ):
        with pytest.raises(ValueError):
            validate(cfg | change)


def test_target_stopping_and_request_bounds():
    graph = Target.__new__(Target)
    graph.layers = []
    graph.clear()
    with pytest.raises(ValueError):
        graph.commit(0, 2)
    graph.ends = [1, PAGE]
    graph.commit(0, 2)
    assert graph.stopped == [True, False]
    for slot in (0, 1, -1, 2, True):
        with pytest.raises(ValueError):
            graph.decode(4, slot)
    graph.clear()
    assert graph.ends == [0, 0] and graph.stopped == [False, False]
    for token in (-1, 262144, True):
        with pytest.raises(ValueError):
            graph.decode(token, 0)


def test_target_comparison_keeps_all_controls():
    routes = {"5": [9, 7]}
    h = torch.ones(1, 4).bfloat16()
    logits = torch.tensor([1.0, 2.0, 3.0])
    row = dict(position=0, routes=digest(routes), token=2, reference=logits.log_softmax(0)[2].item())
    args = dict(row=row, expected=h, hidden=h, routes=routes, logits=logits, control=logits, token=2)
    assert compare(**args)["passed"]
    for change in (
        dict(routes={"5": [7, 9]}),
        dict(hidden=h * 2),
        dict(token=1),
        dict(row=row | {"reference": -5.0}),
        dict(control=logits * 1.001),
        dict(row=row | {"token": 0}),
    ):
        assert not compare(**(args | change))["passed"]
    with pytest.raises(ValueError):
        compare(**(args | dict(logits=logits * float("nan"))))


def test_inactive_slot_and_nonzero_attention_tail():
    from types import SimpleNamespace

    from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
    from vllm_cdna2.models.mistral5_flash.check_target_graph import seed_unused_pages, slot_bytes
    from vllm_cdna2.models.mistral5_nano.sparse import Paged

    pages = Paged(torch.zeros((2, PAGE, 660), dtype=torch.uint8), False)
    recurrent = SimpleNamespace(conv=torch.zeros((2, 3), dtype=torch.bfloat16), state=torch.zeros((2, 4)))
    graph = SimpleNamespace(layers=[(None, None), (recurrent, None), (SimpleNamespace(pages=pages), None)])
    seed_unused_pages(graph)
    assert (cpu.unpack_rows(pages.kv[1]) == -2).all()
    before = slot_bytes(graph, 1)
    for x in (recurrent.conv, recurrent.state, pages.cache):
        x[0].fill_(3)
        assert torch.equal(slot_bytes(graph, 1), before)
        x[1].fill_(4)
        after = slot_bytes(graph, 1)
        assert not torch.equal(after, before)
        before = after


def test_greedy_feedback_rejects_stale_and_cross_slot_decisions():
    from types import SimpleNamespace

    from vllm_cdna2.models.mistral5_flash.check_target_graph import continuation

    rows = [dict(input_id=1), dict(input_id=10, token=20), dict(input_id=20, token=2)]
    assert continuation(rows) == ([1, 10], [20, 2])
    with pytest.raises(ValueError):
        continuation(rows + [dict(input_id=2, token=7)])
    graph = Target.__new__(Target)
    graph.layers = []
    graph.replays = 0
    graph.token, graph.slot, graph.pos = [torch.zeros(1, dtype=torch.long) for _ in range(3)]
    result = torch.zeros(1, dtype=torch.int32)
    graph.outputs = (result,)
    graph.graph = SimpleNamespace(replay=lambda: result.copy_(graph.token * 2))
    graph.clear()
    graph.decode(10, 1)
    with pytest.raises(ValueError):
        graph.advance(0)
    assert graph.advance(1)[-1].item() == 40
    graph.clear()
    with pytest.raises(ValueError):
        graph.advance(1)


def test_shortcut_rms_preserves_cpu_rounding():
    from vllm_cdna2.models.mistral5_flash.target_graph import cpu, shortcut_rms

    rng = torch.Generator().manual_seed(7)
    x = torch.randn(4, 5632, generator=rng).bfloat16()
    x[0].zero_()
    weight = torch.randn(5632, generator=rng).bfloat16()
    expected = cpu.rms(x, weight)
    assert torch.equal(shortcut_rms(x, weight), expected)
    actual = shortcut_rms(x, weight, split_root=True)
    assert actual.dtype == expected.dtype and torch.equal(actual, expected)


def test_ordered_keys_pack_once_and_round_after_panel_addition(monkeypatch):
    from vllm_cdna2.models.mistral5_flash import gdp_graph as gdp

    x = torch.ones(1, gdp.DIM, dtype=torch.bfloat16)
    q = x.repeat(2, 1)
    v = -x
    k = x.new_zeros((3, gdp.DIM))
    k[:, 0] = 1
    k[:, 4095] = 2**-10
    k[:, 4096] = -1
    calls = []

    def partial(row, weight):
        assert weight.is_contiguous() and row.is_contiguous()
        calls.append((weight.data_ptr(), weight.shape[1]))
        return row.float() @ weight.float().T

    monkeypatch.setattr(gdp, "ordered_partial", partial)
    monkeypatch.setattr(gdp, "linear", lambda row, w: (row.float() @ w.float().T).bfloat16())
    op = gdp.OrderedKeys(q, k, v)
    for row in (x, -x):
        expected = (row.float() @ torch.cat((q, k, v)).float().T).bfloat16()
        assert torch.equal(op(row), expected)
    assert calls[:2] == calls[2:]
    assert [width for _, width in calls[:2]] == [4096, 1536]
    with pytest.raises(ValueError, match="width"):
        gdp.OrderedKeys(q, k[:, :-1], v)


@pytest.mark.parametrize("ordered", [False, True])
def test_dense_prefix_reduces_fp32_before_rounding(monkeypatch, ordered):
    from types import SimpleNamespace

    from vllm_cdna2.models import mistral5
    from vllm_cdna2.models.mistral5_flash import target_graph as tg

    def prepare(x, table, active, **kwargs):
        active.copy_(x)

    def project(x, weight):
        return torch.full_like(x, 1 + 2**-10, dtype=torch.float32)

    def reduce(partial):
        assert partial.dtype == torch.float32
        partial.sub_(1)

    def unexpected(*args):
        pytest.fail("Wrong dense W2 dispatch")

    monkeypatch.setattr(mistral5, "mistral5_launch", SimpleNamespace(prepare=prepare), raising=False)
    monkeypatch.setattr(tg.gdp, "linear", lambda x, w: x)
    monkeypatch.setattr(tg.gdp, "ordered_partial", project if ordered else unexpected)
    monkeypatch.setattr(tg, "fp32", unexpected if ordered else project)
    monkeypatch.setattr(tg.dist, "all_reduce", reduce)
    monkeypatch.setattr(tg.ordered_fp32, "write", lambda streams, update, gains: update)
    ffn = tg.FFN.__new__(tg.FFN)
    ffn.ordered_w2, ffn.moe = ordered, False
    ffn.tables, ffn.factors = [None], torch.ones(3)
    ffn.first = ffn.second = ffn.gains = None
    ffn.t = {"ffn_norm.weight": torch.ones(8)}
    update, ids = ffn.step(None, torch.ones(1, 3, 8).bfloat16())
    assert ids is None and update.dtype == torch.bfloat16
    assert (update == 2**-10).all()
