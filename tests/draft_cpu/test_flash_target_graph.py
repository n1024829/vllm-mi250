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


def test_combined_keeps_reference_choices_and_compacts_only_views():
    from vllm_cdna2.models.mistral5_flash.target_graph import compact_views, configuration

    assert configuration(False, False, False) == (False, "off")
    assert configuration(True, True, False) == (True, "cached_fp32")
    assert configuration(False, False, True) == (True, "direct_bf16")
    for a, b in ((True, False), (False, True), (True, True)):
        with pytest.raises(ValueError):
            configuration(a, b, True)
    base = torch.arange(80).view(8, 10)
    direct = torch.ones(5)
    weights = {"part": base[5:6], "direct": direct}
    compact_views(weights)
    assert torch.equal(weights["part"], base[5:6])
    assert weights["part"].untyped_storage().nbytes() == weights["part"].nbytes
    assert weights["direct"] is direct
