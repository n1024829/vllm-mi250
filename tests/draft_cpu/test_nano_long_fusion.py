from types import SimpleNamespace as NS

import pytest

from scripts.nano_long_fusion import long_pair


@pytest.fixture
def target():
    ordered = NS(prefill_kernel="wide16_expert128_qkv", convolution="vector", context_limit=4096)
    graph = NS(rows=1, four=False, failed=False, pending_head=False, replay_count=17)

    def invalidate():
        graph.body = graph.head = graph.inputs = None

    graph.invalidate = invalidate
    invalidate()
    return NS(model=NS(ordered=ordered), decode_graph=graph, prefill=True, tp=1, candidate=True, draft=False)


def replay(target, calls, *, count=32, phases=(False, True), width=4096):
    graph = target.decode_graph
    graph.inputs = NS(limit=width, rows=1)
    graph.body, graph.head = NS(calls=calls), NS(calls=calls)
    guard = getattr(target.model.ordered, "fusion", None)

    def body():
        for _ in range(count):
            guard.note("conv")
            guard.note("rms")

    if guard:
        assert not guard.active
        for capture in phases:
            guard.forward(body, capture=capture)
        guard.note_replays(calls)
    graph.replay_count += calls


@pytest.mark.parametrize("calls", [6, 126, 27, 507])
def test_control_fusion_control(target, calls):
    for enabled in (False, True, False):
        with long_pair(target, enabled=enabled, expected_replays=calls) as guard:
            assert (guard is not None) == enabled
            replay(target, calls)
        assert not hasattr(target.model.ordered, "fusion")
        assert target.decode_graph.body is target.decode_graph.head is None


@pytest.mark.parametrize(
    "change",
    [
        dict(width=128),
        dict(width=2048),
        dict(count=31),
        dict(count=33),
        dict(phases=(True,)),
        dict(phases=(False,)),
        dict(phases=(False, True, True)),
        dict(calls=5),
    ],
)
def test_incomplete_or_wrong_graph(target, change):
    with pytest.raises(ValueError), long_pair(target, enabled=True, expected_replays=6):
        replay(target, **{"calls": 6, **change})
    assert not hasattr(target.model.ordered, "fusion")
    assert target.decode_graph.body is None


@pytest.mark.parametrize(
    "scope,attr,value",
    [
        ("target", "tp", 2),
        ("target", "candidate", False),
        ("target", "draft", True),
        ("target", "prefill", False),
        ("ordered", "prefill_kernel", "off"),
        ("ordered", "fusion", object()),
        ("ordered", "experiments", object()),
        ("ordered", "context_limit", 8192),
        ("ordered", "convolution", "divide"),
        ("graph", "four", True),
        ("graph", "rows", 2),
        ("graph", "failed", True),
        ("graph", "head", object()),
        ("graph", "body", object()),
        ("graph", "pending_head", True),
    ],
)
def test_reject_incompatible_profile(target, scope, attr, value):
    obj = {"target": target, "ordered": target.model.ordered, "graph": target.decode_graph}[scope]
    setattr(obj, attr, value)
    with pytest.raises(ValueError), long_pair(target, enabled=True, expected_replays=6):
        pytest.fail("invalid graph admitted")
    assert getattr(obj, attr) is value


def test_poisoned_graph_requires_restart(target):
    with pytest.raises(RuntimeError), long_pair(target, enabled=True, expected_replays=6):
        replay(target, 6)
        target.decode_graph.failed = True
        raise RuntimeError("failed after write")
    assert not hasattr(target.model.ordered, "fusion")
    assert target.decode_graph.failed
    with pytest.raises(ValueError), long_pair(target, enabled=False, expected_replays=6):
        pytest.fail("reused poisoned graph")
