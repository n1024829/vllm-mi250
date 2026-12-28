"""Offline checks for the two-row verification probe."""

from types import SimpleNamespace as NS

import pytest

from scripts.nano_mtp_verify import verification


def target():
    graph = NS(rows=2, head=None, body=None, failed=False)
    graph.invalidate = lambda: setattr(graph, "head", None)
    graph.new_replay = lambda: NS(run=lambda fn, x: fn(x), graph=None)
    ops = NS(convolution="vector", _mix=None, _readout=None)
    bank = NS(ordered=ops, batch_mtp_gdp=True, serial_projections=True, observer=None)
    return NS(decode_graph=graph, model=bank, tp=1, prefill=False)


@pytest.mark.parametrize("field,value", [("rows", 1), ("rows", 3), ("head", object()), ("failed", True)])
def test_wrong_graph(field, value):
    t = target()
    setattr(t.decode_graph, field, value)
    with pytest.raises(ValueError, match="depth-one"):
        with verification(t, fused=True):
            pytest.fail("accepted unsupported verification")


def test_head_unchanged_and_rollback_on_error():
    t = target()
    graph = t.decode_graph
    create = graph.new_replay
    with pytest.raises(RuntimeError, match="interrupt"):
        with verification(t, fused=True) as captures:
            graph.head = graph.new_replay()
            assert graph.head.run(lambda x: x + 1, 41) == 42
            assert not captures
            raise RuntimeError("interrupt")
    assert graph.new_replay is create and graph.head is None
