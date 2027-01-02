from types import SimpleNamespace as Box

import pytest

from scripts.nano_head_profile import screen, trace


class Event:
    def __init__(self, *, enable_timing):
        assert enable_timing
        self.recorded = False

    def record(self):
        assert not self.recorded
        self.recorded = True

    def synchronize(self):
        assert self.recorded

    def elapsed_time(self, other):
        assert self.recorded and other.recorded
        return 2.0


class Replay:
    calls = 10
    graph = object()

    def run(self, fn, hidden):
        self.calls += 1
        return fn(hidden)


def execute(fault):
    head = Replay()
    graph = Box(rows=1, failed=False, pending_head=False, owner="stream", head=head)
    target = Box(
        draft=False,
        tp=1,
        vocab_head_mode="cached_fp32",
        short_graph=Box(narrow=True),
        decode_graph=graph,
        _logits=lambda x: Box(shape=(1, 262144)),
    )
    cuda = Box(
        Event=Event, is_current_stream_capturing=lambda: fault == "capture", current_stream=lambda: "stream"
    )
    if fault == "mode":
        target.vocab_head_mode = "off"

    def generate():
        for i in range({"short": 62, "extra": 64}.get(fault, 63)):
            if fault == "interrupt" and i == 2:
                raise RuntimeError("interrupted")
            if fault == "replace" and i == 3:
                head.graph = object()
            if fault == "skip" and i == 4:
                head.calls -= 1
            head.run(target._logits, Box(shape=(2 if fault == "width" else 1, 3072)))
        graph.pending_head = fault == "pending"
        return "complete"

    try:
        return trace(target, generate, cuda)
    finally:
        assert "run" not in vars(head)


def test_trace_restores_binding_on_completion_and_interruption():
    assert execute(None) == ("complete", [2.0] * 63)
    with pytest.raises(RuntimeError, match="interrupted"):
        execute("interrupt")


@pytest.mark.parametrize(
    "fault", ["short", "extra", "mode", "replace", "capture", "skip", "width", "pending"]
)
def test_wrong_replay_rejected(fault):
    with pytest.raises(ValueError, match="warmed"):
        execute(fault)


def test_three_percent_speedup_uses_reciprocal_time_and_per_trace_medians():
    threshold = 300 / 103
    rows = [[1.0] * 63, [threshold] * 32 + [0.1] * 31, [7.0] * 63]
    result = screen(rows, [11.0, 10.0, 9.0])
    assert result["material"] and result["head_ms"] == result["required_ms"] == threshold
    assert not screen(rows, [9.0] * 3)["material"]


@pytest.mark.parametrize("value", [0, -1.0, float("inf"), float("nan"), True])
def test_bad_event_or_rate(value):
    rows = [[1.0] * 63 for _ in range(3)]
    with pytest.raises(ValueError, match="Invalid"):
        screen(rows, [30, value, 30])
    rows[1][0] = value
    with pytest.raises(ValueError, match="Invalid"):
        screen(rows, [30] * 3)


@pytest.mark.parametrize("rows", [[[1.0] * 63] * 2, [[1.0] * 62] * 3])
def test_incomplete_trials(rows):
    with pytest.raises(ValueError, match="Incomplete"):
        screen(rows, [30] * 3)
