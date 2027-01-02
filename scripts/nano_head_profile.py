"""Measure the warmed one-row Nano vocabulary replay separately from #104 delivery."""

import math
from statistics import median
from unittest.mock import patch

INTERVALS = 63


def _check(condition):
    if not condition:
        raise ValueError("Expected 63 warmed Nano vocabulary replays on the same target graph")


def trace(target, generate, cuda):
    """Bracket only the head replay, including its input copy and output clone."""
    graph = target.decode_graph
    _check(
        not target.draft
        and target.tp == 1
        and target.vocab_head_mode == "cached_fp32"
        and target.short_graph.narrow
        and graph.rows == 1
        and not graph.failed
        and not graph.pending_head
        and graph.head is not None
        and graph.head.graph is not None
        and graph.owner is not None
    )
    head = graph.head
    captured = head.graph
    original = head.run
    before = head.calls
    pairs = [(cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)) for _ in range(INTERVALS)]
    seen = 0

    def timed(fn, hidden):
        nonlocal seen
        _check(
            seen < INTERVALS
            and fn == target._logits
            and hidden.shape == (1, 3072)
            and not cuda.is_current_stream_capturing()
            and cuda.current_stream() == graph.owner
        )
        start, end = pairs[seen]
        start.record()
        output = original(fn, hidden)
        end.record()
        seen += 1
        _check(output.shape == (1, 262144) and head.calls == before + seen and head.graph is captured)
        return output

    with patch.object(head, "run", timed):
        result = generate()
    _check(
        seen == INTERVALS
        and target.decode_graph is graph
        and graph.head is head
        and head.graph is captured
        and head.run == original
        and head.calls == before + INTERVALS
        and not graph.failed
        and not graph.pending_head
    )
    pairs[-1][1].synchronize()
    times = [start.elapsed_time(end) for start, end in pairs]
    _check(all(math.isfinite(t) and t > 0 for t in times))
    return result, times


def screen(traces_ms, decode_tps):
    """Could removing the whole head interval meet the registered 3% rate goal?"""
    if len(traces_ms) != 3 or len(decode_tps) != 3 or any(len(row) != INTERVALS for row in traces_ms):
        raise ValueError("Incomplete Nano head profile")
    for row in [*traces_ms, decode_tps]:
        if not all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in row):
            raise ValueError("Invalid Nano head profile")
    head = median(median(row) for row in traces_ms)
    interval = 1000 / median(decode_tps)
    required = interval * 3 / 103
    return dict(head_ms=head, interval_ms=interval, required_ms=required, material=head >= required)
