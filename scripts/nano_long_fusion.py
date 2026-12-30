"""Private-worker diagnostic for the 4K one-row replay. No serving selector."""

from contextlib import contextmanager, nullcontext
from unittest.mock import patch

from vllm_cdna2.models.mistral5_nano.nano_full import require


@contextmanager
def long_pair(target, *, enabled, expected_replays):
    """Own a fresh graph for one prompt length and drain it before returning."""
    from vllm_cdna2.models.mistral5_nano.candidate import FusionDispatch

    graph = target.decode_graph
    ordered = target.model.ordered
    require(
        type(enabled) is bool
        and type(expected_replays) is int
        and expected_replays > 0
        and target.tp == 1
        and target.candidate
        and not target.draft
        and target.prefill
        and ordered.prefill_kernel == "wide16_expert128_qkv"
        and ordered.convolution == "vector"
        and ordered.context_limit == 4096
        and not hasattr(ordered, "fusion")
        and not hasattr(ordered, "experiments")
        and graph is not None
        and graph.rows == 1
        and not graph.four
        and not graph.failed
        and not graph.pending_head
        and graph.body is graph.head is graph.inputs is None,
        "Expected an idle one-row Nano target with ordered QKV prefill",
    )

    class LongGraph(FusionDispatch):
        def forward(self, fn, *, capture):
            require(
                graph is target.decode_graph
                and graph.inputs.limit == 4096
                and graph.inputs.rows == graph.rows == 1
                and graph.body is not None
                and self.warmups == int(capture)
                and self.captures == 0,
                "Unexpected long graph width or capture sequence",
            )
            return super().forward(fn, capture=capture)

    guard = LongGraph(conv=True, rms=True) if enabled else None
    scope = patch.object(ordered, "fusion", guard, create=True) if enabled else nullcontext()
    start = graph.replay_count
    with scope:
        try:
            yield guard
            require(
                target.decode_graph is graph
                and target.model.ordered is ordered
                and getattr(ordered, "fusion", None) is guard
                and not graph.failed
                and not graph.pending_head
                and graph.inputs is not None
                and graph.inputs.limit == 4096
                and graph.body is not None
                and graph.head is not None
                and graph.body.calls == graph.head.calls == graph.replay_count - start == expected_replays,
                "Incomplete 4K body or head",
            )
            if enabled:
                require(
                    guard.warmups == guard.captures == 1
                    and guard.calls == {"conv": 32, "rms": 32}
                    and guard.replays == expected_replays
                    and not guard.failed
                    and not guard.active,
                    "Incomplete ordered fusion dispatch",
                )
        finally:
            if not graph.failed:
                graph.invalidate()
