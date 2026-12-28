"""Diagnostic only. Apply the existing GDP pair to one TP1 native MTP target graph."""

from contextlib import contextmanager
from unittest.mock import patch

from vllm_cdna2.models.mistral5_nano.nano_full import require


def _check(target):
    graph = target.decode_graph
    bank = target.model
    ops = bank.ordered
    require(
        target.tp == 1
        and not target.prefill
        and bank.batch_mtp_gdp
        and bank.serial_projections
        and bank.observer is None
        and graph is not None
        and graph.rows == 2
        and graph.body is None
        and graph.head is None
        and not graph.failed
        and ops is not None
        and ops.convolution == "vector"
        and getattr(ops, "fusion", None) is None
        and getattr(ops, "experiments", None) is None,
        "Expected an uncaptured ordered depth-one target",
    )
    return graph, ops


@contextmanager
def verification(target, *, fused, observe=None):
    """Replace only the target body's two-row warmup and capture. Drop it on exit."""
    graph, ops = _check(target)
    create = graph.new_replay
    mix, readout = ops._mix, ops._readout
    captures = []

    def build(forward, x):
        import torch

        from vllm_cdna2.models.mistral5_nano.ordered_fusion import conv_silu, gated_rms

        capturing = torch.cuda.is_current_stream_capturing()
        counts = [0, 0]

        def record(kind, value):
            if capturing and observe is not None:
                observe(kind, value)

        def convolution(conv, raw, kernel, *, release=False):
            require(len(raw) == 2 and not release, "Wrong verification width")
            if fused:
                history = torch.cat((conv, raw))
                mixed, updated = conv_silu(history, kernel), history[1:]
            else:
                mixed, updated = mix(conv, raw, kernel)
            counts[0] += 1
            record("conv", mixed)
            return mixed, updated

        def normalize(outputs, logits, weight):
            require(len(outputs) == len(logits) == 2, "Wrong readout width")
            if fused:
                z = gated_rms(torch.stack(outputs), logits, ops.gate, weight)
            else:
                z = readout(outputs, logits, weight)
            counts[1] += 1
            record("rms", z)
            return z

        with patch.object(ops, "_mix", convolution), patch.object(ops, "_readout", normalize):
            result = forward(x)
        require(counts == [32, 32], "Incomplete verification graph")
        if capturing:
            captures.append(tuple(counts))
        return result

    def new_replay():
        replay = create()
        original = replay.run

        def run(forward, x):
            if replay is graph.body:
                output = original(lambda buf: build(forward, buf), x)
            else:
                output = original(forward, x)
            if replay.graph is not None:
                # Replay an ordinary captured graph during clean trials.
                del replay.run
            return output

        replay.run = run
        return replay

    with patch.object(graph, "new_replay", new_replay):
        try:
            yield captures
        finally:
            graph.invalidate()
