"""Diagnostic only. Use the existing single-row GDP fusions on four independent slots."""

from unittest.mock import patch

from vllm_cdna2.models.mistral5_nano.nano_full import require


def fused_body(target, replay, forward, buf):
    """Call only from the four-row Replay.run callback, never around a whole request."""
    import torch

    from vllm_cdna2.models.mistral5_nano.candidate import FusionDispatch

    graph = target.decode_graph
    bank = target.model
    ordered = bank.ordered
    require(
        target.candidate
        and not target.draft
        and target.tp == 1
        and not target.prefill
        and bank.serial_projections
        and not ordered.prefill
        and ordered.convolution == "vector"
        and not hasattr(ordered, "fusion")
        and not hasattr(ordered, "experiments")
        and graph.four
        and graph.body is replay
        and graph.head is not replay
        and graph.rows == replay.rows == graph.inputs.rows == 4
        and graph.inputs.limit == 128
        and replay.warmup
        and buf is replay.buffer
        and buf.shape == (4, 3072)
        and buf.dtype == torch.bfloat16
        and buf.is_cuda,
        "Expected an isolated four-slot short Nano target body",
    )
    capture = torch.cuda.is_current_stream_capturing()
    require(capture == (replay.graph is not None) and replay.calls == 0, "Unexpected replay phase")

    class FourSlots(FusionDispatch):
        def expected(self):
            return {key: 4 * count for key, count in super().expected().items()}

        def note(self, kernel):
            calls = self.calls
            want = "conv" if calls["conv"] == calls["rms"] else "rms"
            require(kernel == want, "Out-of-order four-slot fusion")
            super().note(kernel)

    guard = FourSlots(conv=True, rms=True)
    with patch.object(ordered, "fusion", guard, create=True):
        result = guard.forward(lambda: forward(buf), capture=capture)
        require(ordered.fusion is guard, "Changed four-slot binding")
    require(
        not hasattr(ordered, "fusion")
        and not guard.active
        and not guard.failed
        and guard.warmups == int(not capture)
        and guard.captures == int(capture)
        and guard.calls == {"conv": 128, "rms": 128},
        "Incomplete four-slot fusion",
    )
    return result, guard.calls
