"""One packed Nano 4K decode call in an isolated study worker (#320)."""

from contextlib import contextmanager
from unittest.mock import patch


def probabilities(score, live, record):
    import torch

    from vllm_cdna2.models.mistral5_nano.short_softmax import _HIGH, _LOW, _POLY, OPTS, _softmax

    if (
        score.shape != (1, 16, 2048)
        or score.dtype != torch.float32
        or not score.is_cuda
        or live.shape != (1, 2048)
        or live.dtype != torch.bool
        or live.device != score.device
        or not score.is_contiguous()
        or not live.is_contiguous()
    ):
        raise ValueError("Expected one contiguous packed Nano target query at 2048 keys")
    out = torch.empty_like(score)
    kernel = _softmax[(16,)](score, live, out, 2048, _HIGH, _LOW, _POLY, allow_flush_denorm=False, **OPTS)
    if kernel.n_spills:
        raise RuntimeError("Packed Nano softmax spilled")
    record(kernel)
    return out


@contextmanager
def selected(record):
    """Call around a single packed query. Never install on the prefill path."""
    from vllm_cdna2.models.mistral5_nano import prefill_attention
    from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax

    if prefill_attention.vector_softmax is not vector_softmax:
        raise RuntimeError("Unexpected packed probability binding")
    calls = 0

    def run(score, live):
        nonlocal calls
        calls += 1
        if calls != 1:
            raise RuntimeError("Unexpected second packed softmax")
        return probabilities(score, live, record)

    with patch.object(prefill_attention, "vector_softmax", run):
        yield
    if calls != 1:
        raise RuntimeError("Missing packed softmax")
