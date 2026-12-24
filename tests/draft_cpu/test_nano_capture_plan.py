"""Compare the offline baseline with real dispatch and ordered normalization."""

from types import SimpleNamespace as NS

import pytest
import torch

from scripts.nano_capture_plan import replay
from vllm_cdna2.models.mistral5_nano import decode_graph
from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax


def test_baseline_capacity_matches_binding():
    state = NS(num_prefills=0, num_decodes=1, non_spec_state_indices_tensor=torch.tensor([1]))
    sparse = NS(
        is_prefilling=torch.tensor([False]),
        table=torch.tensor([[1, 2, 3]]),
        slots=torch.tensor([1409]),
        requests=torch.tensor([0]),
    )
    meta = {i: (None, state) if kind == "M" else (NS(p=1408), sparse) for i, kind, _ in decode_graph.layers()}
    for length in (2, 127, 128, 129, 256, 512, 1024, 2048, 2049, 4096):
        sparse.maximum = length
        sparse.slots[0] = 1408 + length - 1
        sparse.ends = torch.tensor([length])
        limit = decode_graph.capacity(meta.__getitem__)
        assert replay([(1, length)])["key_positions"] == min(limit, 2048)


@pytest.mark.parametrize("width", [128, 256, 512, 1024])
def test_short_peers_preserve_exact_masked_weights(width):
    generator = torch.Generator().manual_seed(width)
    scores = torch.randn(4, 16, 2048, generator=generator)
    live = torch.arange(2048)[None, :] < torch.tensor([2, 7, width - 1, width])[:, None]
    scores.masked_fill_(~live[:, None, :], torch.nan)
    baseline = vector_softmax(scores, live)
    reduced = vector_softmax(scores[:, :, :width], live[:, :width])
    assert torch.equal(reduced, baseline[:, :, :width])
    assert not baseline[:, :, width:].any()
