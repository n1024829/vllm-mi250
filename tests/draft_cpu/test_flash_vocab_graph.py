import pytest
import torch

from vllm_cdna2.models.inkling2.draft_cpu import local_pair
from vllm_cdna2.models.mistral5_flash.vocab_graph import ROWS, VOCAB, compare, winner


def test_vocab_winner_on_rank_edges_and_ties():
    x = torch.zeros(VOCAB)
    for indices in ([VOCAB - 1], [ROWS, ROWS - 1, VOCAB - 1], [0, ROWS - 1], []):
        x.zero_()
        x[list(indices)] = 2
        pairs = [torch.cat(local_pair(part[None], i * ROWS, ROWS)) for i, part in enumerate(x.split(ROWS))]
        score, token = winner(torch.stack(pairs))
        assert token.item() == min(indices, default=0)
        assert score.item() == x.max().item()


def test_vocabulary_error_gates_include_tail():
    scores = torch.tensor([2.0, 1.0, -99.0])
    assert compare(scores, scores, 2.0, 0)["max_error"] == 0
    for value, score, token in ((-98.0, 2.0, 0), (-99.0, 2.0, 1), (-99.0, 1.0, 0), (float("nan"), 2.0, 0)):
        actual = scores.clone()
        actual[-1] = value
        with pytest.raises(ValueError):
            compare(actual, scores, score, token)


def test_direct_vocabulary_dispatch_and_shape(monkeypatch):
    from types import SimpleNamespace

    from vllm_cdna2.models.mistral5_flash import vocab_graph as graph

    assert graph.modes(False) == ("off", "cached_fp32", "cached_fp32", "off")
    assert graph.modes(True) == ("cached_fp32", graph.DIRECT, graph.DIRECT, "cached_fp32")
    h = torch.empty((1, graph.DIM), device="meta", dtype=torch.bfloat16)
    module = SimpleNamespace(weight=h.expand(ROWS, -1).contiguous())
    calls = []
    monkeypatch.setattr(graph, "fp32", lambda x, w: calls.append((x.shape, w.shape)))
    graph.logits_for(h, module, graph.DIRECT)
    assert calls == [((1, graph.DIM), (ROWS, graph.DIM))]
    for x in (h.float(), h[:, :-1], h.expand(2, -1)):
        with pytest.raises(ValueError):
            graph.logits_for(x, module, graph.DIRECT)
    module.weight = h.expand(ROWS, -1)
    with pytest.raises(ValueError):
        graph.logits_for(h, module, graph.DIRECT)
