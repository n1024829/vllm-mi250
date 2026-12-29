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
