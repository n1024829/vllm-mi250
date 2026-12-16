import torch

from scripts.intuit_cpu import rank


def test_first_choice_rank_breaks_ties_by_token_id():
    scores = torch.tensor([7, 3, 7, 1], dtype=torch.bfloat16)
    assert [rank(scores, i) for i in range(4)] == [1, 3, 2, 4]
