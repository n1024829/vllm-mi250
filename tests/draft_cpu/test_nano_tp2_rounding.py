import torch


def test_tp2_fixture_detects_premature_rounding():
    left = torch.tensor([1 + 1 / 256, 2], dtype=torch.float32)
    right = torch.tensor([-1, 4], dtype=torch.float32)
    assert (left + right).tolist() == [1 / 256, 6]
    assert (left.bfloat16() + right.bfloat16()).tolist() == [0, 6]
