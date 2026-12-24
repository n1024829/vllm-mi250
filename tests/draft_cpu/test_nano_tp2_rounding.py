import torch


def test_tp2_fixture_detects_premature_rounding():
    left = torch.tensor([1 + 1 / 256, 2], dtype=torch.float32)
    right = torch.tensor([-1, 4], dtype=torch.float32)
    assert (left + right).tolist() == [1 / 256, 6]
    assert (left.bfloat16() + right.bfloat16()).tolist() == [0, 6]
    factors = torch.tensor([1, 2], dtype=torch.float32).repeat(384)
    row_left = left[:, None] * factors
    row_right = right[:, None] * factors
    expected = torch.tensor([1 / 256, 6], dtype=torch.float32)[:, None] * factors
    assert torch.equal(row_left + row_right, expected)
    rounded = row_left.bfloat16() + row_right.bfloat16()
    assert torch.equal(
        rounded, torch.tensor([0, 6], dtype=torch.float32)[:, None].bfloat16() * factors.bfloat16()
    )
