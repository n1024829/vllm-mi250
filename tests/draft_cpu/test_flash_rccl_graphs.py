import pytest
import torch

from vllm_cdna2.models.mistral5_flash.rccl_graphs import SIZE, check_sums


def test_collective_checks_each_branch_and_slot():
    expected = torch.ones(SIZE)
    assert check_sums(expected, expected)["shared"]["changed"] == 0
    for index in (0, -1):
        changed = expected.clone()
        changed[index] += 0.001
        with pytest.raises(ValueError, match="collective mismatch"):
            check_sums(changed, expected)
    for bad in (expected[:-1], expected.bfloat16(), expected * float("inf")):
        with pytest.raises(ValueError):
            check_sums(bad, expected)
