import pytest
import torch

from vllm_cdna2.models.mistral5_flash import expert_graph as graph
from vllm_cdna2.models.mistral5_flash.check_expert_graph import compare


@pytest.mark.parametrize("part", [1, 2])
def test_rank_reconstruction(part):
    n, k = (7168, 1536) if part == 1 else (1536, 7168)
    raw = torch.randint(256, (n, k // 2), dtype=torch.uint8)
    scale = torch.randint(255, (n, k // 32), dtype=torch.uint8)
    parts = [graph.rank_pair(raw, scale, i, part) for i in range(8)]
    for column, original in enumerate((raw, scale)):
        assert torch.equal(torch.cat([p[column] for p in parts], dim=part - 1), original)
    for rank in (True, -1, 8):
        with pytest.raises(ValueError):
            graph.rank_pair(raw, scale, rank, part)
    with pytest.raises(ValueError):
        graph.rank_pair(raw, scale[:, :-1], 0, part)
    scale[-1, -1] = 255
    with pytest.raises(ValueError, match="Reserved"):
        graph.rank_pair(raw, scale, 7, part)


def test_partial_error_checked_per_slot():
    expected = torch.tensor([[1e6], [1.0]])
    assert compare(expected, expected)["max_relative_l2"] == 0
    for value in (1.001, float("nan"), float("inf")):
        actual = expected.clone()
        actual[1] = value
        with pytest.raises(ValueError):
            compare(actual, expected)
