import pytest
import torch

from vllm_cdna2.models.mistral5_flash import mi250


@pytest.mark.parametrize("rows", [2, 32768])
def test_row_ownership_and_collective(rows):
    table = torch.arange(rows * 8).reshape(-1, 1).remainder(251).bfloat16()
    parts = table.chunk(8)
    tokens = mi250.test_tokens(rows)
    assert tokens[0] == tokens[-1] == 0
    assert len(set(tokens)) == 16 and max(tokens) == len(table) - 1
    for index in tokens:
        token = torch.tensor([index])
        values = [mi250.contribution(part, token, i) for i, part in enumerate(parts)]
        for rank, value in enumerate(values):
            assert value[0] == (table[index, 0] if rank == index // rows else 0)
        reduced = torch.stack(values).sum(0)
        assert reduced[0] == table[index, 0] and reduced[1] == 8 * index + 36


def test_preflight_has_distinct_rows():
    table = mi250.preflight_table()
    assert table.shape == (16, 5632)
    assert table.dtype == torch.bfloat16
    assert torch.unique(table, dim=0).size(0) == 16
