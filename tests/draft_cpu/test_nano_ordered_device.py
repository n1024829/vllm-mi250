"""Offline coverage for the optional Nano TP1 device coefficient tables."""

from pathlib import Path

import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu


@pytest.fixture
def experimental(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from vllm_cdna2.models.mistral5_nano import ordered_experiment

    return ordered_experiment


def test_decay_rows(experimental):
    grid = torch.arange(65536, dtype=torch.int32).short().view(cpu.BF).float()
    a = torch.linspace(-2.0, 1.0, 24).bfloat16()
    bias = torch.linspace(-1.5, 1.5, 24).bfloat16()
    decay = experimental.decay_table(a, bias, grid)
    assert decay.shape == (65536, 24) and decay.is_contiguous()
    gen = torch.Generator().manual_seed(1793)
    for _ in range(64):
        row = (torch.randn(24, generator=gen) * 4).bfloat16()
        expected = cpu.decay_logits(a, row, bias, None).exp()
        actual = decay[experimental._index(row), torch.arange(24)]
        assert torch.equal(actual.view(torch.int32), expected.view(torch.int32))
    with pytest.raises(ValueError):
        experimental.decay_table(a, bias, grid[:-1])


def test_tables_no_parameter_edits(experimental):
    x = torch.tensor([-5.25, 0.0, 3.5], dtype=cpu.BF)
    params = {
        "z.writer.write_logit": x,
        "z.writer.discount.retention_logit": x + 1,
        "z.reader.read_logit": x - 1,
    }
    original = {k: v.clone() for k, v in params.items()}
    tables = experimental.Tables(params)
    s = x[None, :, None].expand(2, 3, 3072)
    u = torch.ones(2, 3072)
    y = tables.write(s, u, params, "z", 0.1)
    assert torch.equal(y, cpu.wide_write(s, u, params, "z", 0.1))
    assert all(torch.equal(v, original[k]) for k, v in params.items())
    with pytest.raises(ValueError):
        tables.write(s, u, params, "z", 0.01)
