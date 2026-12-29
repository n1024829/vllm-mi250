import pytest
import torch

from vllm_cdna2.models.mistral5_flash.rank_graphs import SIZE, drift, passed, reductions


def test_fp32_reduction_order():
    parts = [torch.full((SIZE,), x, dtype=torch.float32) for x in (2**26, 1, -(2**26), 1, 0, 0, 0, 0)]
    sums = reductions(parts)
    assert (sums["serial"] == 1).all()
    assert (sums["balanced"] == 0).all()
    for bad in (parts[:-1], [p.bfloat16() for p in parts]):
        with pytest.raises(ValueError):
            reductions(bad)


def test_gates():
    x = torch.tensor([[100.0], [1.0]])
    same = drift(x, x)
    row = dict(
        token=1,
        reference=1,
        routes=[1, 2],
        expected_routes=[1, 2],
        chosen=0,
        max_logit=0,
        slots=same,
        shared=same,
        hidden=same,
    )
    assert passed(row)
    for change in (
        dict(token=2),
        dict(routes=[2, 1]),
        dict(chosen=0.11),
        dict(max_logit=float("nan")),
        dict(slots=drift(x + 0.02, x)),
    ):
        assert not passed(row | change)
    with pytest.raises(ValueError):
        drift(x * float("inf"), x)
