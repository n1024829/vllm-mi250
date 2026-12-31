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


def test_target_gates_require_exact_subsequent_selection():
    from vllm_cdna2.models.mistral5_flash import target_ranks

    zero = dict(max_relative_l2=0.0, changed=0)
    row = dict(slots=zero, shared=zero, residual=zero, max_key_error=0, next_route=True)
    assert target_ranks.passed(row)
    for change in (dict(next_route=False), dict(max_key_error=float("nan")), dict(max_key_error=0.101)):
        assert not target_ranks.passed(row | change)
    for name in ("slots", "shared", "residual"):
        assert not target_ranks.passed(row | {name: dict(max_relative_l2=0.0101)})
    for value in (torch.zeros(SIZE - 1), torch.ones(SIZE).bfloat16(), torch.full((SIZE,), torch.inf)):
        with pytest.raises(ValueError, match="Invalid reduced"):
            target_ranks.compare({}, value, {}, {}, {})


def test_logical_target_prefix_and_restore(monkeypatch):
    from vllm_cdna2.models.mistral5_flash import rank_graphs

    calls = []

    class Component:
        def __init__(self, weights, rank, *, prefix):
            assert prefix == "layers.5."
            self.rank = rank

        def apply(self, value):
            calls.append((value, self.rank))
            return torch.full((SIZE,), float(value + self.rank))

    monkeypatch.setattr(rank_graphs, "FeedForwardGraph", Component)
    results = rank_graphs.logical([(1,), (3,)], {}, prefix="layers.5.")
    assert calls == [(value, r) for value in (1, 3, 1) for r in range(8)]
    assert [int(r["serial"][0]) for r in results] == [36, 52]
