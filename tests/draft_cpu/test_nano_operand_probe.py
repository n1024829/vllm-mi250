"""Contract checks for the isolated direct-operand experiment."""

import pytest
import torch

from scripts import nano_operand_probe as p
from vllm_cdna2.models.mistral5_nano.layout import schema


def test_inventory():
    keys = {key.removesuffix(".qscale_weight") for key, _ in schema() if key.endswith(".qscale_weight")}
    actual = set(p.sites())
    assert len({p.family(name) for name in actual}) == 11
    assert {name for name in actual if ".experts." not in name} == keys
    assert len(actual - keys) == 56


def test_rollback():
    def observations():
        ids = torch.arange(10)[None, :]
        return dict(
            routes={"a": (ids, torch.ones_like(ids).float(), torch.ones(1))},
            mixed={"a": torch.ones(1)},
            states={"a": torch.ones(1)},
            logits={i: torch.zeros(1, 12) for i in range(6)},
        )

    ids = [1] * 2434
    a, b = observations(), observations()
    assert p.compare(a, b, ids, rollback=True)["teacher"]["kl"] == [0] * 6
    b["states"]["a"].zero_()
    with pytest.raises(ValueError, match="Rollback mismatch"):
        p.compare(a, b, ids, rollback=True)
    del b["logits"][0]
    with pytest.raises(ValueError, match="Incomplete teacher"):
        p.compare(a, b, ids)


def test_routes_and_state():
    ids = torch.arange(10).repeat(3, 1)
    alt = ids.clone()
    alt[0, 0] = 11
    alt[1] = alt[1].flip(0)
    gains = torch.rand(3, 10)
    gaps = torch.tensor([0.01, 0.02, 0.03])
    a = (ids, gains, gaps)
    b = (alt, gains, gaps)
    assert p.routes(a, b)[:3].tolist() == [1, 1, 0]
    assert p.delta(torch.tensor([0.0]), torch.tensor([-0.0])).tolist() == [1, 0]
    with pytest.raises(ValueError):
        p.check_rows([[float("nan")]])
