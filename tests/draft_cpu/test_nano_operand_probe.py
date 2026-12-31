"""Contract checks for the isolated direct-operand experiment."""

from types import SimpleNamespace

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
    p.screen("cpu")


def test_alias_and_restore():
    seen = []

    def prepare(x, t, out, **kw):
        seen.append(kw)

    def linear(x, *, scratch, activation):
        api.prepare(x, activation, scratch, activate=activation is not None)
        return scratch

    api = SimpleNamespace(linear=linear, expert_block=None, prepare=prepare)
    a, b = object(), object()
    with p.direct(api, lambda _: True, lambda *args: None):
        assert api.linear(a, scratch=b, activation=None) is a
        assert api.linear(a, scratch=b, activation=a) is b
        assert seen == [dict(activate=True, mx=False)]
    assert api.linear is linear and api.prepare is prepare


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
