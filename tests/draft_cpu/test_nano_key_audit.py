import pytest
import torch

from scripts import nano_key_audit as audit


def test_repeated_tie():
    x, w = audit.stress_operands()
    assert x.shape == (17, 3072) and w.shape == (9216, 3072)
    acc = torch.zeros(12, 8)
    for v in w[:12].float().view(12, -1, 8).unbind(1):
        acc += v
    a, b = acc.chunk(2, dim=1)
    c, d = (a + b).chunk(2, dim=1)
    ordered = (c + d).sum(1).bfloat16()
    exact = w[:12].double().sum(1).bfloat16()
    assert (ordered[::2] != exact[::2]).all()
    audit.equal(ordered[1::2], exact[1::2])
    with pytest.raises(ValueError, match="Missed"):
        audit.equal(ordered, exact)


@pytest.mark.parametrize("tail", [504, 384])
def test_exposure(tail):
    keys = set(range(32))
    calls = [(key, n, 1, 0) for key in keys for n in [512] * 7 + [tail]]
    assert audit.check_calls(calls, keys, tail, "audit")["flags"] == 256
    for bad in (calls[:-1], calls[:-1] + calls[:1], [(k, n, 0, 0) for k, n, _, _ in calls]):
        with pytest.raises(ValueError):
            audit.check_calls(bad, keys, tail, "wide")
    assert audit.schedule(True)[1:4] == audit.schedule(False)[4:7] == ("wide",) * 3
