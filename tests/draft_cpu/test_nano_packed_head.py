"""Small CPU fixtures cover the lifecycle before the MI210 comparison."""

import pytest
import torch

from vllm_cdna2.models.mistral5_nano import packed_head as ph
from vllm_cdna2.models.mistral5_nano import vocab_head


@pytest.fixture
def head(monkeypatch):
    monkeypatch.setattr(ph, "ROWS", 384)
    monkeypatch.setattr(ph, "WIDTH", 16)
    monkeypatch.setattr(ph, "SLICE", 256)
    h = torch.nn.Module()
    h.register_buffer("weight", torch.arange(384 * 16).reshape(384, 16).bfloat16())
    return h


def test_reversible_nonpersistent_and_fallback(head):
    original = head.weight.clone()
    plan = ph.PackedHead(head)
    assert list(head.state_dict()) == ["weight"]
    assert torch.equal(original, head.weight)
    with pytest.raises(ValueError):
        ph.PackedHead(head)
    for x in (
        torch.ones(2, 16, dtype=torch.bfloat16),
        torch.ones(1, 16),
        torch.ones(17, dtype=torch.bfloat16)[1:].view(1, 16),
    ):
        assert torch.equal(plan.logits(head, x), vocab_head.logits(x, head, "off"))
    assert plan.fallbacks == 3 and plan.launches == plan.captures == 0
    buf = plan.checked(head)
    buf.view(torch.int16)[-1, -1, -1].bitwise_xor_(1)
    with pytest.raises(RuntimeError, match="differs"):
        ph.verify(head.weight, buf)
    with pytest.raises(RuntimeError, match="Stale"):
        plan.checked(head)


@pytest.mark.parametrize("change", ["weight", "replace", "delete"])
def test_stale(head, change):
    plan = ph.PackedHead(head)
    if change == "weight":
        head.weight.add_(1)
    elif change == "replace":
        setattr(head, ph.CACHE, plan.checked(head).clone())
    else:
        delattr(head, ph.CACHE)
    with pytest.raises(RuntimeError, match="Stale"):
        plan.checked(head)


def test_checks_before_allocation(monkeypatch, head):
    monkeypatch.setattr(vocab_head, "device_free_bytes", lambda w: w.nbytes)
    with pytest.raises(MemoryError):
        ph.PackedHead(head)
    assert not hasattr(head, ph.CACHE)
    head.weight = head.weight[:-1]
    with pytest.raises(ValueError):
        ph.PackedHead(head)
