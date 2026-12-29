import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_flash.router_graph import check, select, verify


def test_logit_bias_only_changes_order():
    logits, bias = torch.zeros(1, 512), torch.zeros(512)
    logits[0, 511] = 4
    bias[15] = 1
    moe = dict(router_bias_space="logit", num_experts=512, num_experts_per_tok=10, routed_scale=3.16)
    expected, ordered = cpu.route(logits, bias, moe)
    gains, ids = select(logits, bias)
    assert ids.tolist() == [[511, 15, *range(8)]]
    assert check(gains, ids, expected, ordered) == 0
    with pytest.raises(ValueError):
        check(gains, ids.flip(1), expected, ordered)
    with pytest.raises(AssertionError):
        check(gains + 0.001, ids, expected, ordered)


def test_dispatch_and_restore_checks():
    class Fake:
        def __init__(self, outputs):
            self.outputs = iter(outputs)

        def dispatch(self, *args):
            return torch.tensor([next(self.outputs)]), gains, ids

    gains, ids = select(torch.zeros(1, 512), torch.zeros(512))
    rows = [(None, None, None, None, gains, ids)] * 2
    with pytest.raises(ValueError, match="dispatch"):
        verify([Fake([1]), Fake([2])], rows)
    with pytest.raises(ValueError, match="Stale"):
        verify([Fake([1, 2]), Fake([1, 2])], rows)
