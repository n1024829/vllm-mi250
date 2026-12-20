"""CPU arithmetic and graph replay controls. No GPU allocation."""

import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano import stable, weights
from vllm_cdna2.models.mistral5_nano.nano_profile import check_graph


def test_recurrent_memory_order_and_snapshot():
    gen = torch.Generator().manual_seed(79)

    def draw(*shape):
        return torch.randn(*shape, generator=gen)

    state = draw(2, 64, 128)
    x = state.clone()
    q, k, v = [t.to(cpu.BF) for t in (draw(2, 128), draw(2, 3, 128), draw(2, 3, 64))]
    beta, decay, a_log, bias = draw(2, 3), draw(2), draw(2), draw(2)
    ref, memory = cpu.gdp_step(x, q, k, v, beta.sigmoid(), cpu.decay_logits(a_log, decay, bias, None))
    y, result = stable.recurrent(state, q, k, v, beta, decay, a_log, bias)
    torch.testing.assert_close(result, memory, rtol=2e-5, atol=1e-6)
    torch.testing.assert_close(y, ref, rtol=0.01, atol=1e-4)
    assert state.equal(x) and result.dtype == torch.float32 and y.dtype == cpu.BF
    assert result.equal(stable.recurrent(x, q, k, v, beta, decay, a_log, bias)[1])


def test_stable_requires_one_cpu_row():
    bank = weights.Bank("cpu", 0, 1, False)
    bank.stable_cpu = True
    bank.values = {"x.weight": torch.ones(4, 8, dtype=cpu.BF)}
    with pytest.raises(ValueError):
        bank.linear(torch.ones(1, 8, dtype=cpu.BF), "x")
    bank.precise_bf16 = True
    with pytest.raises(ValueError):
        bank.linear(torch.ones(2, 8, dtype=cpu.BF), "x")
    assert bank.linear(torch.ones(1, 8, dtype=cpu.BF), "x").tolist() == [[8] * 4]


def test_graph_requires_bitwise_fresh_outputs():
    inputs = [torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.0])]
    check_graph(lambda x: x, inputs, inputs)
    with pytest.raises(ValueError, match="changed"):
        check_graph(lambda x: inputs[0], inputs, inputs)
    with pytest.raises(ValueError, match="changed"):
        check_graph(lambda x: -x if x[0] == 0 else x, inputs, inputs)
    with pytest.raises(ValueError, match="distinct"):
        check_graph(lambda x: x, inputs, [inputs[0]] * 2)
