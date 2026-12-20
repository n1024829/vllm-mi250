"""CPU-only controls for ordered Nano arithmetic and diagnostic separation."""

from pathlib import Path

import pytest
import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu


@pytest.fixture
def fp(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from vllm_cdna2.models.mistral5_nano import ordered_fp32

    return ordered_fp32


@pytest.mark.parametrize("width", [64, 768, 1536, 3072])
def test_ordered_rms(fp, width):
    # Exact integer squares keep the test independent of the host's SIMD width.
    x = (torch.arange(3 * width).view(3, width) % 13 - 6).float()
    w = torch.ones(width, dtype=cpu.BF)
    assert torch.equal(fp.rms_sum(x), x.square().sum(-1))
    assert torch.equal(fp.rms(x, w), cpu.rms(x, w))
    with pytest.raises(ValueError):
        fp.rms_sum(x[..., :-1])


def test_writer_rounding_and_scope(fp):
    params = {
        "z.writer.write_logit": torch.tensor([-4.65625, -19.375, -3.421875]),
        "z.writer.discount.retention_logit": torch.tensor([-5.3125, -5.75, -0.92578125]),
    }
    x = torch.full((2, 3, 3072), -0.023193359375, dtype=cpu.BF)
    u = torch.full((2, 3072), 1.109375, dtype=cpu.BF)
    ref = cpu.wide_write(x, u, params, "z", 0.1)
    old = cpu.wide_write, cpu.rms, cpu.gdp_step
    with pytest.raises(ValueError, match="retention"):
        with fp.ordered_block(params) as cache:
            assert torch.equal(cpu.wide_write(x, u, params, "z", 0.1), ref)
            assert torch.equal(fp.write(x, u.float(), cache["z"]), ref)
            cpu.wide_write(x, u, params, "z", 0.25)
    assert old == (cpu.wide_write, cpu.rms, cpu.gdp_step)
    gains = torch.tensor([[0.01882517896592617] * 3, [0.9004905223846436] * 3])
    assert fp.write(x, u, gains)[0, 0, 0] == -1.2218952178955078e-6
    gains[0, 0] = torch.nextafter(gains[0, 0], torch.tensor(torch.inf))
    assert fp.write(x, u, gains)[0, 0, 0] == -1.214444637298584e-6


def test_exact_state_and_immutability(fp):
    from vllm_cdna2.models.mistral5_nano.gdp_probe import fixture

    args = fixture()
    before = args[0].clone()
    y, memory = fp.recurrent(*args)
    assert memory.dtype == torch.float32 and y.dtype == cpu.BF
    assert memory[0, :2, 0].tolist() == [7609 / 8192, 2701 / 16384]
    assert torch.equal(memory, cpu.gdp_step(*args)[1]) and torch.equal(args[0], before)
    assert torch.isfinite(fp.normalize(torch.zeros_like(args[1]))).all()


def test_tree_is_diagnostic(fp):
    from vllm_cdna2.models.mistral5_nano.rounding_followup import tree

    x = torch.zeros(1, 128)
    x[0, :2] = torch.tensor([2.0**26, 1.0])
    x[0, 64] = -(2.0**26)
    assert tree(x, False).item() == 1.0
    assert tree(x, True).item() == 0.0
    with pytest.raises(ValueError):
        tree(x.double(), False)


def test_fp32_reciprocal_at_json_boundary(fp):
    from vllm_cdna2.models.mistral5_nano.rounding_followup import refined_rsqrt

    denominator = torch.tensor([1.6033049178076908e-05] * 32)
    ref = denominator.double().rsqrt().float()
    assert torch.equal(refined_rsqrt(denominator, "direct"), ref)
    with pytest.raises(ValueError):
        refined_rsqrt(denominator.double(), "direct")
