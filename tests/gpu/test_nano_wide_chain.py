"""Ordered Nano read and immediate write-read checks on synthetic device inputs."""

import pytest


@pytest.mark.parametrize("rows", [1, 4])
@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize("fp32", [False, True])
def test_nano_wide_chain(rows, expanded, fp32):
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_device import rms
    from vllm_cdna2.models.mistral5_nano.ordered_fp32 import write
    from vllm_cdna2.models.mistral5_nano.ordered_wide import wide

    generator = torch.Generator(device="cuda").manual_seed(243)

    def draw(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    streams = draw(rows, 1 if expanded else 3, 3072).bfloat16().expand(rows, 3, 3072)
    source = streams.clone()
    gain = draw(3).sigmoid().bfloat16()
    weight = draw(3072).bfloat16()
    writer = draw(2, 3).sigmoid()
    update = draw(rows, 3072)
    if not fp32:
        update = update.bfloat16()

    def read(x):
        a, b, c = (x.float() * gain.float()[:, None]).unbind(-2)
        return rms((a + b + c).bfloat16(), weight)

    def bits(x):
        return x.contiguous().view(torch.int16)

    expected = write(streams, update, writer)
    updated, y = wide(streams, gain, weight, update=update, writer=writer)
    assert torch.equal(bits(expected), bits(updated))
    assert torch.equal(bits(read(expected)), bits(y))
    unchanged, y = wide(streams, gain, weight)
    assert unchanged is None
    assert torch.equal(bits(read(streams)), bits(y))
    assert torch.equal(bits(source), bits(streams))
