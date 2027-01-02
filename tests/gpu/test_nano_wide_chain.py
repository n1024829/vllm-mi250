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


@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize("fp32", [False, True])
def test_verification_residual_replay(expanded, fp32):
    """Check each verification row against a separate ordered write and read."""
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_device import rms
    from vllm_cdna2.models.mistral5_nano.ordered_fp32 import write
    from vllm_cdna2.models.mistral5_nano.ordered_wide import wide

    generator = torch.Generator(device="cuda").manual_seed(468)

    def draw(*shape):
        return torch.randn(*shape, generator=generator, device="cuda")

    source = draw(2, 1 if expanded else 3, 3072).bfloat16()
    streams = source.expand(2, 3, 3072)
    gain = draw(3).sigmoid().bfloat16()
    weight = draw(3072).bfloat16()
    writer = draw(2, 3).sigmoid()
    update = draw(2, 3072).to(torch.float32 if fp32 else torch.bfloat16)

    def launch():
        _, initial = wide(streams, gain, weight)
        committed, result = wide(streams, gain, weight, update=update, writer=writer)
        return initial, committed, result

    def read(x):
        a, b, c = (x.float() * gain.float()[:, None]).unbind(-2)
        return rms((a + b + c).bfloat16(), weight)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = launch()
    for delta in (0, 1, -2):
        source[1].add_(delta)
        update[1].sub_(delta)
        original = source.clone(), update.clone()
        graph.replay()
        for row in range(2):
            x = streams[row : row + 1]
            y = write(x, update[row : row + 1], writer)
            for actual, expected in zip(outputs, (read(x), y, read(y)), strict=True):
                assert torch.isfinite(expected).all()
                assert torch.equal(actual[row].view(torch.int16), expected[0].view(torch.int16))
        assert torch.equal(original[0], source) and torch.equal(original[1], update)
