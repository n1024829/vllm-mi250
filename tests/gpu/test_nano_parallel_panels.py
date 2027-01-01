"""Ordered Nano panel products for target decode and depth-one verification."""

import pytest


@pytest.mark.parametrize(
    "n,k", [(4096, 3072), (3072, 4096), (12288, 3072), (3072, 12288), (256, 3072), (512, 3072)]
)
def test_parallel_panels(n, k):
    import torch

    if n <= 512:
        from scripts.nano_narrow_panels import launch
    else:
        from scripts.nano_parallel_panels import launch
    from vllm_cdna2.models.mistral5_nano.ordered_panel import project

    rng = torch.Generator(device="cuda").manual_seed(269)

    def bytes_(width, lo, hi):
        data = torch.randint(lo, hi, (n * width + 1,), device="cuda", dtype=torch.uint8, generator=rng)
        return data[1:].view(n, width)

    # Offset all operands by one word. The graph screen covers aligned banks.
    x = torch.randn(k + 1, device="cuda", generator=rng).bfloat16()[1:].view(1, k)
    w = bytes_(k, 0, 127)
    w |= bytes_(k, 0, 2) << 7
    codes = bytes_(k // 32, 121, 131)
    w[:5] = 128
    codes[:5] = 127
    for i, groups in enumerate(((0, 1, 2), (0, 10, 20))):
        for j, byte, code in zip(groups, (56, 56, 184), (151, 127, 151), strict=True):
            x[0, j * 32] = 1
            w[i, j * 32] = byte
            codes[i, j] = code
    w[2, 0], codes[2, 0] = 1, 10
    w[3, 0], codes[3, 0] = 126, 246
    original = [v.clone() for v in (x, w, codes)]
    for dtype, word in ((torch.float32, torch.int32), (torch.bfloat16, torch.int16)):
        expected = x.new_empty((1, n), dtype=dtype)
        project(x, w, codes, codes, expected, "trunc_signed")
        assert torch.isfinite(expected).all()
        assert expected[0, :5].float().tolist() == [0, 0, 2.0**-126, 448 * 2.0**119, 0]
        guard = torch.full((n + 2,), -1, device=x.device, dtype=word)
        out = guard[1:-1].view(1, n).view(dtype)
        for _ in range(2):
            first, final = launch(x, w, codes, out, mode="trunc_signed")
            assert first.n_spills == final.n_spills == 0
            assert torch.equal(out.view(word), expected.view(word))
            assert guard[0].item() == guard[-1].item() == -1
    for v, saved in zip((x, w, codes), original, strict=True):
        assert torch.equal(v.view(torch.uint8), saved.view(torch.uint8))
    with pytest.raises(ValueError):
        launch(x, w, codes, out, mode="lookup")
    with pytest.raises(ValueError):
        launch(x.repeat(2, 1), w, codes, out.repeat(2, 1), mode="trunc_signed")


@pytest.mark.parametrize("n", [256, 512])
def test_verification_panels(n):
    import torch

    from vllm_cdna2.models.mistral5 import mistral5_launch
    from vllm_cdna2.models.mistral5_nano import ordered_panel
    from vllm_cdna2.models.mistral5_nano import parallel_panels as panels

    k = 3072
    rng = torch.Generator(device="cuda").manual_seed(468)
    opts = dict(device="cuda", generator=rng)
    x = torch.randn(2, k, **opts).bfloat16()
    raw = torch.randint(0, 127, (n, k), dtype=torch.uint8, **opts)
    raw |= torch.randint(0, 2, raw.shape, dtype=torch.uint8, **opts) << 7
    codes = torch.randint(121, 131, (n, k // 32), dtype=torch.uint8, **opts)
    saved = raw.clone(), codes.clone()
    prepared = torch.empty_like(x)
    guard = torch.full((2 * n + 2,), -1, device=x.device, dtype=torch.int16)
    out = guard[1:-1].view(2, n).view(torch.bfloat16)
    parts = torch.empty((2, 10, n), dtype=torch.float32, device=x.device)

    def launch():
        mistral5_launch.prepare(x, x, prepared)
        panels._pair_partials[(n // 16, 10, 2)](prepared, raw, codes, parts, n, k, 8, 256, **panels.OPTIONS)
        first, final = panels.launch_verification(prepared, raw, codes, out, mode="trunc_signed")
        assert first.n_spills == final.n_spills == 0

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        launch()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        launch()
    for delta in (0, 1, -2):
        x[1].add_(delta)
        graph.replay()
        for row in range(2):
            values = x[row : row + 1]
            single = torch.empty_like(values)
            mistral5_launch.prepare(values, values, single)
            expected = torch.empty_like(out[:1])
            ordered_panel.project(single, raw, codes, codes, expected, "trunc_signed")
            assert torch.isfinite(expected).all()
            assert torch.equal(out[row].view(torch.int16), expected[0].view(torch.int16))
            assert torch.equal(prepared[row].view(torch.int16), single[0].view(torch.int16))
            partials = torch.empty_like(parts[row])
            panels._partials[(n // 16, 10)](single, raw, codes, partials, n, k, 8, 256, **panels.OPTIONS)
            assert torch.equal(parts[row].view(torch.int32), partials.view(torch.int32))
        assert guard[0].item() == guard[-1].item() == -1
    assert torch.equal(raw, saved[0]) and torch.equal(codes, saved[1])
    with pytest.raises(ValueError):
        panels.launch_verification(x[:1], raw, codes, out[:1], mode="trunc_signed")
    with pytest.raises(ValueError):
        panels.launch_verification(x, raw, codes, out, mode="lookup")
