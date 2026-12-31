"""One-row ordered products on the four signed Nano projection shapes."""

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
