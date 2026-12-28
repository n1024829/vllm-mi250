"""Short rows and unaligned inputs must respect the original eight-lane tree."""

import pytest


@pytest.mark.parametrize("width", [3072, 4608, 9216])
@pytest.mark.parametrize("rows,offset", [(17, 1), (504, 0), (512, 0)])
def test_ordered_qkv_bits(width, rows, offset):
    import torch
    import triton

    from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv_qkv, ordered_mv_tiled, project

    generator = torch.Generator(device="cuda").manual_seed(156)

    def draw(n):
        values = torch.randn(n * 3072 + offset, device="cuda", generator=generator)
        return values.bfloat16()[offset:].view(n, 3072)

    x, w = draw(rows), draw(width)
    ref = torch.empty((rows, width), dtype=torch.float32, device="cuda")
    actual = torch.empty_like(ref)
    args = (x.view(torch.uint16), w.view(torch.uint16))
    grid = (triton.cdiv(width, 8), triton.cdiv(rows, 16))
    ordered_mv_tiled[grid](
        *args, ref, width, rows, 3072, 16, num_warps=1, num_stages=1, enable_fp_fusion=False
    )
    grid = (triton.cdiv(width, 16), triton.cdiv(rows, 16))
    kernel = ordered_mv_qkv[grid](
        *args, actual, width, rows, 3072, 16, num_warps=4, num_stages=2, enable_fp_fusion=False
    )
    assert kernel.n_spills == 0
    assert torch.isfinite(ref).all()
    assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))
    result = project(x, w, tile_tokens=16, qkv=True)
    assert torch.equal(result.view(torch.int16), ref.bfloat16().view(torch.int16))


def test_ordered_qkv_reject_wrong_shapes():
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_mv import project

    def matrix(rows, k):
        return torch.zeros((rows, k), device="cuda", dtype=torch.bfloat16)

    for n, m, k, tile in [
        (16, 3072, 3072, 16),
        (17, 3072, 1536, 16),
        (17, 128, 3072, 16),
        (17, 3072, 3072, 8),
    ]:
        with pytest.raises(ValueError, match="QKV prefill shape"):
            project(matrix(n, k), matrix(m, k), tile_tokens=tile, qkv=True)
