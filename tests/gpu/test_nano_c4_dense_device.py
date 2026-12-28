"""Preserve rounding, column tails and row isolation at each Nano BF16 shape."""

import pytest


@pytest.mark.parametrize("strided", [False, True])
def test_decode_rows_match_independent_serial_calls(strided):
    import torch

    from scripts.nano_c4_dense import matrices, project
    from vllm_cdna2.models.mistral5_nano import ordered_mv

    rng = torch.Generator(device="cuda").manual_seed(162)

    def draw(n, k):
        return torch.randn((n, k), device="cuda", generator=rng).bfloat16()

    for m, k in sorted(set(matrices().values())):
        w = draw(m, k)
        x = draw(4, k + int(strided))[:, :k]
        assert x.is_contiguous() != strided
        original = torch.cat([ordered_mv.project(row, w) for row in x.split(1)])
        for step in (0, 1):
            if step:
                x[2].neg_()
            expected = torch.cat([ordered_mv.project(row, w) for row in x.split(1)])
            assert torch.isfinite(expected).all()
            for tiled in (False, True):
                actual, kernel = project(x, w, tiled=tiled)
                assert kernel.n_spills == 0
                assert actual.shape == (4, m) and actual.dtype == torch.bfloat16
                assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
                changed = (actual.view(torch.int16) != original.view(torch.int16)).any(1)
                assert changed.tolist() == [False, False, bool(step), False]
        with pytest.raises(ValueError):
            project(x[:3], w, tiled=True)
        with pytest.raises(ValueError):
            project(x.float(), w, tiled=False)
        with pytest.raises(ValueError):
            project(x, w.T.contiguous().T, tiled=True)
