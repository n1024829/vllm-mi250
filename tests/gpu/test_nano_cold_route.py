"""Ordered cold router checks on one MI210."""

from unittest.mock import patch


def test_cold_router_words():
    import torch

    from scripts import nano_cold_route as trial
    from vllm_cdna2.models.mistral5_nano import ordered_router_fused as fused
    from vllm_cdna2.models.mistral5_nano.ordered_router import ordered_route

    original = fused._route
    launches = []

    class Check:
        def __getitem__(self, grid):
            assert grid == (1,)

            def run(*args, **kwargs):
                kernel = original[grid](*args, **kwargs)
                assert kernel.n_spills == 0
                launches.append(grid)
                return kernel

            return run

    rng = torch.Generator(device="cuda").manual_seed(224)
    tied = torch.zeros(1, 512, device="cuda")
    logits = torch.randn(13, 512, device="cuda", generator=rng) * 4
    logits[:, :8] = torch.tensor([-105.0, -90.0, -40.0, -1.0, 1.0, 40.0, 90.0, 105.0], device="cuda")
    bias = torch.randn(512, device="cuda", generator=rng) * 0.125
    offset = torch.zeros_like(bias)
    offset[490:] = 1.0
    cases = [(tied, torch.zeros_like(bias)), (tied, offset), *((row, bias) for row in logits.split(1))]
    with patch.object(fused, "_route", Check()):
        for i, (scores, correction) in enumerate(cases):
            expected, order = ordered_route(scores, correction, vector_exp=True)
            gains, ids = trial._launch(scores, correction)
            assert torch.isfinite(gains).all() and torch.equal(
                gains.view(torch.int32), expected.view(torch.int32)
            )
            assert torch.equal(ids, order)
            if i < 2:
                start = 490 * i
                assert ids.tolist() == [list(range(start, start + 10))]
    assert len(launches) == len(cases)
