"""Reproduce the two cold requests and both sides of the short reduction boundary."""

from unittest.mock import patch

import pytest


@pytest.mark.parametrize("rows, width", [(6, 16), (7, 16), (1, 128)])
def test_probabilities(rows, width):
    import torch

    from scripts import nano_short_prob as trial
    from vllm_cdna2.models.mistral5_nano.ordered_attention import _mix
    from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax

    phase = "graph" if rows == 1 else "cold"
    gen = torch.Generator(device="cuda").manual_seed(219 + rows)
    score = torch.randn(rows, 16, width, device="cuda", generator=gen) * 2
    score[:, 1] = 12.0
    score[:, 2, :8] = torch.tensor([0.0, -86, -88, -100, -103, -104, -105, -1.0e30], device="cuda")
    score[:, 2, 8:] = -1.0e30
    score[:, 3, :2] = torch.tensor([3.0e38, -3.0e38], device="cuda")
    values = torch.randn(rows, width, 512, device="cuda", generator=gen)
    kernel = trial._softmax
    launches = []

    class Check:
        def __getitem__(self, grid):
            assert grid == (rows * 16,)

            def launch(*args, **opts):
                assert args[3] == width and opts == dict(trial.OPTS, allow_flush_denorm=False)
                compiled = kernel[grid](*args, **opts)
                assert compiled.n_spills == 0
                launches.append(width)
                return compiled

            return launch

    def unexpected(*args):
        pytest.fail("Unexpected fallback")

    cases = [[i] for i in (7, 8, 9, 69, 70, 127, 128)] if rows == 1 else [range(1, rows + 1)]
    for lengths in cases:
        counts = torch.tensor(list(lengths), dtype=torch.int32, device="cuda")
        live = torch.arange(width, device="cuda")[None, :] < counts[:, None]
        masked = score.masked_fill(~live[:, None, :], torch.nan)
        original = masked.view(torch.int32).clone()
        mask = live.clone()
        expected = vector_softmax(masked, live)
        assert torch.isfinite(expected).all()

        def mix(prob):
            out = torch.empty(rows, 16, 256, device="cuda", dtype=torch.bfloat16)
            _mix[(rows, 16)](prob, values, out, counts, width, **trial.OPTS)
            return out.view(torch.int16)

        with patch.object(trial, "_softmax", Check()):
            for _ in range(2):
                result = trial.probabilities(masked, live, phase=phase, reference=unexpected)
                assert torch.equal(result.view(torch.int32), expected.view(torch.int32))
                assert torch.equal(mix(result), mix(expected))
            for other in (None, "cold" if phase == "graph" else "graph"):
                assert trial.probabilities(masked, live, phase=other, reference=lambda x, _: x) is masked
        assert torch.equal(masked.view(torch.int32), original) and torch.equal(mask, live)
    assert launches == [width] * (2 * len(cases))
