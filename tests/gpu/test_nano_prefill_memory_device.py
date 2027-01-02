"""Check the fused convolution against each live history on one assigned MI210."""

import pytest

from scripts import nano_prefill_memory as study


@pytest.mark.parametrize("release", [True, False])
def test_long_nano_history(release):
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables

    rng = torch.Generator(device="cuda").manual_seed(72)

    def inputs(*shape):
        return torch.randn(*shape, device="cuda", generator=rng).bfloat16()

    taps = inputs(16896, 4)
    reference = Tables({"probe": taps}, convolution="vector")
    history = inputs(3, 16896)
    for n in (17, 128, 448, 511, 512, 384, 512, 504):
        # Make the first output of each 4K tail depend on all three carried rows.
        previous = history.clone()
        raw = inputs(n, 16896)
        expected = reference._mix(previous, raw, taps, release=release)
        actual = study._fused(history, raw, taps)
        for ref, out in zip(expected, actual, strict=True):
            assert out.dtype == ref.dtype == torch.bfloat16
            assert torch.isfinite(out).all()
            assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
        assert torch.equal(history.view(torch.int16), previous.view(torch.int16))
        assert torch.equal(actual[1][:2].view(torch.int16), previous[1:].view(torch.int16))
        history = actual[1][-3:].clone()
        assert torch.equal(history.view(torch.int16), raw[-3:].view(torch.int16))


@pytest.mark.parametrize("tail", [504, 384])
def test_installed_prefill_conv(monkeypatch, tail):
    import torch

    from vllm_cdna2.models.mistral5_nano import ordered_fusion
    from vllm_cdna2.models.mistral5_nano.candidate import Ordered
    from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables

    original = ordered_fusion._conv_silu
    launches = []

    class Observe:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                assert not torch.cuda.is_current_stream_capturing()
                assert kwargs == dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
                binary = original[grid](*args, **kwargs)
                assert binary.n_spills == binary.metadata.shared == 0
                launches.append(grid)
                return binary

            return launch

    monkeypatch.setattr(ordered_fusion, "_conv_silu", Observe())
    ordered = object.__new__(Ordered)
    ordered.convolution = "vector"
    rng = torch.Generator(device="cuda").manual_seed(516)

    def inputs(*shape):
        return torch.randn(*shape, device="cuda", generator=rng).bfloat16()

    taps = inputs(16896, 4)
    for enabled in (False, True, False):
        ordered.prefill_conv = enabled
        launches.clear()
        rng.manual_seed(516 + tail)
        history = inputs(3, 16896)
        widths = [512] * 7 + [tail]
        for n in [*widths, 1, 16, 17]:
            raw = inputs(n, 16896)
            previous = history.clone()
            expected = Tables._mix(ordered, previous, raw, taps, release=n > 16)
            actual = ordered._mix(history, raw, taps, release=n > 16)
            for ref, out in zip(expected, actual, strict=True):
                assert out.dtype == ref.dtype == torch.bfloat16 and torch.isfinite(out).all()
                assert torch.equal(out.view(torch.int16), ref.view(torch.int16))
            assert torch.equal(history.view(torch.int16), previous.view(torch.int16))
            history = actual[1][-3:].clone()
        assert launches == ([(132, n) for n in [*widths, 17]] if enabled else [])
