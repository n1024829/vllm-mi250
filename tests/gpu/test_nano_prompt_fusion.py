"""Check both recurrent windows on the assigned MI210 with the original ordered tables."""


def test_prompt_fusion_words():
    import torch

    from vllm_cdna2.models.mistral5_nano.ordered_experiment import Tables
    from vllm_cdna2.models.mistral5_nano.ordered_fusion import conv_silu, gated_rms

    rng = torch.Generator(device="cuda").manual_seed(229)

    def inputs(*shape):
        return torch.randn(*shape, device="cuda", generator=rng).bfloat16()

    def exact(result, reference):
        assert result.dtype == reference.dtype == torch.bfloat16
        assert torch.isfinite(result).all()
        assert torch.equal(result.view(torch.int16), reference.view(torch.int16))

    taps = inputs(16896, 4)
    weight = inputs(24, 64)
    tables = Tables({"probe": weight}, convolution="vector")
    for widths in ((3, 3), (4, 3)):
        raw = inputs(sum(widths), 16896)
        raw[0, :4] = torch.tensor([-80, -1, 1, 80], device="cuda")
        saved = raw.clone()
        past = torch.zeros_like(raw[:3])
        for rows in raw.split(widths):
            ordinary, updated = tables._mix(past, rows, taps)
            history = torch.cat((past, rows))
            exact(conv_silu(history, taps), ordinary)
            exact(history[1:], updated)
            past = history[-3:]
            outputs = inputs(len(rows), 24, 64)
            outputs[0, 0].zero_()
            logits = inputs(len(rows), 1536)
            logits[0, :4] = torch.tensor([-0.0, 0.0, -8.0, 8.0], device="cuda")
            expected = tables._readout(list(outputs), logits, weight)
            exact(gated_rms(outputs, logits, tables.gate, weight), expected)
        exact(past, saved[-3:])
        exact(raw, saved)
