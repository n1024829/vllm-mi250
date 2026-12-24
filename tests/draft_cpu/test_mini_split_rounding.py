"""A one-coordinate example of Mini score scaling before a BF16 value dot."""

import torch


def test_split_maxima_alone_can_change_a_gated_bf16_word():
    # Decision 2 has 129 visible keys. Use three 64-key tiles with a
    # one-key tail, zero QK, and exactly representable relative biases.
    scores = torch.full((129,), -0.5)
    scores[:64] = 0
    values = torch.ones_like(scores)
    values[:64] = -1

    def gated(independent, round_probs):
        numerator = denominator = 0.0
        maximum = scores.max()
        for s, v in zip(scores.split(64), values.split(64), strict=True):
            # The first tile contains the global maximum, so the unsplit
            # running maximum never changes. Split programs use local maxima.
            base = s.max() if independent else maximum
            weights = torch.exp(s - base)
            scale = torch.exp(base - maximum)
            denominator += weights.sum() * scale
            if round_probs:
                weights = weights.bfloat16().float()
            numerator += torch.dot(weights, v) * scale
        # Zero gate logits multiply by 1/2. A zero sink adds exp(0) to mass.
        return 0.5 * numerator / (denominator + 1)

    torch.testing.assert_close(gated(True, False), gated(False, False))
    assert gated(True, True).bfloat16().item() == -0.11767578125
    assert gated(False, True).bfloat16().item() == -0.1181640625
