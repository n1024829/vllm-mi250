"""Exercise the diagnostic fixtures without ever selecting a device."""

import torch

from scripts import mi210_m210 as screen


def test_softmax_live_lengths_and_padding():
    for width in screen.WIDTHS:
        scores, live, rows, lengths = screen.fixture(torch, width, "cpu")
        assert lengths[-1] == width and torch.equal(live.sum(1), lengths)
        assert torch.isnan(scores.masked_select(~live[:, None, :])).all()
        assert not rows[0].any()
        masked = scores.masked_fill(~live[:, None, :], -torch.inf)
        probs = masked.softmax(-1)
        assert torch.isfinite(probs).all() and not probs.masked_select(~live[:, None, :]).any()
        torch.testing.assert_close(probs.sum(-1), torch.ones_like(scores[:, :, 0]))
        assert torch.equal(probs[:, 1, :], live.float() / lengths[:, None])
