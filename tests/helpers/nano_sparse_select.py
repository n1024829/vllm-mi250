"""Feed identical exhaustive score tiles to the ordered and tiled selectors."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_cdna2.models.mistral5_nano import ops, sparse


def check_tiles(device):
    rng = torch.Generator().manual_seed(470)
    pages = sparse.Paged(torch.zeros(1, 16, 660, dtype=torch.uint8), False)
    pages.cache = SimpleNamespace(is_cuda=True)
    pages.index_mode = "tiled"
    # Interpreting a full sorting network per row is expensive. Exercise a
    # cutoff across tiles on CPU and the entire length sweep on the device.
    lengths = (4097,) if device == "cpu" else (2048, 2049, 4096, 4097, 8201)
    for maximum in lengths:
        ends = torch.tensor([maximum, maximum, 2047, 1, 0], dtype=torch.int32, device=device)
        scores = torch.randn(5, maximum, generator=rng)
        # Discrete ties and both zeros around the cutoff across all tiles.
        scores[1].fill_(-1)
        scores[1, :2047] = 1
        scores[1, min(4095, maximum - 1)] = -0.0
        scores[1, 4096:] = 0.0
        scores[2, :6] = torch.tensor([torch.finfo(torch.float32).min, -1e-30, -0.0, 0.0, 1e-30, 1e30])
        scores = scores.to(device)
        pos = torch.arange(maximum, dtype=torch.int32, device=device)
        scores.masked_fill_(pos[None] >= ends[:, None], -torch.inf)
        batch = sparse.Batch(None, ends.long() - 1, torch.zeros_like(ends), ends, maximum)
        calls = []

        def score(cache, q, weights, table, requests, bounds, out, start, page, mfma):
            assert not mfma
            calls.append(start)
            tile = scores[:, start : start + out.size(1)]
            out.fill_(-torch.inf)
            out[:, : tile.size(1)] = tile

        q = scores.new_zeros(5, 4, 128)
        with (
            patch.object(ops, "launch_index", score),
            patch.object(sparse, "merge", side_effect=AssertionError("stable sort fallback")),
        ):
            actual = pages.select(batch, q, q[:, :, 0])
        if maximum == sparse.TOP:
            assert not calls
            expected = torch.where(pos < ends[:, None], pos, -1)
        else:
            assert calls == list(range(0, maximum, sparse.TILE))
            _, expected = sparse.merge(scores, pos.expand_as(scores))
        assert torch.equal(actual, expected), maximum

    if device == "cpu":
        scores[0, 0] = torch.nan
        batch = sparse.Batch(None, batch.slots[:1], batch.requests[:1], ends[:1], maximum)
        scores = scores[:1]
        with patch.object(ops, "launch_index", score):
            try:
                pages.select(batch, q[:1], q[:1, :, 0])
            except RuntimeError as error:
                assert "Invalid Nano sparse score" in str(error)
            else:
                raise AssertionError("Invalid live score survived tile merge")


if __name__ == "__main__":
    check_tiles("cpu")
