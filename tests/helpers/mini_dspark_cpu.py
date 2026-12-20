import torch
from transformers.cache_utils import DynamicCache


def cpu_gumbel(
    logits,
    idx,
    temperature,
    seeds,
    pos,
    *,
    apply_temperature,
    is_drafting,
    logits_cache,
    logits_cache_col,
    logits_cache_row_mapping,
    bias,
    use_fp64,
):
    # Test the pre-temperature buffer, including non-contiguous request maps.
    assert is_drafting and apply_temperature and bias is None and logits_cache_row_mapping is None
    assert logits.dtype == logits_cache.dtype == torch.bfloat16 and logits.isfinite().all()
    assert (temperature[idx] == 1).all() and len(idx.unique()) == len(idx)
    col = int(logits_cache_col)
    logits_cache[idx, col] = logits
    ids = []
    for row, seed, offset in zip(logits, seeds[idx], pos, strict=True):
        # CPU draws here can ignore the upper 32 bits of manual_seed. Mix
        # both inputs into the low word, independently of batch order.
        # The odd multiplier preserves distinct 32-bit seeds at fixed pos.
        key = ((int(seed) * 0x9E3779B1) ^ int(offset)) & 0xFFFFFFFF
        rng = torch.Generator().manual_seed(key)
        noise = torch.empty_like(row, dtype=torch.float64).exponential_(generator=rng)
        ids.append((row.double() - noise.log()).argmax())
    return torch.stack(ids)


def verify_one(p, q, token, rng):
    """Standard rejection at T=1. q=None denotes a deterministic proposal."""
    if q is None:
        q = torch.zeros_like(p)
        q[token] = 1
    assert q[token] > 0
    accepted = torch.minimum(p, q)
    residual = (p - q).clamp_min(0)
    overlap = accepted.sum()
    # Check the whole output distribution, not just the proposed ID.
    torch.testing.assert_close(overlap + residual.sum(), p.new_tensor(1.0), atol=1e-11, rtol=0)
    if residual.sum() > 0:
        torch.testing.assert_close(
            accepted + (1 - overlap) * residual / residual.sum(), p, atol=1e-11, rtol=0
        )
    if torch.rand((), generator=rng, dtype=torch.float64) * q[token] < p[token]:
        return token, True
    return int(torch.multinomial(residual, 1, generator=rng)), False


class TargetCache(DynamicCache):
    """Quantise each new K and V once, storing the dequantised BF16 values for HF."""

    def __init__(self, config, mixed):
        super().__init__(config=config)
        self.mixed = mixed
        self.writes = []

    @staticmethod
    def restored(x):
        assert x.dtype == torch.bfloat16 and x.shape[1] == 8 and x.shape[-1] == 128
        scale = (x.float().abs().amax(-1, keepdim=True) / 127).clamp_min(1e-6)
        y = x.float() * scale.reciprocal()
        codes = torch.where(y < 0, y - 0.5, y + 0.5).clamp(-127, 127).to(torch.int8)
        return (codes.float() * scale).bfloat16()

    def update(self, k, v, layer_idx, *args, **kwargs):
        if not self.is_sliding[layer_idx]:
            self.writes.append(layer_idx)
            if self.mixed:
                k, v = self.restored(k), self.restored(v)
        return super().update(k, v, layer_idx, *args, **kwargs)
