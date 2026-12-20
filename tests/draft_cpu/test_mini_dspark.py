"""CPU tests for sampled Mini proposal storage and rejection recovery."""

from types import SimpleNamespace as NS

import pytest
import torch

from tests.helpers.mini_dspark_cpu import TargetCache, cpu_gumbel, verify_one
from vllm_cdna2.models.inkling2_mini.mini_kv_dspark import check_caches, layout


@pytest.mark.parametrize("arm", ["bf16", "int8"])
def test_storage_and_draft_isolation(arm):
    def owner(kind):
        dtype, shape = layout(arm)[kind]
        return NS(kv_cache=torch.empty((1, *shape), dtype=getattr(torch, dtype)))

    layers = []
    for i in range(24):
        kind, n = ("full" if i in (5, 11, 17, 23) else "local"), (3 if 6 <= i < 18 else 1)
        attn = owner(kind)
        attn.pass_caches, attn.is_local = [owner(kind) for _ in range(n - 1)], kind == "local"
        layers.append(NS(attn=attn, conv_states=[owner("conv") for _ in range(n)]))
    drafts = [NS(self_attn=NS(attn=owner("draft"))) for _ in range(3)]
    draft = NS(model=NS(layers=drafts))
    assert sum(check_caches(layers, draft, arm).values()) == 99
    for bad in (
        torch.empty(0),
        torch.zeros(1, 8, 64, 264, dtype=torch.int8),
        torch.empty(1, 8, 64, 256, dtype=torch.bfloat16),
    ):
        drafts[1].self_attn.attn.kv_cache = bad
        with pytest.raises(ValueError, match="draft"):
            check_caches(layers, draft, arm)


def test_quantise_per_vector():
    raw = torch.randn(1, 8, 65, 128, generator=torch.Generator().manual_seed(9)).bfloat16()
    raw[:, 0, 0] = 0
    raw[:, 1, 1] *= 100
    x = raw.float()
    step = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-6)
    expected = (x.sign() * torch.floor(x.abs() * step.reciprocal() + 0.5) * step).bfloat16()
    assert torch.equal(TargetCache.restored(raw), expected)


@pytest.mark.parametrize("token", [0, 1, 2])
def test_accept_recover_and_zero_residual(token):
    rng = torch.Generator().manual_seed(1)
    p = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    q = torch.eye(3, dtype=p.dtype)[token]
    for draft in (q, None):
        assert verify_one(p, draft, token, rng) == (2, token == 2)
    for logits in ([0.0, 0.1, 0.9], [0.6, 0.3, 0.1], [0.2, 0.4, 0.4]):
        p = torch.tensor(logits, dtype=torch.float64)
        q = torch.tensor([0.45, 0.1, 0.45], dtype=torch.float64)
        got, ok = verify_one(p, q, token, rng)
        assert (got == token) if ok else (p[got] > q[got])


def test_sample_cache_columns_and_reordering():
    vals = torch.full((4, 7, 6), torch.nan, dtype=torch.bfloat16)
    seeds = torch.tensor([111, 22, 13, 4])
    logits = torch.arange(24).reshape(4, 6).bfloat16()

    def draw(slots):
        return cpu_gumbel(
            logits[slots],
            slots,
            torch.ones(4),
            seeds,
            slots + 262144,
            apply_temperature=True,
            is_drafting=True,
            logits_cache=vals,
            logits_cache_col=5,
            logits_cache_row_mapping=None,
            bias=None,
            use_fp64=True,
        )

    first = draw(torch.tensor([3, 0]))
    assert vals[:, :5].isnan().all() and vals[:, 6].isnan().all() and vals[1:3].isnan().all()
    assert torch.equal(draw(torch.arange(4))[[3, 0]], first)
    assert torch.equal(vals[:, 5], logits)


def test_distinct_seeds_at_same_position():
    # Equal logits and positions expose CPU generators that drop high seed bits.
    n = 64
    slots = torch.arange(n)
    logits = torch.zeros((n, 16), dtype=torch.bfloat16)
    cache = torch.full((n, 7, 16), torch.nan, dtype=logits.dtype)

    def draw(seeds, position):
        return cpu_gumbel(
            logits,
            slots,
            torch.ones(n),
            seeds,
            torch.full((n,), position),
            apply_temperature=True,
            is_drafting=True,
            logits_cache=cache,
            logits_cache_col=0,
            logits_cache_row_mapping=None,
            bias=None,
            use_fp64=True,
        )

    seeds = slots + 181201
    first = draw(seeds, 262144)
    assert first.unique().numel() > 1
    assert torch.equal(first, draw(seeds, 262144))
    assert torch.equal(first.flip(0), draw(seeds.flip(0), 262144))
    assert not torch.equal(first, draw(seeds, 262145))
    assert draw(torch.full_like(seeds, 181201), 262144).unique().numel() == 1
