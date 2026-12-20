"""Run Mini's actual vLLM Gumbel, BF16 logit cache and standard rejection kernels."""

import pytest


@pytest.mark.parametrize("case", ["equal", "disjoint", "overlap", "near"])
def test_probability_law(gfx90a, case):
    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample
    from vllm.v1.worker.gpu.spec_decode.draft_logits import DraftLogitsCache
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    torch, _ = gfx90a
    # One 65,536-seed sample per case. At worst p=0.5, 0.012 is over six
    # standard errors. Check the much rarer near-unity rejections separately.
    n, steps, device = 65536, 7, "cuda"
    neg = float("-inf")
    q, p = {
        "equal": ([0.0, 1.0, -1.0], [0.0, 1.0, -1.0]),
        "disjoint": ([0.0, neg, neg], [neg, 0.0, 1.0]),
        "overlap": ([1.0, 0.0, -1.0], [-1.0, 0.0, 1.0]),
        "near": ([1.0, 1.0, 1.0], [1.0078125, 0.99609375, 1.0]),
    }[case]
    q = torch.tensor(q, device=device, dtype=torch.bfloat16)
    p = torch.tensor(p, device=device)
    cache = DraftLogitsCache(n, steps, 3, dtype=q.dtype, fill=float("nan"), device=device)
    slots = torch.arange(n - 1, -1, -1, dtype=torch.int32, device=device)
    temp = torch.ones(n, device=device)
    seeds = torch.arange(190001, 190001 + n, dtype=torch.int64, device=device)
    pos = torch.arange(97, 97 + steps + 1, device=device).repeat(n, 1)
    proposals = torch.zeros_like(pos)
    for i in range(steps):
        proposals[:, i + 1] = gumbel_sample(
            q.repeat(n, 1),
            slots,
            temp,
            seeds,
            pos[:, i],
            apply_temperature=True,
            is_drafting=True,
            logits_cache=cache.values,
            logits_cache_col=torch.tensor(i, device=device, dtype=torch.int32),
        )
    assert torch.equal(cache.values, q.expand_as(cache.values))
    sampled, lengths = rejection_sample(
        p.repeat(n * (steps + 1), 1),
        cache,
        proposals.flatten(),
        torch.arange(n + 1, dtype=torch.int32, device=device) * (steps + 1),
        pos.flatten(),
        slots,
        slots.repeat_interleave(steps + 1),
        torch.arange(steps + 1, dtype=torch.int32, device=device).repeat(n),
        temp,
        seeds,
        steps,
    )
    assert ((lengths >= 1) & (lengths <= steps + 1)).all()

    def check_frequencies(ids, expected):
        assert ((ids >= 0) & (ids < 3)).all()
        freq = torch.bincount(ids, minlength=3).double() / n
        torch.testing.assert_close(freq, expected, atol=0.012, rtol=0)
        assert (freq[expected == 0] == 0).all()

    target, draft = p.double().softmax(0), q.double().softmax(0)
    check_frequencies(proposals[:, 1], draft)
    check_frequencies(sampled[:, 0], target)
    rejected = lengths == 1
    expected = (target - draft).clamp_min(0).sum().item()
    assert abs(rejected.double().mean().item() - expected) < (0.001 if case == "near" else 0.012)
    if case == "equal":
        assert (lengths == 8).all() and torch.equal(sampled[:, :7], proposals[:, 1:])
        check_frequencies(sampled[:, 7], target)
    else:
        assert rejected.any()
        # A recovery may draw only from the positive part of p - q.
        assert ((target - draft)[sampled[rejected, 0]] > 0).all()
        if case == "disjoint":
            assert rejected.all()
