"""Use independent running sums on BF16-representable inputs to test the Triton interpreter."""

import numpy as np
import torch

from scripts import nano_router_fold as fold
from vllm_cdna2.models.mistral5_nano.ordered_router import ordered_route

router = fold.router
rng = torch.Generator().manual_seed(281)
x = torch.randn(3072, generator=rng).bfloat16().float()
w = torch.randn(16, 3072, generator=rng).bfloat16().float()
w[:3] = 0
for row, indices in enumerate(((0, 1, 2), (0, 320, 640), (2559, 2560, 2816))):
    x[list(indices)] = 1
    w[row, list(indices)] = torch.tensor([2**24, 1, -(2**24)], dtype=torch.float32)
parts = torch.full((10, 512), torch.nan)
fold._parts[(1, 10)](x, w, parts, **fold.OPTIONS)
groups = np.split((w * x).numpy(), [320 * i for i in range(1, 9)] + [2816], axis=1)
reference = np.stack([np.cumsum(g, axis=1, dtype=np.float32)[:, -1] for g in groups])
np.testing.assert_array_equal(parts[:, :16].numpy().view("i4"), reference.view("i4"))
assert parts[:, 16:].isnan().all()
assert (np.cumsum(reference, axis=0)[-1, :3] == 0).all()


def check(sums, bias):
    logits = torch.empty(1, 512)
    gains = torch.empty(1, 10)
    ids = torch.empty(1, 10, dtype=torch.int32)
    expected = torch.from_numpy(np.cumsum(sums.numpy(), axis=0)[-1:]).contiguous()
    ref, chosen = ordered_route(expected, bias, vector_exp=True)
    for audit in (logits, None):
        gains.fill_(torch.nan)
        ids.fill_(-1)
        fold._finish[(1,)](
            sums, bias, gains, ids, audit, router._HIGH, router._LOW, router._POLY, **fold.OPTIONS
        )
        if audit is not None:
            assert torch.equal(logits.view(torch.int32), expected.view(torch.int32))
        assert torch.equal(gains.view(torch.int32), ref.view(torch.int32))
        assert torch.equal(ids, chosen)


check(parts[:, :16].repeat(1, 32), torch.zeros(512))
check(torch.zeros_like(parts), torch.zeros(512))
cutoff = torch.zeros(512)
cutoff[:9] = 0.1
cutoff[10] = torch.finfo(torch.float32).eps
check(torch.zeros_like(parts), cutoff)
check(torch.randn(10, 512, generator=rng), torch.randn(512, generator=rng) * 0.05)
