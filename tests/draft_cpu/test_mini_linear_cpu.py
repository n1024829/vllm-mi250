"""Exercise real shapes through the harness recorder, with exact dyadic dots."""

import pytest
import torch

from tests.helpers.mini_sensitivity import FIXTURES
from tests.helpers.prefetch_avx import choose, fit
from tests.helpers.verifier_harness import Graph, Kernel, capture, cdiv
from vllm_cdna2.io import read
from vllm_cdna2.models.inkling2_mini.linear_timing import shapes


def test_projection_selection():
    high = dict(multiplicity=4, ratios={"reuse": [1.2] * 4})
    low = dict(multiplicity=2, ratios={"reuse": [1.2, 0.9] * 2})
    assert fit([high, low]) == 4 and fit([low]) is None
    policy = {"nv/w2_weight": 4}
    assert choose(policy, "w2_weight", torch.arange(16).repeat(4), True)
    assert not choose(policy, "w2_weight", torch.arange(64), True)
    assert not choose(policy, "w2_weight", torch.arange(8).repeat(4), True)
    assert not choose(policy, "w2_weight", torch.arange(16).repeat(4), False)


@pytest.mark.parametrize("width", (8, 16))
def test_split_sums_and_weight_mutation(width):
    table = read(FIXTURES)["shortlist"]["linear"]
    rng = torch.Generator().manual_seed(20261216)
    for s, n, k, fp in shapes():
        key = f"{width}/{s}/{n}/{k}"
        if key not in table:
            assert (n, k) == (4608, 64)
            continue
        bn, warps, split = table[key]

        def values(rows):
            return torch.randint(-2, 3, (s or 1, rows, k), generator=rng).bfloat16()

        x, w = values(width), values(n)
        original = w.clone()
        out = torch.empty(s or 1, width, n, dtype=torch.float32 if fp else torch.bfloat16)
        partial = torch.empty(cdiv(k, 1024), *out.shape)
        graph = Graph()

        def launch(grid):
            assert grid == (cdiv(n, bn), s or 1) and warps in (1, 2)
            if split:
                for j in range(len(partial)):
                    part = slice(1024 * j, 1024 * (j + 1))
                    partial[j].copy_(x[..., part].float() @ w[..., part].float().mT)
                out.copy_(partial.sum(0))
            else:
                out.copy_(x.float() @ w.float().mT)

        with capture(graph):
            Kernel(launch)[cdiv(n, bn), s or 1]()
        for weight in (original, -original, original):
            w.copy_(weight)
            out.fill_(float("nan"))
            partial.fill_(float("nan"))
            graph.replay()
            ref = (x.double() @ w.double().mT).to(out.dtype)
            assert torch.equal(out.view(torch.uint8), ref.view(torch.uint8))
            if split:
                assert torch.isfinite(partial).all()
