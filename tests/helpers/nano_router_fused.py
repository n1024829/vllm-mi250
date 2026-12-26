"""Interpreter parity of the fused router kernel against ordered_route."""

import torch

from vllm_cdna2.models.mistral5_nano import ordered_router_fused as fused
from vllm_cdna2.models.mistral5_nano.ordered_router import ordered_route


def bits(t):
    return t.contiguous().view(torch.int32)


def check(logits, bias):
    reference_gains, reference_ids = ordered_route(logits, bias, vector_exp=True)
    gains = torch.empty((1, 10), dtype=torch.float32)
    ids = torch.empty((1, 10), dtype=torch.int32)
    fused._route[(1,)](logits, bias, gains, ids, fused._HIGH, fused._LOW, fused._POLY, **fused.OPTIONS)
    assert torch.equal(bits(gains), bits(reference_gains)), (gains, reference_gains)
    assert torch.equal(ids, reference_ids), (ids, reference_ids)


gen = torch.Generator().manual_seed(2581)
bias = torch.randn(512, generator=gen) * 0.05
check(torch.randn((1, 512), generator=gen) * 4, bias)
check(torch.zeros(1, 512), torch.zeros(512))
check(torch.tensor([[100.0] * 5 + [-100.0] * 507]), torch.zeros(512))
extreme = torch.linspace(-120, 120, 512, dtype=torch.float32)[None]
check(extreme, torch.zeros(512))
# Near ties and all ties in ranking but distinct gains.
near = torch.linspace(-1.0e-5, 1.0e-5, 512)[None]
near_bias = torch.zeros(512)
check(near, near_bias)
check(torch.full((1, 512), -0.0), torch.zeros(512))
# Subnormal and tiny logits.
tiny = torch.full((1, 512), 1.0e-40, dtype=torch.float32)
tiny[0, 3] = -1.0e-40
tiny[0, 100] = 1.0e-38
check(tiny, torch.zeros(512))
# Tie broken by lowest index with bias bringing several scores together.
tie_logits = torch.zeros(1, 512)
tie_logits[0, 7] = 10.0
tie_logits[0, 2] = 10.0
tie_bias = torch.zeros(512)
tie_bias[2] = 0.0
check(tie_logits, tie_bias)
# One-ULP near ties around zero and one half.
near_tie = torch.zeros(1, 512)
near_tie[0, 4] = torch.nextafter(torch.tensor(0.0), torch.tensor(1.0))
near_tie[0, 9] = torch.nextafter(torch.tensor(0.0), torch.tensor(-1.0))
near_tie[0, 20] = torch.nextafter(torch.nextafter(torch.tensor(0.0), torch.tensor(1.0)), torch.tensor(1.0))
check(near_tie, torch.zeros(512))
# Saturated scores with a large positive and negative bias.
sat = torch.zeros(1, 512)
sat[0, 0] = -1000.0
sat[0, 1] = 1000.0
sat_bias = torch.zeros(512)
sat_bias[2] = 2.0
sat_bias[3] = 2.0
check(sat, sat_bias)
