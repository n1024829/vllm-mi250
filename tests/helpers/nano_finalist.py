"""Triton interpreter parity for the C1 finalist geometry against the ordered control."""

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano import finalist_model as fm
from vllm_cdna2.models.mistral5_nano.ordered_attention import attend_rows
from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four

torch.manual_seed(226)
plan = fm.Plan("c1", 1, fm.WIDE)
q = torch.randn(1, 16, 256).bfloat16()
count = 32
rows = torch.zeros(1, count, 528, dtype=torch.uint8)
rows[:, :, :512] = torch.randint(0, 256, (1, count, 512), dtype=torch.uint8)
scales = torch.linspace(0.125, 0.5, count * 4).reshape(1, count, 4)
rows[:, :, 512:] = scales.contiguous().view(torch.uint8).reshape(1, count, 16)
live = torch.arange(count)[None, :] < 21
lut = torch.arange(256, dtype=torch.uint8).view(cpu.FP8).float()
selected = fm.sparse(plan, q, rows, live, lut)
control = attend_rows(q, rows, live, lut, mode="ordered")
assert torch.equal(selected.view(torch.int16), control.view(torch.int16))

ids = torch.arange(10, dtype=torch.int32).reshape(1, 10)
for op, repeat, n, tile, waves in (("w1", 10, 64, 32, 2), ("w2", 1, 64, 8, 2)):
    k = 64
    x = torch.randn(10 // repeat, k).bfloat16()
    w = torch.randint(0, 256, (512, n, k // 2), dtype=torch.uint8)
    s = torch.randint(120, 128, (512, n, k // 32), dtype=torch.uint8)
    out = torch.full((10, n), torch.nan, dtype=torch.bfloat16)
    control = torch.full_like(out, torch.nan)
    with __import__("unittest.mock").mock.patch.object(torch.Tensor, "is_cuda", True):
        _expert_four[(10, n // tile)](x, w, s, ids, out, k, n, repeat, tile, **plan.choice(op).options())
    _expert_four[(10, n // 16)](
        x, w, s, ids, control, k, n, repeat, 16, num_warps=1, num_stages=1, enable_fp_fusion=False
    )
    assert torch.isfinite(out).all()
    assert torch.equal(out.view(torch.int16), control.view(torch.int16))
