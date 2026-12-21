"""Check actual Triton probabilities and the ordered value mix in the CPU interpreter."""

from types import SimpleNamespace
from unittest.mock import patch

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano import ordered_sigmoid as ordered
from vllm_cdna2.models.mistral5_nano.candidate import gather
from vllm_cdna2.models.mistral5_nano.ordered_attention import _mix, attend_rows
from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS

torch.manual_seed(210)


def check_mix(prob, expected, counts):
    # Exercise head zero at the full strides. Its first and last eight
    # outputs use two sums for short sequences, one sum above 256.
    n, _, width = prob.shape
    rows = torch.zeros(n, width, 512)
    values = rows[:, :, 256:]
    # Signed unit values keep products exact without hardware FMA.
    values.random_(-1, 2)
    y = torch.empty(n, 16, 256, dtype=torch.bfloat16)
    _mix[(n, 1)](prob, rows, y, counts, width, **OPTS)
    acc = torch.zeros(n, 256)
    other = torch.zeros_like(acc)
    edge = (torch.arange(256) % 248) < 8
    for j in range(width):
        term = expected[:, 0, j, None] * values[:, j]
        paired = ((counts <= 256) & (j < counts // 8 * 8) & (j % 2 == 1))[:, None] & edge
        other += torch.where(paired, term, 0.0)
        acc += torch.where(paired, 0.0, term)
    # The interpreter truncates BF16 stores. Device checks must use normal rounding.
    truncated = ((acc + other).view(torch.int32) & -65536).view(torch.float32)
    assert torch.equal(y[:, 0].float(), truncated)


def check_rows(width, lengths):
    counts = torch.tensor(lengths, dtype=torch.int32)
    live = torch.arange(width)[None, :] < counts[:, None]
    gen = torch.Generator().manual_seed(210 + width)
    score = torch.randn(len(counts), 16, width, generator=gen) * 2
    score[:, 1] = 12.0
    score[:, 2, :8] = torch.tensor([0.0, -86.0, -88.0, -100.0, -103.0, -104.0, -105.0, -1e30])
    score[:, 2, 8:] = -1e30
    score[:, 3, :2] = torch.tensor([3e38, -3e38])
    score.masked_fill_(~live[:, None, :], torch.nan)
    control = ordered.vector_softmax(score, live)
    if width == 16:
        # Seven live keys. Summing e,f,g before the a..d prefix gives 1028673675.
        assert control[1, 0, 0].view(torch.int32).item() == 1028673674
    before = ordered.softmax_dispatches
    with patch.object(ordered, "_use_fused_softmax", return_value=True):
        prob = ordered.vector_softmax(score, live)
    assert ordered.softmax_dispatches == before + 1
    assert torch.equal(prob.view(torch.int32), control.view(torch.int32))
    assert not prob.masked_select(~live[:, None, :]).any()
    if width == 2048:
        check_mix(prob, control, counts)


def check_padding():
    pages = SimpleNamespace(p=16, kv=torch.full((2, 16, 528), 255, dtype=torch.uint8))
    pages.kv[1] = cpu.fp8_rows(torch.randn(16, 512))
    batch = SimpleNamespace(
        requests=torch.tensor([-1, 0]), ends=torch.tensor([0, 9]), maximum=9, table=torch.tensor([[1]])
    )
    ids = torch.full((2, 16), -1)
    ids[1, :9] = torch.arange(9)
    rows, live = gather(pages, batch, ids, 0, 16)
    lut = torch.arange(256, dtype=torch.uint8).view(cpu.FP8).float()
    q = torch.randn(2, 16, 256).bfloat16()
    control = attend_rows(q, rows, live, lut, mode="ordered")
    with patch.object(ordered, "_use_fused_softmax", return_value=True):
        result = attend_rows(q, rows, live, lut, mode="ordered")
    assert not result[0].any() and result[1].any()
    assert torch.equal(result, control)


check_rows(16, [1, 7, 8, 9, 16])
check_rows(2048, [1, 7, 8, 9, 255, 256, 257, 2048])
check_padding()
