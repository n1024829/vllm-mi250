"""Ordered attention kernels and short-context diagnostic controls."""

from contextlib import contextmanager
from unittest.mock import patch

import torch
import triton
import triton.language as tl

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano.sparse import Paged


@triton.jit
def _paired(h, p, width):
    # Pinned Zen SGEMM uses two sums for the edge tiles of a 16-row
    # product. Only model a single output panel. The final partial
    # eight columns and larger products retain serial accumulation.
    full = width // 8 * 8
    first = (h < 6) & (p < 8)
    last = (h // 6 == (full // 8) % 2) & (p >= full - 8)
    return (width <= 256) & (p < full) & ((h >= 12) | ((full >= 16) & (first | last)))


@triton.jit
def _score(Q, Rows, S, Lengths, N: tl.constexpr):
    i = tl.program_id(0)
    h = tl.program_id(1)
    p = tl.arange(0, N)
    s = tl.full((N,), 0.0, tl.float32)
    paired = _paired(h, p, tl.load(Lengths + i))
    other = tl.full((N,), 0.0, tl.float32)
    for j in range(256):
        a = tl.load(Q + (i * 16 + h) * 256 + j).to(tl.float32)
        b = tl.load(Rows + (i * N + p) * 512 + j)
        separate = paired & (j % 2 == 1)
        updated = tl.fma(b, a, tl.where(separate, other, s))
        s = tl.where(separate, s, updated)
        other = tl.where(separate, updated, other)
    tl.store(S + (i * 16 + h) * N + p, (s + other) * 0.0625)


@triton.jit
def _mix(A, Rows, Y, Lengths, N: tl.constexpr):
    i = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, 256)
    v = tl.full((256,), 0.0, tl.float32)
    length = tl.load(Lengths + i)
    paired = _paired(h, d, 256) & (length <= 256)
    other = tl.full((256,), 0.0, tl.float32)
    for j in range(N):
        a = tl.load(A + (i * 16 + h) * N + j)
        b = tl.load(Rows + (i * N + j) * 512 + 256 + d)
        # All elements of the incomplete K tile go to the first sum.
        separate = paired & (j < length // 8 * 8) & (j % 2 == 1)
        updated = tl.fma(b, a, tl.where(separate, other, v))
        v = tl.where(separate, v, updated)
        other = tl.where(separate, updated, other)
    tl.store(Y + (i * 16 + h) * 256 + d, (v + other).to(tl.bfloat16))


@contextmanager
def attention(mode):
    if mode not in ("sequential", "matmul", "cpu_control"):
        raise ValueError("Unknown attention control")
    lut = torch.arange(256, dtype=torch.uint8, device="cpu").view(cpu.FP8).float().cuda()

    def forward(self, m, q, kv, iq, key, weights, *, stable_cpu=False):
        n = len(m.slots)
        if (
            stable_cpu
            or self.draft
            or not self.cache.is_cuda
            or not 0 < m.maximum <= 128
            or q.shape != (n, 16, 256)
            or q.dtype != cpu.BF
            or m.table.shape[0] != 1
        ):
            raise ValueError("Expected one short target request")
        self.write(m, key, kv)
        ids = self.select(m, iq, weights)
        count = triton.next_power_of_2(max(16, m.maximum))
        chosen = ids[:, :count]
        live = chosen >= 0
        torch._assert_async(
            ((m.requests == 0) & (m.ends > 0) & (live.sum(1) == m.ends)).all(), "Missing causal rows"
        )
        pos = chosen.clamp_min(0).long()
        rows = self.kv[m.table[0, pos // self.p].long(), pos % self.p].contiguous()
        if mode == "cpu_control":
            y = []
            for item, cache, end in zip(q.cpu(), rows.cpu(), m.ends.tolist()):
                y.append(cpu.sparse_mqa(item, cache, torch.arange(end), end))
            return torch.stack(y).to(q.device), ids
        return attend_rows(q, rows, live, lut, mode), ids

    with patch.object(Paged, "forward", forward):
        yield


def attend_rows(q, rows, live, lut, mode="sequential", *, short=None):
    n, count = live.shape
    scale = rows[:, :, 512:].contiguous().view(torch.float32)
    values = lut[rows[:, :, :512].long()] * scale.repeat_interleave(128, -1)
    grid = n, 16
    opts = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
    if mode == "matmul":
        score = torch.bmm(q.float(), values[:, :, :256].transpose(1, 2)) / 16
    else:
        score = torch.empty(n, 16, count, device=q.device, dtype=torch.float32)
        lengths = (
            live.sum(1, dtype=torch.int32) if mode == "ordered" else live.new_zeros(n, dtype=torch.int32)
        )
        _score[grid](q.contiguous(), values, score, lengths, count, **opts)
    if mode == "ordered":
        from vllm_cdna2.models.mistral5_nano.ordered_sigmoid import vector_softmax

        prob = vector_softmax(score, live) if short is None else short.probabilities(score, live)
    else:
        prob = score.masked_fill(~live[:, None, :], -torch.inf).softmax(-1)
    if mode == "matmul":
        y = torch.bmm(prob, values[:, :, 256:]).to(cpu.BF)
    else:
        y = torch.empty_like(q, memory_format=torch.contiguous_format)
        _mix[grid](prob, values, y, lengths, count, **opts)
    return y
