"""CPU Triton interpreter. Each row must agree with independent serial launches."""

import torch

from vllm_cdna2.models.mistral5_nano.ops import launch_index
from vllm_cdna2.models.mistral5_nano.ordered_attention import _mix, _score
from vllm_cdna2.models.mistral5_nano.ordered_mv import ordered_mv
from vllm_cdna2.models.mistral5_nano.ordered_mx import _expert_four
from vllm_cdna2.models.mistral5_nano.ordered_panel import project
from vllm_cdna2.models.mistral5_nano.sparse import Batch, Paged, page_bytes

opts = dict(num_warps=1, num_stages=1, enable_fp_fusion=False)
torch.manual_seed(11)
x = torch.randn(17, 64).bfloat16()
w = torch.randn(16, 64).bfloat16()
packed = torch.randint(0, 256, (4, 16, 32), dtype=torch.uint8)
scales = torch.full((4, 16, 2), 127, dtype=torch.uint8)
ids = torch.randint(0, 4, (17, 10), dtype=torch.int32)


def run(rows, routes):
    mv = torch.empty((len(rows), 16))
    ordered_mv[(2, len(rows))](rows.view(torch.uint16), w.view(torch.uint16), mv, 16, 64, **opts)
    router = torch.empty_like(mv)
    project(rows, w, w, w, router, "bf16")
    experts = torch.empty((len(rows) * 10, 16), dtype=torch.bfloat16)
    _expert_four[(len(experts), 1)](rows, packed, scales, routes, experts, 64, 16, 10, 16, **opts)
    return mv, router, experts


batched = run(x, ids)
single = [run(a, b) for a, b in zip(x.split(1), ids.split(1), strict=True)]
for values, parts in zip(batched, zip(*single, strict=True), strict=True):
    assert values.isfinite().all() and values.any()
    assert torch.equal(values, torch.cat(parts))
torch.testing.assert_close(batched[0], x.float() @ w.float().T, atol=1e-5, rtol=1e-5)

# Interpreter checks for the actual last block of a 4096-position request.
# Two queries see different committed prefixes of that block.
pages = Paged(torch.zeros(17, 256, page_bytes(False), dtype=torch.uint8), False)
pages.scales.fill_(1.0)
pages.keys[1, -8:] = torch.arange(1, 9).float().to(torch.float8_e4m3fn).view(torch.uint8)[:, None]
table = torch.arange(16, 0, -1, dtype=torch.int32).reshape(1, -1)
ends = torch.tensor([4094, 4096], dtype=torch.int32)
batch = Batch(table, ends.long() - 4096 + 512 - 1, torch.zeros_like(ends), ends, 4096)
pages.check(batch)
query = torch.ones(2, 4, 128, dtype=torch.bfloat16)
weights = torch.ones(2, 4, dtype=torch.bfloat16)
scores = torch.empty(2, 8)
launch_index(pages.cache, query, weights, table, batch.requests, ends, scores, 4088, pages.p, False)
torch.testing.assert_close(scores, pages._cpu_scores(batch, query, weights, 4088, 8))
assert scores[0, -2:].isneginf().all() and scores[1].argmax() == 7

# One real head, all 2048 selected keys. Integer inputs give exact FP32 sums.
q = torch.randint(-2, 3, (256,)).bfloat16()
rows = torch.randint(-2, 3, (2048, 512)).float()
score = torch.empty(2048)
lengths = torch.tensor([2048], dtype=torch.int32)
_score[(1, 1)](q, rows, score, lengths, 2048, **opts)
assert torch.equal(score, (rows[:, :256] @ q.float()) / 16)
a = torch.zeros_like(score)
a[[0, 511, 1023, 2047]] = 0.25
out = torch.empty(256, dtype=torch.bfloat16)
_mix[(1, 1)](a, rows, out, lengths, 2048, **opts)
assert torch.equal(out.float(), a @ rows[:, 256:])

# Full 16-head tiles and an incomplete final tile, padded to the same width.
# BF16 operands have exact products, including in the CPU interpreter.
q = torch.randn(16, 256).bfloat16()
rows = torch.randn(32, 512).bfloat16().float()
a = torch.randn(16, 32).bfloat16().float()
a[:, 25:] = 0
lengths = torch.tensor([25], dtype=torch.int32)
score = torch.empty(16, 32)
out = torch.empty_like(q)
_score[(1, 16)](q, rows, score, lengths, 32, **opts)
_mix[(1, 16)](a, rows, out, lengths, 32, **opts)


def reference_panel(x, y):
    first = torch.zeros(16, y.size(1))
    second = torch.zeros_like(first)
    serial = torch.zeros_like(first)
    for j in range(len(y)):
        product = x[:, j, None] * y[j]
        serial += product
        if j % 2 and j < len(y) // 8 * 8:
            second += product
        else:
            first += product
    paired = first + second
    serial[:6, :8] = paired[:6, :8]
    heads = slice(6, 12) if y.size(1) == 25 else slice(0, 6)
    end = y.size(1) // 8 * 8
    serial[heads, end - 8 : end] = paired[heads, end - 8 : end]
    serial[12:, :end] = paired[12:, :end]
    return serial


assert torch.equal(score[:, :25], reference_panel(q.float(), rows[:25, :256].T) / 16)
# The pinned CPU interpreter truncates FP32 on BF16 casts. Model that
# conversion here only. Device parity uses the original BF16 reference.
expected = reference_panel(a[:, :25], rows[:25, 256:])
assert torch.equal(out.float(), (expected.view(torch.int32) & -65536).view(torch.float32))
