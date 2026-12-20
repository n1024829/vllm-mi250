"""Run production Triton code on CPU with independent arithmetic checks."""

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS
from vllm_cdna2.models.mistral5_nano.prefill import _chunk
from vllm_cdna2.models.mistral5_nano.prefill_attention import _product, _unpack, attention_chunk
from vllm_cdna2.models.mistral5_nano.sparse import Batch, Paged, page_bytes

torch.manual_seed(25)


def truncated(x):
    # The pinned interpreter truncates stores. Device gates use normal BF16.
    return (x.view(torch.int32) & -65536).view(torch.float32)


def check_memory():
    # Power-of-two factors make products exact even without hardware FMA.
    # Run two heads at real strides, carrying a nonzero state into a second chunk.
    heads = 2
    initial = torch.randn(24, 64, 128)
    state = initial.clone()
    expected = initial[:heads].clone()
    for n in (3, 2):
        key = torch.randint(-1, 2, (n, 24, 3, 128)).float() / 8
        query = torch.randint(-1, 2, (n, 24, 128)).float() / 8
        value = torch.randn(n, 24, 3, 64).bfloat16()
        beta = torch.rand(n, 24, 3)
        decay = torch.rand(n, 24)
        out = torch.empty(n, 24, 64, dtype=torch.bfloat16)
        final = torch.full_like(state, torch.nan)
        _chunk[(heads,)](state, query, key, value, beta, decay, out, final, n, **OPTS)

        def dot(vector):
            total = torch.zeros(heads, 64)
            for i in range(128):
                total += expected[:, :, i] * vector[:heads, None, i]
            return total

        for t in range(n):
            expected *= decay[t, :heads, None, None]
            for j in range(3):
                k = key[t, :heads, j]
                error = value[t, :heads, j].float() - dot(k)
                delta = error * beta[t, :heads, j, None]
                expected += delta[:, :, None] * k[:, None, :]
            assert torch.equal(out[t, :heads].float(), truncated(dot(query[t]) / 128**0.5))
        assert torch.equal(final[:heads], expected)
        assert final[heads:].isnan().all()
        state = final


def check_unpack():
    # Non-contiguous page stride, poisoned padding page, all four scales.
    pages = Paged(torch.full((5, 16, page_bytes(False)), 255, dtype=torch.uint8)[::2], False)
    data = cpu.fp8_rows(torch.randn(32, 512) * torch.tensor([0.1, 0.5, 4.0, 20.0]).repeat_interleave(128))
    pages.kv[1:] = data.view(2, 16, 528)
    order = torch.randint(0, 32, (2, 64))
    blocks = 1 + order // 16
    blocks[1].zero_()
    pad = torch.tensor([False, True])
    lut = torch.arange(256, dtype=torch.uint8).view(cpu.FP8).float()
    keys = torch.empty(2, 256, 64)
    values = torch.empty(2, 64, 256)
    _unpack[(2, 4, 16)](pages.kv, blocks, order % 16, pad, lut, keys, values, pages.kv.stride(0), 64, **OPTS)
    assert torch.equal(torch.cat((keys[0].T, values[0]), 1), cpu.unpack_rows(data[order[0]]))
    assert not keys[1].any() and not values[1].any()


def check_mixed_attention():
    # Uniform weights give exact means. Poison every future row and use
    # different physical pages and prefix lengths for adjacent requests.
    pages = Paged(torch.full((4, 64, page_bytes(False)), 255, dtype=torch.uint8), False)
    lengths = torch.tensor([64, 1], dtype=torch.int32)
    batch = Batch(
        torch.tensor([[3], [1]], dtype=torch.int32),
        torch.tensor([255, 64]),
        torch.tensor([0, 1], dtype=torch.int32),
        lengths,
        64,
    )
    pages.check(batch)
    data = torch.randint(-4, 5, (65, 512)).float()
    pages.kv[3] = cpu.fp8_rows(data[:64])
    pages.kv[1, 0] = cpu.fp8_rows(data[64:])[0]
    q = torch.zeros(2, 16, 256, dtype=torch.bfloat16)
    ids = pages.select(batch, q.new_zeros(2, 4, 128), q.new_zeros(2, 4))
    lut = torch.arange(256, dtype=torch.uint8).view(cpu.FP8).float()
    actual = attention_chunk(pages, batch, q, ids, 64, lut)
    expected = torch.stack((data[:64, 256:].mean(0), data[64, 256:]))
    assert torch.equal(actual.float(), expected[:, None, :].expand_as(actual))


def check_product(width, length, score):
    inner, columns = (256, width) if score else (width, 256)
    heads = 16 if width == 64 else 1
    a = torch.randn(heads, inner).bfloat16()
    b = torch.randn(inner, columns).bfloat16().float()
    if not score:
        a = a.float()
        a[:, length:] = 0
    out = torch.empty(heads, columns, dtype=torch.float32 if score else torch.bfloat16)
    lengths = torch.tensor([length], dtype=torch.int32)
    _product[(1, heads, columns // 64)](a, b, out, lengths, width, score, **OPTS)

    serial = torch.zeros(heads, columns)
    even, odd = torch.zeros_like(serial), torch.zeros_like(serial)
    stop = inner if score else length
    for j in range(stop):
        product = a[:, j, None].float() * b[j]
        serial += product
        if j % 2 and j < stop // 8 * 8:
            odd += product
        else:
            even += product
    if length <= 256:
        pair = even + odd
        end = length // 8 * 8 if score else 256
        serial[12:, :end] = pair[12:, :end]
        if end >= 16:
            serial[:6, :8] = pair[:6, :8]
            group = slice(6, 12) if (end // 8) % 2 else slice(0, 6)
            serial[group, end - 8 : end] = pair[group, end - 8 : end]
    assert torch.equal(out.float(), serial / 16 if score else truncated(serial))


check_memory()
check_unpack()
check_mixed_attention()
for width, length in ((64, 25), (2048, 2048)):
    for score in (True, False):
        check_product(width, length, score)
