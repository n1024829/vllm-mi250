"""Run production Triton code on CPU with independent arithmetic checks."""

import torch

from vllm_cdna2.models.mistral5 import mistral5_cpu as cpu
from vllm_cdna2.models.mistral5_nano.ordered_device import OPTS, _step, normalize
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


def check_serial_steps():
    # First eligible prefill length. Use real normalized keys, all 64 value
    # lanes of one head, a nonzero incoming state and the eager step kernels.
    n = 17
    state = torch.randn(1, 64, 128)
    q = torch.randn(n, 24, 128).bfloat16()
    k = torch.randn(n, 24, 3, 128).bfloat16()
    q[5, 0].zero_()
    k[8, 0, 1].zero_()
    v = torch.randn(n, 24, 3, 64).bfloat16()
    beta = torch.rand(n, 24, 3)
    decay = torch.rand(n, 24)
    out = torch.empty(n, 24, 64, dtype=torch.bfloat16)
    final = torch.empty_like(state)
    # Only head zero runs. Keep the full token strides in the chunk inputs.
    queries, keys = q.float(), k.float()
    queries[:, 0] = normalize(q[:, 0])
    keys[:, 0] = normalize(k[:, 0])
    _chunk[(1,)](state, queries, keys, v, beta, decay, out, final, n, **OPTS)
    for t in range(n):
        state = state * decay[t, 0]
        key = normalize(k[t, 0])
        for j in range(3):
            updated = torch.empty_like(state)
            _step[(1, 4)](state, key, v[t], beta[t], updated, j, **OPTS)
            state = updated
        expected = torch.empty(64, dtype=torch.bfloat16)
        _step[(1, 4)](state, normalize(q[t, 0]), v[t], beta[t], expected, 3, True, **OPTS)
        assert torch.equal(expected.view(torch.int16), out[t, 0].view(torch.int16))
    assert torch.equal(final.view(torch.int32), state.view(torch.int32))


def check_unpack():
    # Non-contiguous page stride, poisoned padding page, all four scales.
    pages = Paged(torch.full((5, 16, page_bytes(False)), 255, dtype=torch.uint8)[::2], False)
    data = cpu.fp8_rows(torch.randn(32, 512) * torch.tensor([0.1, 0.5, 4.0, 20.0]).repeat_interleave(128))
    pages.kv[1:] = data.view(2, 16, 528)
    order = torch.randint(0, 32, (2, 128))
    blocks = 1 + order // 16
    blocks[1].zero_()
    lengths = torch.tensor([31, 0], dtype=torch.int32)
    lut = torch.arange(256, dtype=torch.uint8).view(cpu.FP8).float()
    scratch = torch.full((2, 128, 256), torch.nan)
    keys, values = cpu.unpack_rows(data[order[0, :31]]).chunk(2, -1)
    for key, expected in ((True, keys), (False, values)):
        _unpack[(2, 8, 16)](
            pages.kv, blocks, order % 16, lengths, lut, scratch, pages.kv.stride(0), 128, key, **OPTS
        )
        unpacked = scratch.view(2, 256, 128).transpose(1, 2) if key else scratch
        assert torch.equal(unpacked[0, :31], expected)
        assert not unpacked[0, 31:64].any()
        assert unpacked[1].isnan().all()
        if key:
            assert unpacked[0, 64:].isnan().all()


def check_mixed_attention():
    # Uniform weights give exact means. Poison every future row and use
    # different physical pages and prefix lengths for adjacent requests.
    pages = Paged(torch.full((4, 64, page_bytes(False)), 255, dtype=torch.uint8), False)
    lengths = torch.tensor([64, 1, 0], dtype=torch.int32)
    batch = Batch(
        torch.tensor([[3], [1]], dtype=torch.int32),
        torch.tensor([255, 64, -1]),
        torch.tensor([0, 1, -1], dtype=torch.int32),
        lengths,
        64,
    )
    pages.check(batch)
    data = torch.randint(-4, 5, (65, 512)).float()
    pages.kv[3] = cpu.fp8_rows(data[:64])
    pages.kv[1, 0] = cpu.fp8_rows(data[64:])[0]
    q = torch.zeros(3, 16, 256, dtype=torch.bfloat16)
    ids = pages.select(batch, q.new_zeros(3, 4, 128), q.new_zeros(3, 4))
    lut = torch.arange(256, dtype=torch.uint8).view(cpu.FP8).float()
    actual = attention_chunk(pages, batch, q, ids, 64, lut)
    expected = torch.stack((data[:64, 256:].mean(0), data[64, 256:], torch.zeros(256)))
    assert torch.equal(actual.float(), expected[:, None, :].expand_as(actual))

    # Uniform weights alone would miss an overwritten key buffer. Compare
    # nonuniform probabilities and BF16 results with the original ordered path.
    from vllm_cdna2.models.mistral5_nano.candidate import gather
    from vllm_cdna2.models.mistral5_nano.ordered_attention import attend_rows
    from vllm_cdna2.models.mistral5_nano.ordered_softmax import _fused_softmax

    q.normal_()
    rows, live = gather(pages, batch, ids, 0, 64)
    expected = attend_rows(q, rows, live, lut, mode="ordered")
    actual = attention_chunk(pages, batch, q, ids, 64, lut)
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    fused = attention_chunk(pages, batch, q, ids, 64, lut, softmax=_fused_softmax)
    assert torch.equal(fused.view(torch.int16), expected.view(torch.int16))


def check_product(width, length, score):
    inner, columns = (256, width) if score else (width, 256)
    heads = 16 if width == 64 else 1
    a = torch.randn(heads, inner).bfloat16()
    b = torch.randn(inner, columns).bfloat16().float()
    if score:
        # A prior slice can leave arbitrary values in skipped tiles.
        b[:, (length + 63) // 64 * 64 :] = torch.nan
    else:
        a = a.float()
        a[:, length:] = 0
        b[length:] = torch.nan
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
    if score:
        serial[:, (length + 63) // 64 * 64 :] = 0
    assert torch.equal(out.float(), serial / 16 if score else truncated(serial))


check_memory()
check_serial_steps()
check_unpack()
check_mixed_attention()
for width, length in ((64, 25), (128, 7), (512, 256), (512, 257), (2048, 1), (2048, 2048)):
    for score in (True, False):
        check_product(width, length, score)
