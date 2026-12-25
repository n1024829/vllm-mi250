"""CPU contracts for Nano vocabulary head caches, kernels and fallbacks."""

import sys

import pytest
import torch
from torch import nn

from vllm_cdna2.models.mistral5_nano import vocab_head


class Head(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.register_buffer("weight", weight)


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv(vocab_head.FLAG, raising=False)
    monkeypatch.delitem(sys.modules, "vllm_cdna2.models.mistral5_nano.vocab_head_kernel", raising=False)


def dyadic(rows, width, *, seed):
    torch.manual_seed(seed)
    weight = torch.randint(-3, 4, (rows, width)).to(torch.bfloat16)
    hidden = (torch.randint(-2, 3, (3, width)).float() / 8).to(torch.bfloat16)
    return weight, hidden


def test_off_preserves_original_and_allocates_nothing(monkeypatch):
    weight = torch.randn(4100, 17).bfloat16()
    hidden = torch.randn(2, 17).bfloat16()
    head = Head(weight)
    expected = torch.cat(
        [torch.nn.functional.linear(hidden.float(), tile.float()) for tile in weight.split(4096)], -1
    )
    monkeypatch.setattr(vocab_head, "device_free_bytes", lambda tensor: pytest.fail("off queried memory"))
    monkeypatch.setattr(vocab_head, "cache_bytes", lambda shape: pytest.fail("off computed cache cost"))
    assert vocab_head.prepare(head, vocab_head.OFF) is None
    assert not hasattr(head, vocab_head.CACHE_ATTR) and not hasattr(head, vocab_head.SOURCE_ATTR)
    assert "vllm_cdna2.models.mistral5_nano.vocab_head_kernel" not in sys.modules
    result = vocab_head.logits(hidden, head, vocab_head.OFF)
    assert torch.equal(result.view(torch.int32), expected.view(torch.int32))
    assert not hasattr(head, vocab_head.CACHE_ATTR)
    assert "vllm_cdna2.models.mistral5_nano.vocab_head_kernel" not in sys.modules
    assert vocab_head.release(head) is False
    with pytest.raises(ValueError, match="mode"):
        vocab_head.logits(hidden, head, "cached")


def test_cached_prepare_preserves_publisher_weight_and_lifecycle():
    weight = torch.randn(37, 19).bfloat16()
    original = weight.clone()
    head = Head(weight)
    pointer = head.weight.data_ptr()
    storage = head.weight.untyped_storage().data_ptr()
    cache = vocab_head.prepare(head, vocab_head.CACHED_FP32, available_bytes=vocab_head.cache_bytes((37, 19)))
    assert cache is head._buffers[vocab_head.CACHE_ATTR]
    assert cache.dtype == torch.float32 and cache.shape == weight.shape and cache.is_contiguous()
    assert cache.device == weight.device
    assert cache.untyped_storage().data_ptr() != storage
    assert torch.equal(cache.view(torch.int32), weight.float().view(torch.int32))
    assert head.weight.data_ptr() == pointer and head.weight.untyped_storage().data_ptr() == storage
    assert torch.equal(head.weight, original)
    assert list(head.state_dict()) == ["weight"]
    assert vocab_head.CACHE_ATTR in dict(head.named_buffers())
    receipt = vocab_head.receipt(head)
    assert receipt == {
        "cache_present": True,
        "cache_bytes": 37 * 19 * 4,
        "cache_dtype": "torch.float32",
        "persistent_excluded": True,
        "source_present": True,
        "source_valid": True,
    }
    with pytest.raises(RuntimeError, match="already prepared"):
        vocab_head.prepare(head, vocab_head.CACHED_FP32, available_bytes=1 << 30)
    hidden = torch.randn(3, 19).bfloat16()
    cached = vocab_head.logits(hidden, head, vocab_head.CACHED_FP32)
    assert torch.equal(
        cached.view(torch.int32), torch.nn.functional.linear(hidden.float(), weight.float()).view(torch.int32)
    )
    assert vocab_head.release(head) is True
    assert not hasattr(head, vocab_head.CACHE_ATTR) and not hasattr(head, vocab_head.SOURCE_ATTR)
    assert head.weight.data_ptr() == pointer and torch.equal(head.weight, original)
    with pytest.raises(RuntimeError, match="missing"):
        vocab_head.logits(hidden, head, vocab_head.CACHED_FP32)
    fresh = vocab_head.prepare(head, vocab_head.CACHED_FP32, available_bytes=1 << 30)
    assert fresh is not None and torch.equal(head.weight, original)


def test_cached_memory_guard_and_stale_detection(monkeypatch):
    weight = torch.randn(23, 13).bfloat16()
    original = weight.clone()
    required = vocab_head.cache_bytes((23, 13))
    head = Head(weight)
    monkeypatch.setattr(vocab_head, "device_free_bytes", lambda tensor: required - 1)
    with pytest.raises(MemoryError, match=f"{required} bytes"):
        vocab_head.prepare(head, vocab_head.CACHED_FP32)
    assert not hasattr(head, vocab_head.CACHE_ATTR)
    assert torch.equal(head.weight, original)
    monkeypatch.setattr(vocab_head, "device_free_bytes", lambda tensor: required)
    vocab_head.prepare(head, vocab_head.CACHED_FP32)
    assert vocab_head.receipt(head)["source_valid"] is True
    hidden = torch.randn(2, 13).bfloat16()
    with torch.no_grad():
        head.weight[0, 0] = head.weight[0, 0] + 1
    assert vocab_head.receipt(head)["source_valid"] is False
    with pytest.raises(RuntimeError, match="stale"):
        vocab_head.logits(hidden, head, vocab_head.CACHED_FP32)

    module = Head(torch.randn(11, 7).bfloat16())
    vocab_head.prepare(module, vocab_head.CACHED_FP32, available_bytes=1 << 30)
    with torch.no_grad():
        module.fp32_weight.fill_(0)
    assert vocab_head.receipt(module)["source_valid"] is False
    with pytest.raises(RuntimeError, match="stale"):
        vocab_head.logits(torch.randn(1, 7).bfloat16(), module, vocab_head.CACHED_FP32)

    replaced = Head(torch.randn(11, 7).bfloat16())
    vocab_head.prepare(replaced, vocab_head.CACHED_FP32, available_bytes=1 << 30)
    replacement = torch.randn(11, 7).bfloat16()
    replaced.register_buffer("weight", replacement)
    with pytest.raises(RuntimeError, match="stale"):
        vocab_head.logits(torch.randn(1, 7).bfloat16(), replaced, vocab_head.CACHED_FP32)


@pytest.mark.parametrize(
    "bad_weight",
    [
        torch.zeros((4, 3), dtype=torch.float32),
        torch.zeros((4, 3), dtype=torch.float16),
        torch.zeros((4, 3), dtype=torch.int8),
        torch.zeros((4, 3), dtype=torch.bfloat16).t(),
        torch.zeros((4, 3), dtype=torch.bfloat16)[:, :2],
        torch.zeros((1, 3, 4), dtype=torch.bfloat16),
        torch.zeros((0, 3), dtype=torch.bfloat16),
    ],
)
def test_head_layout_and_arithmetic_rejection(bad_weight):
    head = Head(bad_weight)
    for mode in (vocab_head.CACHED_FP32, vocab_head.TILED_BF16):
        with pytest.raises(ValueError):
            vocab_head.prepare(head, mode, available_bytes=1 << 30)
        with pytest.raises(ValueError):
            vocab_head.logits(torch.zeros(1, 3, dtype=torch.bfloat16), head, mode)


def test_hidden_layout_bounds_and_arithmetic_validation():
    weight = torch.randn(13, 11).bfloat16()
    head = Head(weight)
    vocab_head.prepare(head, vocab_head.CACHED_FP32, available_bytes=1 << 30)
    for mode in (vocab_head.CACHED_FP32, vocab_head.TILED_BF16):
        for hidden in (
            torch.zeros(0, 11, dtype=torch.bfloat16),
            torch.zeros(vocab_head.MAX_ROWS + 1, 11, dtype=torch.bfloat16),
            torch.zeros(2, 10, dtype=torch.bfloat16),
            torch.zeros(2, 11, dtype=torch.int32),
            torch.zeros(11, dtype=torch.bfloat16),
            torch.zeros(4, 22, dtype=torch.bfloat16)[:, ::2],
        ):
            with pytest.raises(ValueError):
                vocab_head.logits(hidden, head, mode)
    rows = torch.zeros(vocab_head.MAX_ROWS, 2, dtype=torch.bfloat16)
    tiny = Head(torch.randn(3, 2).bfloat16())
    assert vocab_head.logits(rows, tiny, vocab_head.TILED_BF16).shape == (vocab_head.MAX_ROWS, 3)
    tn, tk = 7, 8
    for bad_k in (0, 5, 16):
        with pytest.raises(ValueError):
            vocab_head.tiled_reference(rows, tiny.weight, tile_n=tn, tile_k=bad_k)
    assert vocab_head.tiled_reference(rows, tiny.weight, tile_n=tn, tile_k=tk).shape == (
        vocab_head.MAX_ROWS,
        3,
    )


@pytest.mark.parametrize(
    "vocab,width,rows",
    [(1, 1, 1), (7, 5, 1), (8, 8, 2), (17, 21, 3), (33, 17, 4), (9, 9, 5), (19, 23, 7)],
)
def test_tiled_reference_tails_rows_and_determinism(vocab, width, rows):
    weight, base = dyadic(vocab, width, seed=vocab + width)
    hidden = base[:1].expand(rows, -1).contiguous()
    reference = vocab_head.tiled_reference(hidden, weight)
    assert torch.equal(
        reference.view(torch.int32), vocab_head.tiled_reference(hidden, weight).view(torch.int32)
    )
    head = Head(weight)
    assert torch.equal(
        vocab_head.logits(hidden, head, vocab_head.TILED_BF16).view(torch.int32),
        reference.view(torch.int32),
    )
    original = vocab_head.logits(hidden, head, vocab_head.OFF)
    assert torch.equal(reference.view(torch.int32), original.view(torch.int32))
    assert reference.shape == (rows, vocab) and torch.isfinite(reference).all()
    assert not hasattr(head, vocab_head.CACHE_ATTR)
    assert "vllm_cdna2.models.mistral5_nano.vocab_head_kernel" not in sys.modules


def test_tiled_prepare_is_allocation_free_and_rejects_repeat():
    weight = torch.randn(35, 17).bfloat16()
    original = weight.clone()
    head = Head(weight)
    assert vocab_head.prepare(head, vocab_head.TILED_BF16) is None
    assert not hasattr(head, vocab_head.CACHE_ATTR) and not hasattr(head, vocab_head.SOURCE_ATTR)
    assert list(head.state_dict()) == ["weight"]
    assert torch.equal(head.weight, original)
    assert "vllm_cdna2.models.mistral5_nano.vocab_head_kernel" not in sys.modules
    hidden = torch.randn(2, 17).bfloat16()
    assert torch.equal(
        vocab_head.logits(hidden, head, vocab_head.TILED_BF16).view(torch.int32),
        vocab_head.tiled_reference(hidden, weight).view(torch.int32),
    )
    with pytest.raises(ValueError):
        vocab_head.prepare(head, "both")


def test_cached_and_original_parity_and_multi_row_mtp_shapes():
    weight, base = dyadic(8200, 17, seed=9)
    hidden = torch.cat((base, base[:1]))
    head = Head(weight)
    original = vocab_head.logits(hidden, head, vocab_head.OFF)
    vocab_head.prepare(head, vocab_head.CACHED_FP32, available_bytes=1 << 30)
    cached = vocab_head.logits(hidden, head, vocab_head.CACHED_FP32)
    assert torch.equal(cached.view(torch.int32), original.view(torch.int32))
    for count in (1, 2, 3, 4):
        rows = hidden[:count]
        assert torch.equal(
            vocab_head.logits(rows, head, vocab_head.CACHED_FP32).view(torch.int32),
            torch.cat(
                [vocab_head.logits(rows[i : i + 1], head, vocab_head.CACHED_FP32) for i in range(len(rows))]
            ).view(torch.int32),
        )
        tiled = vocab_head.logits(rows, head, vocab_head.TILED_BF16)
        assert torch.equal(
            tiled.view(torch.int32),
            torch.cat(
                [vocab_head.logits(rows[i : i + 1], head, vocab_head.TILED_BF16) for i in range(len(rows))]
            ).view(torch.int32),
        )
        assert torch.equal(tiled.view(torch.int32), original[:count].view(torch.int32))


def test_tp2_local_head_semantics_match_without_collective():
    weight, hidden = dyadic(33, 23, seed=5)
    rank0, rank1 = Head(weight.clone()), Head(weight.clone())
    for head in (rank0, rank1):
        vocab_head.prepare(head, vocab_head.CACHED_FP32, available_bytes=1 << 30)
    a = vocab_head.logits(hidden, rank0, vocab_head.CACHED_FP32)
    b = vocab_head.logits(hidden, rank1, vocab_head.CACHED_FP32)
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))
    ta = vocab_head.logits(hidden, rank0, vocab_head.TILED_BF16)
    tb = vocab_head.logits(hidden, rank1, vocab_head.TILED_BF16)
    assert torch.equal(ta.view(torch.int32), tb.view(torch.int32))
    assert torch.equal(ta.view(torch.int32), a.view(torch.int32))
    assert torch.equal(rank0.weight, rank1.weight)
