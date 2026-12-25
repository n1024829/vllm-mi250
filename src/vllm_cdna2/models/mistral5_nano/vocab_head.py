"""Opt-in Nano vocabulary head projections; the original tiled path is default."""

import os

FLAG = "VLLM_CDNA2_NANO_VOCAB_HEAD"
OFF = "off"
CACHED_FP32 = "cached_fp32"
TILED_BF16 = "tiled_bf16"
MODES = (OFF, CACHED_FP32, TILED_BF16)
CACHE_ATTR = "fp32_weight"
SOURCE_ATTR = "_vocab_head_source"
FP32_BYTES = 4
BF16_BYTES = 2
MAX_ROWS = 512
MIB = 1 << 20
_PUBLISHER_VOCAB = 262144
_PUBLISHER_HIDDEN = 3072
PUBLISHER_CACHE_BYTES = _PUBLISHER_VOCAB * _PUBLISHER_HIDDEN * FP32_BYTES


def options():
    """Read the selector once. Absent is the original path; unknown values fail."""
    value = os.getenv(FLAG, OFF)
    if value not in MODES:
        raise ValueError(f"Expected {FLAG}=off, cached_fp32 or tiled_bf16")
    return value


def check_mode(mode):
    if mode not in MODES:
        raise ValueError(f"Expected Nano vocab head mode off, cached_fp32 or tiled_bf16, got {mode!r}")
    return mode


def cache_bytes(shape):
    """Explicit derived FP32 cache cost; the BF16 publisher buffer is retained."""
    if len(shape) != 2:
        raise ValueError("Expected a two-dimensional vocabulary head shape")
    for size in shape:
        if type(size) is not int or size <= 0:
            raise ValueError("Expected positive vocabulary head dimensions")
    return shape[0] * shape[1] * FP32_BYTES


def total_bytes(shape):
    """Bytes held by the retained BF16 head plus the derived FP32 cache."""
    if len(shape) != 2:
        raise ValueError("Expected a two-dimensional vocabulary head shape")
    for size in shape:
        if type(size) is not int or size <= 0:
            raise ValueError("Expected positive vocabulary head dimensions")
    return shape[0] * shape[1] * (BF16_BYTES + FP32_BYTES)


def device_free_bytes(weight):
    """Return device free bytes on ROCm, or None on a CPU test stand-in."""
    if weight.is_cuda:
        import torch

        return torch.cuda.mem_get_info(weight.device)[0]
    return None


def _check_weight(weight):
    import torch

    if not isinstance(weight, torch.Tensor):
        raise ValueError("Expected a Nano vocabulary head tensor")
    if weight.ndim != 2 or weight.numel() == 0:
        raise ValueError("Expected a two-dimensional non-empty Nano vocabulary head")
    if weight.dtype != torch.bfloat16:
        raise ValueError("Nano vocabulary head projection requires the publisher BF16 weight")
    if not weight.is_contiguous() or weight.stride() != (weight.shape[1], 1):
        raise ValueError("Nano vocabulary head projection requires a contiguous head layout")
    return torch


def _check_hidden(hidden_states, weight):
    import torch

    if not isinstance(hidden_states, torch.Tensor):
        raise ValueError("Expected Nano hidden states")
    if hidden_states.ndim != 2 or not 1 <= hidden_states.shape[0] <= MAX_ROWS:
        raise ValueError(f"Expected 1 to {MAX_ROWS} Nano hidden rows")
    if hidden_states.shape[1] != weight.shape[1]:
        raise ValueError("Nano hidden width does not match the vocabulary head")
    if hidden_states.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Expected BF16 or FP32 Nano hidden states")
    if hidden_states.device != weight.device:
        raise ValueError("Nano hidden states and vocabulary head must share a device")
    if not hidden_states.is_contiguous():
        raise ValueError("Nano vocabulary head projection requires contiguous hidden states")
    return torch


def _source(weight, cache, torch):
    return (
        weight.data_ptr(),
        weight._version,
        tuple(weight.shape),
        weight.dtype,
        weight.device,
        weight.stride(),
        cache._version,
    )


def prepare(head, mode, *, available_bytes=None):
    """Prepare the selected derived state once at load without touching the BF16 head."""
    check_mode(mode)
    if mode == OFF:
        return None
    weight = getattr(head, "weight", None)
    torch = _check_weight(weight)
    if hasattr(head, CACHE_ATTR) or hasattr(head, SOURCE_ATTR):
        raise RuntimeError("Nano vocabulary head was already prepared")
    if mode == TILED_BF16:
        return None
    required = cache_bytes(tuple(weight.shape))
    free = available_bytes if available_bytes is not None else device_free_bytes(weight)
    if free is not None and free < required:
        raise MemoryError(f"Nano cached FP32 head requires {required} bytes; only {free} bytes are available")
    before = (weight.data_ptr(), weight._version)
    try:
        cache = weight.detach().to(dtype=torch.float32, copy=True)
    except (RuntimeError, MemoryError) as exc:
        raise MemoryError(f"Nano cached FP32 head allocation failed for {required} bytes") from exc
    if (
        cache.dtype != torch.float32
        or cache.shape != weight.shape
        or cache.numel() * FP32_BYTES != required
        or cache.device != weight.device
        or not cache.is_contiguous()
        or cache.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
        or (weight.data_ptr(), weight._version) != before
    ):
        raise RuntimeError("Invalid Nano cached FP32 head allocation")
    head.register_buffer(CACHE_ATTR, cache, persistent=False)
    setattr(head, SOURCE_ATTR, _source(weight, cache, torch))
    return cache


def release(head):
    """Drop derived cache state for explicit lifecycle tests; never mutates the BF16 weight."""
    present = CACHE_ATTR in getattr(head, "_buffers", {})
    if present:
        delattr(head, CACHE_ATTR)
    if hasattr(head, SOURCE_ATTR):
        delattr(head, SOURCE_ATTR)
    return present


def _cached(head, weight):
    import torch

    if CACHE_ATTR not in getattr(head, "_buffers", {}):
        raise RuntimeError("Nano cached FP32 head is missing; recreate the model")
    cache = head._buffers[CACHE_ATTR]
    source = getattr(head, SOURCE_ATTR, None)
    if source is None:
        raise RuntimeError("Nano cached FP32 head metadata is missing")
    if source != _source(weight, cache, torch):
        raise RuntimeError("Nano cached FP32 head is stale or its source weight changed")
    if (
        cache.dtype != torch.float32
        or cache.shape != weight.shape
        or cache.device != weight.device
        or not cache.is_contiguous()
        or cache.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
    ):
        raise RuntimeError("Nano cached FP32 head has an incompatible layout")
    return cache


def receipt(head):
    """Summarise the prepared head state for qualification evidence."""
    weight = getattr(head, "weight", None)
    present = CACHE_ATTR in getattr(head, "_buffers", {})
    cache = head._buffers.get(CACHE_ATTR) if hasattr(head, "_buffers") else None
    source = getattr(head, SOURCE_ATTR, None)
    valid = False
    if present and weight is not None:
        try:
            _cached(head, weight)
            valid = True
        except (RuntimeError, ValueError, AttributeError, TypeError):
            valid = False
    return {
        "cache_present": present,
        "cache_bytes": cache.numel() * FP32_BYTES if present and cache is not None else 0,
        "cache_dtype": str(cache.dtype) if cache is not None else None,
        "persistent_excluded": present and CACHE_ATTR not in head.state_dict(),
        "source_present": source is not None,
        "source_valid": valid,
    }


def _original(hidden_states, weight):
    import torch
    import torch.nn.functional as F

    x = hidden_states.float()
    return torch.cat([F.linear(x, tile.float()) for tile in weight.split(4096)], -1)


def _reduce8(acc):
    """Match the kernel's fixed eight-lane FP32 reduction tree."""
    lead = acc.shape[:-1]
    split = acc.reshape(*lead, 2, 4)
    pair = split[..., 0, :] + split[..., 1, :]
    pair = pair.reshape(*lead, 2, 2)
    two = pair[..., 0] + pair[..., 1]
    return two[..., 0] + two[..., 1]


def tiled_reference(hidden_states, weight, *, tile_n=8, tile_k=8):
    """Deterministic CPU helper matching the tiled BF16-load/FP32-accumulate kernel."""
    torch = _check_weight(weight)
    _check_hidden(hidden_states, weight)
    if type(tile_n) is not int or type(tile_k) is not int or tile_n <= 0 or tile_k != 8:
        raise ValueError("Expected a positive vocab tile and the fixed eight-lane K tile")
    rows, width = hidden_states.shape
    vocab = weight.shape[0]
    x = hidden_states.float()
    out = torch.zeros((rows, vocab), dtype=torch.float32, device=weight.device)
    for row_start in range(0, rows, 4):
        count = min(4, rows - row_start)
        for n_start in range(0, vocab, tile_n):
            n_count = min(tile_n, vocab - n_start)
            acc = torch.zeros((count, tile_n, tile_k), dtype=torch.float32, device=weight.device)
            for k_start in range(0, width, tile_k):
                k_count = min(tile_k, width - k_start)
                x_block = torch.zeros((count, tile_k), dtype=torch.float32, device=weight.device)
                x_block[:, :k_count] = x[row_start : row_start + count, k_start : k_start + k_count]
                w_block = torch.zeros((tile_n, tile_k), dtype=torch.float32, device=weight.device)
                w_block[:n_count, :k_count] = weight[
                    n_start : n_start + n_count, k_start : k_start + k_count
                ].float()
                acc = acc + w_block[None, :, :] * x_block[:, None, :]
            out[row_start : row_start + count, n_start : n_start + n_count] = _reduce8(acc)[:, :n_count]
    return out


def _tiled(hidden_states, weight):
    if hidden_states.is_cuda:
        from vllm_cdna2.models.mistral5_nano import vocab_head_kernel

        return vocab_head_kernel.project(hidden_states, weight)
    return tiled_reference(hidden_states, weight)


def logits(hidden_states, head, mode):
    """Project hidden rows to vocabulary logits while retaining the original fallback."""
    check_mode(mode)
    weight = getattr(head, "weight", None)
    if mode == OFF:
        return _original(hidden_states, weight)
    torch = _check_weight(weight)
    _check_hidden(hidden_states, weight)
    if mode == CACHED_FP32:
        cache = _cached(head, weight)
        return torch.nn.functional.linear(hidden_states.float(), cache)
    if mode == TILED_BF16:
        return _tiled(hidden_states, weight)
    raise AssertionError(mode)
