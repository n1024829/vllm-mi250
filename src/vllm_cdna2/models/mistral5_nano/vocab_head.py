"""Opt-in Nano vocabulary head projections; the original split-head path is default."""

import os

FLAG = "VLLM_CDNA2_NANO_VOCAB_HEAD"
OFF = "off"
CACHED_FP32 = "cached_fp32"
MTP_PREFIX_FP32 = "mtp_prefix_fp32"
MODES = (OFF, CACHED_FP32, MTP_PREFIX_FP32)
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
        raise ValueError(f"Expected {FLAG} in {MODES}")
    return value


def check_mode(mode):
    if mode not in MODES:
        raise ValueError(f"Expected Nano vocab head mode in {MODES}, got {mode!r}")
    return mode


def check_mtp_profile(cfg, tp):
    """Match the ordinary depth-one M worker, including its GDP control."""
    spec = getattr(cfg, "speculative_config", None)
    if (
        tp != 1
        or cfg.num_speculative_tokens != 1
        or getattr(spec, "method", None) != "mtp"
        or getattr(spec, "custom_method", None) != "cdna2_nano_mtp"
        or spec.draft_lm_head_quantization is not None
        or cfg.model_config.max_model_len != 4096
        or cfg.scheduler_config.max_num_batched_tokens != 512
        or cfg.scheduler_config.max_num_seqs != 2
        or os.getenv("VLLM_CDNA2_NANO_4K") != "1"
        or os.getenv("VLLM_CDNA2_NANO_MTP_GRAPH") != "1"
        or os.getenv("VLLM_CDNA2_NANO_MTP_BATCH_GDP") != "1"
        or os.getenv("VLLM_CDNA2_NANO_MTP_ZERO_GRAPH", "0") != "0"
        or os.getenv("VLLM_CDNA2_NANO_INDEX", "scalar") != "scalar"
    ):
        raise ValueError("Nano cached MTP head requires the TP1 depth-one 4096/512 verification profile")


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
        cache.data_ptr(),
        cache.untyped_storage().data_ptr(),
        cache._version,
        tuple(cache.shape),
        cache.dtype,
        cache.device,
        cache.stride(),
    )


def prefix_rows(rows):
    """Cache half the projection tiles, leaving any short final tile uncached."""
    if type(rows) is not int or rows <= 4096:
        raise ValueError("Expected at least two Nano vocabulary tiles")
    return ((rows + 4095) // 4096 // 2) * 4096


def prepare(head, mode, *, available_bytes=None):
    """Prepare the selected derived state once at load without touching the BF16 head."""
    check_mode(mode)
    if mode == OFF:
        return None
    weight = getattr(head, "weight", None)
    torch = _check_weight(weight)
    if hasattr(head, CACHE_ATTR) or hasattr(head, SOURCE_ATTR):
        raise RuntimeError("Nano vocabulary head was already prepared")
    selected = weight[: prefix_rows(len(weight))] if mode == MTP_PREFIX_FP32 else weight
    required = cache_bytes(tuple(selected.shape))
    free = available_bytes if available_bytes is not None else device_free_bytes(weight)
    if free is not None and free < required:
        raise MemoryError(f"Nano cached FP32 head requires {required} bytes; only {free} bytes are available")
    before = (weight.data_ptr(), weight._version)
    try:
        cache = selected.detach().to(dtype=torch.float32, copy=True)
    except (RuntimeError, MemoryError) as exc:
        raise MemoryError(f"Nano cached FP32 head allocation failed for {required} bytes") from exc
    if (
        cache.dtype != torch.float32
        or cache.shape != selected.shape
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


def _cached(head, weight, *, prefix=False):
    import torch

    if CACHE_ATTR not in getattr(head, "_buffers", {}):
        raise RuntimeError("Nano cached FP32 head is missing; recreate the model")
    cache = head._buffers[CACHE_ATTR]
    source = getattr(head, SOURCE_ATTR, None)
    if source is None:
        raise RuntimeError("Nano cached FP32 head metadata is missing")
    rows = prefix_rows(len(weight)) if prefix else len(weight)
    if source != _source(weight, cache, torch):
        raise RuntimeError("Nano cached FP32 head is stale or its source weight changed")
    if (
        cache.dtype != torch.float32
        or cache.shape != (rows, weight.shape[1])
        or cache.device != weight.device
        or not cache.is_contiguous()
        or cache.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
    ):
        raise RuntimeError("Nano cached FP32 head has an incompatible layout")
    return cache


def mtp_cache(model):
    """Both shared modules must come from the same immutable target load."""
    head = model.lm_head
    source = getattr(model.model.embed_tokens, SOURCE_ATTR, None)
    if source is None or source is not getattr(head, SOURCE_ATTR, None):
        raise RuntimeError("Missing or stale Nano MTP vocabulary binding, restart the engine")
    return _cached(head, head.weight, prefix=True)


def receipt(head):
    """Summarise the prepared head state for qualification evidence."""
    weight = getattr(head, "weight", None)
    present = CACHE_ATTR in getattr(head, "_buffers", {})
    cache = head._buffers.get(CACHE_ATTR) if hasattr(head, "_buffers") else None
    source = getattr(head, SOURCE_ATTR, None)
    valid = False
    if present and weight is not None:
        try:
            _cached(head, weight, prefix=cache.shape != weight.shape)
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


def logits(hidden_states, head, mode, *, model=None):
    """Project hidden rows to vocabulary logits while retaining the original fallback."""
    check_mode(mode)
    weight = getattr(head, "weight", None)
    if mode == OFF:
        return _original(hidden_states, weight)
    torch = _check_weight(weight)
    _check_hidden(hidden_states, weight)
    if mode == MTP_PREFIX_FP32:
        if model is None or model.lm_head is not head:
            raise RuntimeError("Expected a shared Nano MTP vocabulary binding")
        cache = mtp_cache(model)
        # Keep the original grouping and one final concatenation. Only the
        # prefix shares FP32 storage. Each suffix tile is converted as needed.
        x = hidden_states.float()
        tiles = (*cache.split(4096), *weight[len(cache) :].split(4096))
        return torch.cat([torch.nn.functional.linear(x, tile.float()) for tile in tiles], -1)
    cache = _cached(head, weight)
    return torch.nn.functional.linear(hidden_states.float(), cache)
