"""Opt-in scheduling probe for the #422 TP1 Nano prefill comparison.

Wrap the diagnostic grouped-512 block, which already delegates every other
width to the ordered stream. Select one width per worker. No serving hook.
The caller supplies validated top-ten IDs and the original ordered projector.
"""

import torch
import triton
import triton.language as tl

from scripts.nano_grouped_repair import compact, estimate, repair_packed
from vllm_cdna2.models.mistral5_nano.ordered_mx import _stream_slot

_OPTIONS = dict(num_stages=1, enable_fp_fusion=False)


@triton.jit
def _sorted_stream(X, W, S, Ids, Y, Slots, K: tl.constexpr, N: tl.constexpr, REPEAT: tl.constexpr):
    # Both tail slot counts divide by 16. The original slot addresses X,
    # expert ID and destination, including W1's ten slots per input row.
    token = tl.load(Slots + 16 * tl.program_id(2) + tl.program_id(0))
    _stream_slot(X, W, S, Ids, Y, token, K, N, REPEAT, 16)


def grouped(x, w, s, ids, y, repeat, routing, *, striped, audit=None):
    """Same estimate, stable compaction and ordered correction in both arms."""
    slots, n = y.shape
    k = x.shape[1]
    blocks = len(routing[1])
    grid = (8, n // 32, triton.cdiv(blocks, 8)) if striped else (blocks, n // 32)
    mask = torch.empty_like(y, dtype=torch.uint8)
    if audit is not None:
        mask.fill_(255)
    es = estimate[grid](
        x, w, s, *routing, y, mask, slots, k, n, repeat, 32, STRIPED=striped, num_warps=2, **_OPTIONS
    )
    if audit is not None:
        audit.estimate(x, w, s, ids, y, repeat, routing, mask, es)
    packed = compact[(slots, n // 128)](mask, n, num_warps=1, **_OPTIONS)
    if audit is not None:
        audit.packed(repeat, mask, packed)
    fix = repair_packed[(slots, n // 8)](x, w, s, ids, y, mask, k, n, repeat, num_warps=1, **_OPTIONS)
    if audit is not None:
        audit.repaired(x, w, s, ids, y, repeat, mask, fix)


def scheduled_block(control, original, ordered, *, width=0, audit=None):
    """Return the control unchanged for off, or intercept one prefill width."""
    if type(width) is not int or width not in (0, 384, 504, 512):
        raise ValueError("Select off (0) or one Nano prefill width")
    if not width:
        return control

    def project(x, w, s, ids, y, mode, *, repeat=1, routing=None):
        k, n = x.shape[1], y.shape[1]
        if (
            mode != "packed"
            or (k, n, repeat) not in ((768, 4096, 10), (4096, 768, 1))
            or x.shape != (width * 10 // repeat, k)
            or y.shape != (width * 10, n)
            or w.shape != (512, n, k // 2)
            or s.shape != (512, n, k // 32)
            or x.dtype != torch.bfloat16
            or y.dtype != x.dtype
            or w.dtype != torch.uint8
            or s.dtype != w.dtype
            or not all(t.device == ids.device and t.is_contiguous() for t in (x, y, w, s))
        ):
            raise ValueError("Expected contiguous TP1 Nano expert operands")
        if width == 512:
            grouped(x, w, s, ids, y, repeat, routing, striped=True, audit=audit)
        else:
            kernel = _sorted_stream[(16, n // 16, ids.numel() // 16)](
                x, w, s, ids, y, routing, k, n, repeat, num_warps=1, **_OPTIONS
            )
            if audit is not None:
                audit.stream(x, w, s, ids, y, repeat, routing, kernel)

    def block(x, ids, gains, up, down, table, scratch, out, *, routing=None, projector=None):
        args = x, ids, gains, up, down, table, scratch, out
        if len(x) != width:
            return control(*args, routing=routing, projector=projector)
        if (
            routing is not None
            or projector != ordered
            or ids.shape != (width, 10)
            or ids.dtype != torch.int32
            or not ids.is_cuda
            or not ids.is_contiguous()
            or torch.cuda.is_current_stream_capturing()
        ):
            raise ValueError("Expected uncaptured Nano prefill with original routes")
        if width == 512:
            from vllm.model_executor.layers.fused_moe.moe_align_block_size import moe_align_block_size

            layout = moe_align_block_size(ids, 32, 512, pad_sorted_ids=True)
        else:
            layout = torch.argsort(ids.flatten(), stable=True)
        if audit is not None:
            audit.start(width, ids, x, gains, layout)
        result = original(*args, routing=layout, projector=project)
        if audit is not None:
            audit.finish(ids, x, gains, out, scratch)
        return result

    return block
