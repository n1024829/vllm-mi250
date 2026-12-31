"""Opt-in Mini TP2 rank-local full decode experiment. No serving registration."""

import torch
from vllm.triton_utils import triton

from vllm_cdna2.kernels.common import attention
from vllm_cdna2.kernels.common.attention import parity
from vllm_cdna2.runtime import profile


@triton.jit(do_not_specialize=["splits", "tokens"])
def _reader_q8v(Q, K, V, Bias, Parts, Mass, Table, Seq, Cu, scale, splits, tokens, stride_lh, stride_table):
    # Inline the installed reference body. K and V are halves of the same
    # [page, 4, 32, 256] cache, transposed into logical token-major order.
    parity._rel_attention_kernel(
        Q,
        K,
        V,
        Bias,
        Parts,
        Mass,
        Table,
        Seq,
        Cu,
        scale,
        splits,
        tokens,
        1536,
        128,
        32768,
        256,
        8192,
        32768,
        256,
        8192,
        15360,
        1280,
        1536,
        128,
        stride_lh,
        stride_table,
        GROUP=3,
        D=128,
        PAGE=32,
        E_PAD=1280,
        WINDOW=-1,
        DRAFT=False,
        SPLIT=True,
        BLOCK_Q=8,
        BLOCK_H=4,
        BLOCK_N=64,
    )


def launch(q, k, v, bias, parts, mass, table, seq, cu, scale, splits):
    """Use only with checked TP2 rank buffers and ordinary or pre-cleared scratch."""
    return _reader_q8v[(splits, 4, len(seq))](
        q,
        k,
        v,
        bias,
        parts,
        mass,
        table,
        seq,
        cu,
        scale * parity._LOG2E,
        splits,
        len(q),
        mass.stride(0),
        table.stride(0),
        num_warps=4,
        num_stages=1,
        matrix_instr_nonkdim=16,
        enable_fp_fusion=True,
    )


def check(
    q,
    k,
    v,
    bias,
    gate,
    sinks,
    out,
    *,
    block_table,
    cache_seqlens,
    cu_seqlens_q,
    max_query_len,
    num_actual_tokens,
    softmax_scale,
    is_local,
    num_splits,
):
    n, t = len(cache_seqlens), len(q)
    if (
        not profile().tuned
        or is_local
        or n not in (1, 2)
        or not 1 <= max_query_len <= 8
        or not 0 < num_actual_tokens <= t <= 16
        or not 1 <= num_splits <= 128
        or softmax_scale != 128**-0.5
    ):
        raise ValueError("Expected Mini rank-local full decode")
    shapes = (
        (q, (t, 12, 128)),
        (k, (len(k), 32, 4, 128)),
        (v, k.shape),
        (bias, (t + 128, 12, 1280)),
        (gate, (t, 1536)),
        (sinks, (t, 12)),
        (out, (t, 1536)),
    )
    if any(x.shape != shape or x.dtype != torch.bfloat16 or x.device != q.device for x, shape in shapes):
        raise ValueError("Invalid BF16 inputs")
    if (
        q.stride() != (1536, 128, 1)
        or bias.stride() != (15360, 1280, 1)
        or not len(k)
        or k.stride() != (32768, 256, 8192, 1)
        or v.stride() != k.stride()
        or v.data_ptr() != k.data_ptr() + 128 * k.element_size()
        or gate.stride(1) != 1
        or sinks.stride(1) != 1
        or not out.is_contiguous()
    ):
        raise ValueError("Invalid Mini rank strides")
    if (
        cache_seqlens.shape != (n,)
        or cu_seqlens_q.shape != (n + 1,)
        or block_table.ndim != 2
        or len(block_table) != n
        or not 1 <= block_table.size(1) <= 8217
        or any(
            x.dtype != torch.int32 or x.device != q.device or not x.is_contiguous()
            for x in (block_table, cache_seqlens, cu_seqlens_q)
        )
    ):
        raise ValueError("Invalid page metadata")


def decode(q, k, v, bias, gate, sinks, out, *, q8=False, **metadata):
    """Return the candidate launch receipt on opt-in. The default uses the live reader.

    As with rel_decode_attention, the caller owns valid page indices, per-request
    query bounds and sequence lengths on every replay. Never select by device data.
    """
    if not isinstance(q8, bool):
        raise ValueError("Explicit Boolean opt-in required")
    if not q8:
        return attention.rel_decode_attention(q, k, v, bias, gate, sinks, out, **metadata)
    check(q, k, v, bias, gate, sinks, out, **metadata)
    table, seq, cu = (metadata[key] for key in ("block_table", "cache_seqlens", "cu_seqlens_q"))
    tiles = parity._target_tiles(table.size(1), 32, -1)
    parts = q.new_zeros((tiles * len(q), 12, 128), dtype=torch.float32)
    mass = q.new_full((12, tiles * len(q)), -float("inf"), dtype=torch.float32)
    receipt = launch(
        q, k, v, bias, parts, mass, table, seq, cu, metadata["softmax_scale"], metadata["num_splits"]
    )
    parity._combine(parts, mass, gate, sinks, out, cu, tiles, True)
    return receipt
