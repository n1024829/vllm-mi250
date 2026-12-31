# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the Inkling2 attention ops against fp32 references.

The attention reference uses scale-after-add relative bias::

    score(i, j, h) = (q[i, h] . k[j, h] + rel_bias(i, j, h) / scale) * scale
    rel_bias(i, j, h) = rel_logits[i, h, i - j] if 0 <= i - j < rel_extent else 0
"""

import pytest
import torch
from vllm.platforms import current_platform

_cap = current_platform.get_device_capability() if current_platform.is_cuda() else None
_sm100 = _cap is not None and _cap.major in (10, 11)
_is_rocm = current_platform.is_rocm()
requires_sm100 = pytest.mark.skipif(not _sm100, reason="tml_fa4 sheared relative bias requires SM100/SM110")
_rocm_triton = _is_rocm and (
    current_platform.is_device_capability(90) or current_platform.is_device_capability(95)
)
_gfx950 = _is_rocm and current_platform.is_device_capability(95)
requires_rocm = pytest.mark.skipif(not _rocm_triton, reason="ROCm Triton attention requires gfx90a or gfx950")
requires_rel_attention = pytest.mark.skipif(
    not (_sm100 or _rocm_triton),
    reason="relative attention requires SM100/SM110, gfx90a or gfx950",
)

HEAD_DIM = 128
REL_EXTENT = 1024
SCENARIOS = {
    "prefill": [(1500, 1500), (37, 37), (300, 300)],
    "chunked_prefill": [(200, 1700), (64, 64), (513, 2100)],
    "decode": [(1, 1), (1, 900), (1, 3000), (1, 1025)],
    # Requests without queries or keys between others.
    "empty_requests": [(1, 900), (0, 0), (1, 3000), (0, 0)],
}


def shear_rel_logits(rel_logits, seqs, tile, is_local):
    """Torch reference of the sheared layout `attention_prologue` writes.

    Token `i` of a request with `past` cached keys sits in a tile of
    `tile` query tokens whose key blocks end at `n_max`; column `c` holds
    key `c + (n_max - 10) * 128`, padded with -inf right of the diagonal and
    -inf (window) or 0 past the extent (also for keys before the sequence,
    which no kernel reads).
    """
    tokens, heads, extent = rel_logits.shape
    out = rel_logits.new_full((tokens + 128, heads, extent + 256), float("nan"))
    cols = torch.arange(extent + 256, device=rel_logits.device)
    start = 0
    for q_len, kv_len in seqs:
        idx = torch.arange(q_len, device=rel_logits.device)
        pos = kv_len - q_len + idx
        tile_end = ((idx // tile + 1) * tile).clamp(max=q_len)
        n_max = (kv_len - q_len + tile_end + 127) // 128
        dist = pos[:, None] - (cols[None] + (n_max[:, None] - 10) * 128)
        valid = (dist >= 0) & (dist < extent)
        rel = rel_logits[start : start + q_len]
        vals = rel.gather(2, dist.clamp(0, extent - 1)[:, None].expand(-1, heads, -1))
        pad = torch.where((dist < 0) | is_local, float("-inf"), 0.0).to(rel_logits.dtype)
        out[start : start + q_len] = torch.where(valid[:, None], vals, pad[:, None])
        start += q_len
    return out


def _ref_attention(q, key_cache, value_cache, rel_logits, seqs, block_table, scale, window_left):
    num_heads = q.shape[1]
    num_kv_heads = key_cache.shape[2]
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    lse = torch.empty(q.shape[:2], dtype=torch.float32, device=q.device)
    start = 0
    for i, (q_len, kv_len) in enumerate(seqs):
        blocks = block_table[i].long()
        k, v = (
            cache[blocks].flatten(0, 1)[:kv_len].float().repeat_interleave(num_heads // num_kv_heads, dim=1)
            for cache in (key_cache, value_cache)
        )
        qpos = torch.arange(kv_len - q_len, kv_len, device=q.device)
        dist = qpos[:, None] - torch.arange(kv_len, device=q.device)[None]
        rel = rel_logits[start : start + q_len].float().transpose(0, 1)
        idx = dist.clamp(0, REL_EXTENT - 1).expand(num_heads, -1, -1)
        bias = rel.gather(2, idx).masked_fill(~((dist >= 0) & (dist < REL_EXTENT)), 0)
        qk = torch.einsum("qhd,khd->hqk", q[start : start + q_len].float(), k)
        scores = (qk + bias / scale) * scale
        mask = dist < 0
        if window_left is not None:
            mask |= dist > window_left
        scores.masked_fill_(mask, float("-inf"))
        lse[start : start + q_len] = scores.logsumexp(-1).T
        out[start : start + q_len] = torch.einsum("hqk,khd->qhd", scores.softmax(-1), v)
        start += q_len
    return out, lse


@requires_rel_attention
@pytest.mark.parametrize(
    "num_heads,num_kv_heads,block_size,window_left,scenario",
    [
        (12, 2, 16, None, "prefill"),
        (48, 8, 16, None, "prefill"),
        pytest.param(3, 1, 16, None, "prefill", marks=requires_rocm),
        pytest.param(3, 1, 128, REL_EXTENT - 1, "chunked_prefill", marks=requires_rocm),
        pytest.param(3, 1, 16, None, "decode", marks=requires_rocm),
        (12, 2, 128, REL_EXTENT - 1, "prefill"),
        (12, 2, 128, None, "chunked_prefill"),
        (48, 8, 16, REL_EXTENT - 1, "chunked_prefill"),
        (48, 8, 128, None, "chunked_prefill"),
        (12, 2, 16, None, "decode"),
        (48, 8, 128, REL_EXTENT - 1, "decode"),
        pytest.param(48, 8, 16, None, "empty_requests", marks=requires_rocm),
        pytest.param(48, 8, 16, REL_EXTENT - 1, "empty_requests", marks=requires_rocm),
    ],
)
# FA4's KV splits and split scheduler: ROCm's Triton kernel takes neither.
@pytest.mark.parametrize(
    "num_splits,use_scheduler",
    [(1, False)] if _is_rocm else [(1, True), (8, True), (8, False), (32, False)],
)
@torch.inference_mode()
def test_inkling2_rel_attention(
    num_heads,
    num_kv_heads,
    block_size,
    window_left,
    scenario,
    num_splits,
    use_scheduler,
):
    torch.manual_seed(0)
    device = "cuda"
    seqs = SCENARIOS[scenario]
    q_lens = [q_len for q_len, _ in seqs]
    num_tokens = sum(q_lens)
    max_blocks = -(-max(kv_len for _, kv_len in seqs) // block_size)
    num_blocks = len(seqs) * max_blocks + 1

    # Packed [blocks, kv_heads, block_size, 2 * D] cache split like
    # InklingAttention._split_kv_cache; q/k are L2-normalized as in the model.
    kv = torch.randn(num_blocks, block_size, num_kv_heads, 2 * HEAD_DIM, device=device)
    kv[..., :HEAD_DIM] = torch.nn.functional.normalize(kv[..., :HEAD_DIM], dim=-1) * 2
    kv = kv.bfloat16().transpose(1, 2)
    key_cache, value_cache = kv.transpose(1, 2).split(HEAD_DIM, dim=-1)
    block_table = (
        (torch.randperm(num_blocks - 1, device=device) + 1)[: len(seqs) * max_blocks]
        .view(len(seqs), max_blocks)
        .int()
    )
    q = torch.randn(num_tokens, num_heads, HEAD_DIM, device=device)
    q = (torch.nn.functional.normalize(q, dim=-1) * 3).bfloat16()
    rel_logits = torch.randn(num_tokens, num_heads, REL_EXTENT, device=device, dtype=torch.bfloat16)
    cu_seqlens_q = torch.tensor(
        [0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32, device=device
    )
    seqused_k = torch.tensor([kv_len for _, kv_len in seqs], dtype=torch.int32, device=device)
    scale = HEAD_DIM**-0.5
    rel_in = shear_rel_logits(rel_logits, seqs, 128, window_left is not None)
    out = torch.empty(q.shape, device=device)
    lse = torch.empty(q.shape[1::-1], device=device)

    if _is_rocm:
        from vllm_cdna2.kernels.common.attention import rel_attention

        rel_attention(
            q,
            key_cache,
            value_cache,
            block_table=block_table,
            cache_seqlens=seqused_k,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max(q_lens),
            softmax_scale=scale,
            window=-1 if window_left is None else window_left,
            sheared_bias=rel_in,
            out=out,
            lse=lse,
        )
    else:
        from vllm.models.inkling.nvidia.ops.fa4_rel_attention import bucket_max_seqlen_q
        from vllm.models.inkling2.nvidia.ops.attention import (
            _INKLING2_FA4_REL_ATTENTION_KERNEL,
        )

        _INKLING2_FA4_REL_ATTENTION_KERNEL(
            q,
            key_cache,
            value_cache,
            block_table=block_table,
            cache_seqlens=seqused_k,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=bucket_max_seqlen_q(max(q_lens)),
            softmax_scale=scale,
            window_size=(-1, -1) if window_left is None else (window_left, 0),
            sheared_bias=rel_in,
            num_splits=num_splits,
            use_scheduler=use_scheduler,
            out=out,
            lse=lse,
        )
    lse = lse.t()

    ref_out, ref_lse = _ref_attention(
        q, key_cache, value_cache, rel_logits, seqs, block_table, scale, window_left
    )
    assert lse.shape == (num_tokens, num_heads) and lse.dtype == torch.float32
    torch.testing.assert_close(out, ref_out, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(lse, ref_lse, atol=1e-4, rtol=1e-5)


@requires_rel_attention
@pytest.mark.parametrize(
    "num_heads,num_kv_heads,window_left",
    [
        (12, 2, None),
        (6, 1, REL_EXTENT - 1),
        (12, 2, REL_EXTENT - 1),
        pytest.param(3, 1, None, marks=requires_rocm),
        pytest.param(3, 1, REL_EXTENT - 1, marks=requires_rocm),
    ],
)
@pytest.mark.parametrize(
    "query_lens,kv_lens",
    [
        ([1], [5000]),
        ([1] * 4, [1, 200, 1025, 3000]),
        ([2, 1, 2], [2, 1500, 2100]),
        ([8, 8, 3], [8, 1500, 2100]),
    ],
)
@pytest.mark.parametrize("block_size,num_splits", [(128, 1), (128, 9), (128, 64), (16, 9), (64, 9)])
@torch.inference_mode()
def test_inkling2_rel_decode_attention(
    num_heads, num_kv_heads, window_left, query_lens, kv_lens, block_size, num_splits
):
    """Decode and verify on the Gluon kernel (ROCm: the Triton kernel) match
    the reference, gate and sink included, with and without split-KV."""
    from vllm_cdna2.kernels.common.attention import rel_decode_attention

    torch.manual_seed(0)
    device = "cuda"
    seqs = list(zip(query_lens, kv_lens))
    num_tokens = sum(query_lens)
    max_blocks = -(-max(kv_lens) // block_size)
    num_blocks = len(seqs) * max_blocks + 1
    # The model's [blocks, block_size, kv_heads, (K | V)] cache layout.
    kv = torch.randn(num_blocks, block_size, num_kv_heads, 2 * HEAD_DIM, device=device)
    kv[..., :HEAD_DIM] = torch.nn.functional.normalize(kv[..., :HEAD_DIM], dim=-1) * 2
    key_cache, value_cache = kv.bfloat16().split(HEAD_DIM, dim=-1)
    block_table = (torch.randperm(num_blocks - 1, device=device) + 1).view(len(seqs), max_blocks).int()
    q = torch.randn(num_tokens, num_heads, HEAD_DIM, device=device)
    q = (torch.nn.functional.normalize(q, dim=-1) * 3).bfloat16()
    rel_logits = torch.randn(num_tokens, num_heads, REL_EXTENT, device=device, dtype=torch.bfloat16)
    width = num_heads * HEAD_DIM
    proj = torch.randn(num_tokens + 1, width + num_heads + 4, device=device).bfloat16()
    gate, sinks = proj[:, :width], proj[:, width : width + num_heads]
    cu_seqlens_q = torch.tensor(
        [0, *torch.tensor(query_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    seqused_k = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    scale = HEAD_DIM**-0.5
    # One padding token, which must come out zero.
    q_in = torch.cat([q, q[:1]])
    rel_in = shear_rel_logits(rel_logits, seqs, 128, window_left is not None)
    out = torch.full_like(gate, float("nan"))
    rel_decode_attention(
        q_in,
        key_cache,
        value_cache,
        rel_in,
        gate,
        sinks,
        out,
        block_table=block_table,
        cache_seqlens=seqused_k,
        cu_seqlens_q=cu_seqlens_q,
        max_query_len=max(query_lens),
        num_actual_tokens=num_tokens,
        softmax_scale=scale,
        is_local=window_left is not None,
        num_splits=num_splits,
    )

    ref_out, ref_lse = _ref_attention(
        q, key_cache, value_cache, rel_logits, seqs, block_table, scale, window_left
    )
    gate, sinks = gate[:num_tokens].float(), sinks[:num_tokens].float()
    expected = ref_out.view(num_tokens, -1) * torch.sigmoid(gate)
    expected *= torch.sigmoid(ref_lse - sinks).repeat_interleave(HEAD_DIM, dim=1)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out[:num_tokens].float(), expected, atol=1e-2, rtol=1e-2)
    assert (out[num_tokens:] == 0).all()


@requires_rel_attention
@pytest.mark.parametrize("is_local", [False, True])
@pytest.mark.parametrize("num_splits", [1, 9])
@torch.inference_mode()
def test_inkling2_decode_attention_after_prologue(is_local, num_splits):
    """Back to back under PDL (CUDA graph replay), the decode kernel loads
    cached keys while the prologue still writes the new ones: it must match a
    run with the two launches serialized. (ROCm has no PDL: this checks the
    graph replay.)"""
    from vllm_cdna2.kernels.common.attention import rel_decode_attention
    from vllm_cdna2.models.inkling2.backend.ops.sconv import attention_prologue, shift_rel_proj

    torch.manual_seed(0)
    device = "cuda"
    heads, kv_heads, d_rel, page = 12, 2, 16, 128
    q_lens, kv_lens = [8, 1], [3000, 300]
    num_reqs, num_tokens = len(q_lens), sum(q_lens)
    max_blocks = -(-max(kv_lens) // page)
    req = torch.arange(num_reqs, device=device).repeat_interleave(torch.tensor(q_lens, device=device))
    cu_seqlens_q = torch.tensor([0, *q_lens], device=device).cumsum(0).int()
    seq_lens = torch.tensor(kv_lens, dtype=torch.int32, device=device)
    pos = seq_lens[req] - cu_seqlens_q[1:][req] + torch.arange(num_tokens).to(device)
    kv = torch.randn(num_reqs * max_blocks + 1, page, kv_heads, 2 * HEAD_DIM)
    kv = kv.to(device, torch.bfloat16)
    key_cache, value_cache = kv.split(HEAD_DIM, dim=-1)
    block_table = (torch.randperm(kv.shape[0] - 1, device=device) + 1).int()
    block_table = block_table.view(num_reqs, max_blocks)
    kv_slots = block_table[req, pos // page].long() * page + pos % page
    # Paged short-conv state: 4 positions per block, distinct blocks per request.
    conv_blocks = max(kv_lens) // 4 + 1
    conv_cache = torch.randn(num_reqs * conv_blocks + 1, kv_heads, 4, 1024)
    conv_cache = conv_cache.to(device, torch.bfloat16)
    conv_table = torch.arange(1, num_reqs * conv_blocks + 1, device=device).int()
    conv_table = conv_table.view(num_reqs, conv_blocks)
    conv_slots = conv_table[req, pos // 4].long() * 4 + pos % 4
    width = heads * (2 * HEAD_DIM + d_rel + 1)
    proj = torch.randn(num_tokens, width, device=device).bfloat16()
    q = proj[:, : heads * HEAD_DIM].view(num_tokens, heads, HEAD_DIM)
    r = proj[:, heads * HEAD_DIM : heads * (HEAD_DIM + d_rel)]
    gate = proj[:, heads * (HEAD_DIM + d_rel) : -heads]
    k, v = gate[:, : kv_heads * HEAD_DIM], gate[:, -kv_heads * HEAD_DIM :]
    sinks = proj[:, -heads:]
    conv_weight = torch.randn(kv_heads * HEAD_DIM, 4, device=device).bfloat16()
    rel_proj = torch.randn(d_rel, REL_EXTENT, device=device).bfloat16()
    rel_proj = shift_rel_proj(rel_proj, is_local)
    clipped_q = torch.empty_like(q)
    rel = q.new_empty(num_tokens + 128, heads, REL_EXTENT + 256)
    out = torch.empty(gate.shape, device=device, dtype=torch.bfloat16)
    kv_init, conv_init = kv.clone(), conv_cache.clone()

    def run():
        attention_prologue(
            q,
            r.view(num_tokens, heads, d_rel),
            k,
            v,
            q.new_ones(heads, HEAD_DIM),
            q.new_ones(heads, d_rel),
            None,
            rel_proj,
            conv_weight,
            conv_weight,
            None,
            None,
            conv_cache,
            pos,
            conv_table,
            req.int(),
            conv_slots,
            cu_seqlens_q[req],
            key_cache,
            value_cache,
            kv_slots,
            clipped_q,
            rel,
            cu_seqlens_q,
            seq_lens,
            clip_threshold=22.6,
            rel_threshold=8.0,
            norm_eps=1e-6,
        )
        if sync:
            torch.accelerator.synchronize()
        rel_decode_attention(
            clipped_q,
            key_cache,
            value_cache,
            rel,
            gate,
            sinks,
            out,
            block_table=block_table,
            cache_seqlens=seq_lens,
            cu_seqlens_q=cu_seqlens_q,
            max_query_len=max(q_lens),
            num_actual_tokens=num_tokens,
            softmax_scale=HEAD_DIM**-0.5,
            is_local=is_local,
            num_splits=num_splits,
        )

    sync = True
    run()
    expected = out.clone()
    sync = False
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    for _ in range(3):
        kv.copy_(kv_init)
        conv_cache.copy_(conv_init)
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)


@requires_rel_attention
@pytest.mark.parametrize("is_local", [False, True])
@pytest.mark.parametrize("num_splits", [1, 9])
@pytest.mark.parametrize("page", [16, 64])
@torch.inference_mode()
def test_inkling2_decode_graph_replays_smaller_batch(is_local, num_splits, page):
    """A full CUDA graph captured on a decode batch replays a smaller one as
    the runner pads it: the requests after the last real one have no queries,
    and the tokens after the last real one (NaN here) come out zero."""
    from vllm_cdna2.kernels.common.attention import rel_decode_attention

    torch.manual_seed(0)
    device = "cuda"
    heads, kv_heads, max_reqs, max_tokens = 12, 2, 4, 8
    max_blocks = -(-3000 // page)
    kv = torch.randn(max_reqs * max_blocks + 1, page, kv_heads, 2 * HEAD_DIM)
    key_cache, value_cache = kv.to(device, torch.bfloat16).split(HEAD_DIM, dim=-1)
    block_table = (torch.randperm(kv.shape[0] - 1, device=device) + 1).int()
    block_table = block_table.view(max_reqs, max_blocks)
    width = heads * HEAD_DIM
    q = torch.empty(max_tokens, heads, HEAD_DIM, device=device, dtype=torch.bfloat16)
    rel = q.new_empty(max_tokens + 128, heads, REL_EXTENT + 256)
    proj = q.new_empty(max_tokens, width + heads)
    gate, sinks = proj[:, :width], proj[:, width:]
    out = q.new_empty(max_tokens, width)
    cu_seqlens_q = torch.empty(max_reqs + 1, dtype=torch.int32, device=device)
    seq_lens = torch.empty(max_reqs, dtype=torch.int32, device=device)

    def run():
        rel_decode_attention(
            q,
            key_cache,
            value_cache,
            rel,
            gate,
            sinks,
            out,
            block_table=block_table,
            cache_seqlens=seq_lens,
            cu_seqlens_q=cu_seqlens_q,
            max_query_len=2,
            num_actual_tokens=max_tokens,
            softmax_scale=HEAD_DIM**-0.5,
            is_local=is_local,
            num_splits=num_splits,
        )

    def load(seqs, stale_seq_len):
        """Fill the buffers with a batch, padded as the runner pads it."""
        num_tokens = sum(q_len for q_len, _ in seqs)
        q.fill_(float("nan"))
        proj.fill_(float("nan"))
        rel.fill_(float("nan"))
        q[:num_tokens] = torch.randn(num_tokens, heads, HEAD_DIM)
        proj[:num_tokens] = torch.randn(num_tokens, width + heads)
        rel_logits = torch.randn(num_tokens, heads, REL_EXTENT).to(rel)
        rel[: num_tokens + 128] = shear_rel_logits(rel_logits, seqs, 128, is_local)
        starts = torch.tensor([0, *[q_len for q_len, _ in seqs]]).cumsum(0)
        cu_seqlens_q.fill_(num_tokens)
        cu_seqlens_q[: len(starts)] = starts
        seq_lens.fill_(stale_seq_len)
        seq_lens[: len(seqs)] = torch.tensor([kv_len for _, kv_len in seqs])
        out.fill_(float("nan"))
        return num_tokens

    load([(2, 3000), (2, 900), (2, 1025), (2, 2)], 0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    # Padding requests keep the previous batch's KV lengths.
    for seqs, stale in (([(2, 2100), (1, 300)], 1025), ([(1, 1)], 2100)):
        num_tokens = load(seqs, stale)
        run()
        expected = out.clone()
        out.fill_(float("nan"))
        graph.replay()
        torch.testing.assert_close(out, expected, atol=0, rtol=0)
        assert not out[:num_tokens].isnan().any()
        assert (out[num_tokens:] == 0).all()


@pytest.mark.skipif(
    not (current_platform.is_cuda() or _rocm_triton),
    reason="gate_sink requires CUDA or ROCm Triton",
)
@pytest.mark.parametrize("num_tokens", [1, 300])
def test_gate_sink(num_tokens):
    from vllm_cdna2.kernels.common.attention import gate_sink

    torch.manual_seed(0)
    num_heads, head_dim = 12, 128
    width = num_heads * head_dim
    output = torch.randn(num_tokens, num_heads, head_dim, device="cuda")
    # gate and sinks are strided column slices of a fused projection.
    proj = torch.randn(num_tokens, width + num_heads + 4, device="cuda").bfloat16()
    gate, sinks = proj[:, :width], proj[:, width : width + num_heads]
    lse = (torch.randn(num_heads, num_tokens, device="cuda") * 5).t()

    actual = torch.empty(gate.shape, device=gate.device, dtype=torch.bfloat16)
    gate_sink(output, gate, lse, sinks, actual)

    scale = torch.sigmoid(lse - sinks.float()).repeat_interleave(head_dim, dim=1)
    expected = output.view(num_tokens, -1) * torch.sigmoid(gate.float()) * scale
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual.float(), expected, atol=1e-2, rtol=1e-2)


@requires_rel_attention
@pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("page,tail", [(16, -1), (16, 0), (16, 1), (64, -1), (64, 0), (64, 1)])
@torch.inference_mode()
def test_live_split_boundary(local, page, tail, monkeypatch):
    from vllm_cdna2.kernels.common.attention import attention as op

    heads, kv_heads = 24, 8

    def plan(rows, length=1):
        return op.plan_decode_attention(local, rows, length, heads, kv_heads, REL_EXTENT)

    first = plan(1)
    rows = next(i for i in range(2, 257) if plan(i) != first)
    second = plan(rows)
    prefill = next(i for i in range(2, 129) if plan(rows, i) == 0)
    torch.manual_seed(811)
    target = 1024 + tail
    n = (target + page - 1) // page
    kv = torch.randn(rows * n, page, kv_heads, 2 * HEAD_DIM, device="cuda").bfloat16()
    k, v = kv.split(HEAD_DIM, dim=-1)
    table = torch.randperm(rows * n, device="cuda").int().view(rows, n)
    q = torch.randn(rows + prefill, heads, HEAD_DIM, device="cuda").bfloat16()
    rel = torch.randn(len(q), heads, REL_EXTENT, device="cuda").bfloat16()
    gate = torch.randn(len(q), heads * HEAD_DIM, device="cuda").bfloat16()
    sink = torch.randn(len(q), heads, device="cuda").bfloat16()
    scale = HEAD_DIM**-0.5
    window = REL_EXTENT - 1 if local else None
    partials = []
    original = op._combine

    def collect(o, lse, *args):
        splits = args[-2]
        partials.append(
            (
                o.view(splits, -1, heads, HEAD_DIM)[:, 0].clone(),
                lse.reshape(heads, splits, -1)[:, :, 0].clone(),
            )
        )
        return original(o, lse, *args)

    monkeypatch.setattr(op, "_combine", collect)

    def run(count, size, splits):
        seqs = [(1, target)] + [(size, page + size)] * (count - 1)
        nt = sum(s[0] for s in seqs)
        starts = torch.tensor([0, *[s[0] for s in seqs]], device="cuda").cumsum(0).int()
        opts = dict(
            block_table=table[:count],
            cu_seqlens_q=starts,
            num_actual_tokens=nt,
            cache_seqlens=torch.tensor([s[1] for s in seqs], device="cuda", dtype=torch.int32),
            softmax_scale=scale,
        )
        result = torch.empty_like(gate[:nt])
        args = (q[:nt], k, v, shear_rel_logits(rel[:nt], seqs, 128, local), gate[:nt], sink[:nt], result)
        if splits:
            op.rel_decode_attention(*args, **opts, max_query_len=size, is_local=local, num_splits=splits)
        else:
            op.gated_rel_attention(*args, **opts, max_seqlen_q=size, window=window or -1)
        ref, lse = _ref_attention(q[:1], k, v, rel[:1], seqs[:1], table[:1], scale, window)
        expected = ref.flatten(1) * gate[:1].float().sigmoid()
        expected *= (lse - sink[:1].float()).sigmoid().repeat_interleave(HEAD_DIM, 1)
        torch.testing.assert_close(result[:1].float(), expected, atol=0.01, rtol=0.01)
        return result[0].view(torch.int16)

    solo = run(1, 1, first)
    fixed = run(rows, 1, first)
    mixed = run(rows, 1, second)
    control = run(1, 1, second)
    teacher = run(rows, prefill, 0)
    print(
        dict(
            cus=op.num_compute_units(),
            rows=rows,
            rel_decode_attention=[first, second],
            gated_rel_attention=prefill,
            changed=int((solo != mixed).sum()),
            prefill_changed=int((solo != teacher).sum()),
        )
    )
    for a, b in ((0, 1), (2, 3)):
        for old, new in zip(partials[a], partials[b]):
            changed = (old.view(torch.int32) != new.view(torch.int32)).nonzero()
            assert not len(changed), ("fixed split partial or LSE", changed[0])
    assert torch.equal(solo, fixed) and torch.equal(mixed, control)
    assert torch.equal(solo, mixed), ("split combine changed", (solo != mixed).nonzero()[0])
    if getattr(op, "MINI_PARITY", False):
        assert len(partials) == 5 and torch.equal(solo, teacher)
        for other in partials[1:]:
            for left, right in zip(partials[0], other, strict=True):
                assert torch.equal(left.view(torch.int32), right.view(torch.int32))


@requires_rocm
@pytest.mark.parametrize("page", [16, 64])
@pytest.mark.parametrize(
    "length,queries,indices,local",
    [
        (144, 144, (0, 127, 128, 131, 132, 143), False),
        (832, 1, (0,), True),
        (833, 1, (0,), True),
        (2049, 17, (0, 1, 15, 16), True),
        (2049, 17, (0, 1, 15, 16), False),
    ],
)
@torch.inference_mode()
def test_mini_attention_rows(page, length, queries, indices, local):
    """Teacher, incremental, and eight-token DSpark verification with identical inputs."""
    from vllm_cdna2.kernels.common.attention import attention as op

    torch.manual_seed(71)
    heads, kv_heads = 24, 8
    pages = (length + page - 1) // page
    scale = HEAD_DIM**-0.5
    window = REL_EXTENT - 1 if local else -1

    def rand(*shape):
        return (torch.randn(*shape, device="cuda") * 0.4).bfloat16()

    def idx(data):
        return torch.tensor(data, device="cuda", dtype=torch.int32)

    table = torch.randperm(pages, device="cuda").int()[None]
    q = rand(queries, heads, HEAD_DIM)
    gate, sink = rand(queries, heads * HEAD_DIM), rand(queries, heads)
    rel = rand(queries, heads, REL_EXTENT)
    k, v = rand(pages, page, kv_heads, 2 * HEAD_DIM).split(HEAD_DIM, dim=-1)
    if length in (832, 833):
        for x in (q, k, v, gate, sink, rel):
            x.zero_()
        v[table[0, -1].long(), (length - 1) % page].fill_(1)
        rel[:, :, 0] = -0.171875

    def run(first, end, splits):
        n = end - first
        stop = length - queries + end
        seqs = [(n, stop)]
        bias = shear_rel_logits(rel[first:end], seqs, 128, local)
        args = dict(
            block_table=table, cache_seqlens=idx([stop]), cu_seqlens_q=idx([0, n]), softmax_scale=scale
        )
        inputs = (q[first:end], k, v)
        y = torch.empty_like(gate[first:end])
        full = (*inputs, bias, gate[first:end], sink[first:end], y)
        if splits:
            op.rel_decode_attention(
                *full, **args, max_query_len=n, num_actual_tokens=n, is_local=local, num_splits=splits
            )
        else:
            op.gated_rel_attention(*full, **args, max_seqlen_q=n, num_actual_tokens=n, window=window)
        raw = torch.empty_like(q[first:end], dtype=torch.float32)
        lse = torch.empty((heads, n), device="cuda")
        op.rel_attention(*inputs, **args, sheared_bias=bias, window=window, max_seqlen_q=n, out=raw, lse=lse)
        expected, log_mass = _ref_attention(
            *inputs, rel[first:end], seqs, table, scale, window if local else None
        )
        torch.testing.assert_close(raw, expected, atol=0.005, rtol=0.005)
        torch.testing.assert_close(lse.T, log_mass, atol=0.001, rtol=0.001)
        expected = expected.flatten(1) * gate[first:end].float().sigmoid()
        expected *= (log_mass - sink[first:end].float()).sigmoid().repeat_interleave(HEAD_DIM, 1)
        torch.testing.assert_close(y.float(), expected, atol=0.005, rtol=0.005)
        return raw.view(torch.int32), lse.T.view(torch.int32), y.view(torch.int16)

    teacher = run(0, queries, 0)
    for i in indices:
        for s in (13, 17):
            for size in {1, min(i + 1, 8)}:
                actual = run(i + 1 - size, i + 1, s)
                if getattr(op, "MINI_PARITY", False):
                    for a, b in zip(teacher, actual, strict=True):
                        assert torch.equal(a[i], b[-1]), (page, length, i, s, size)
                    if length == 833:
                        assert torch.all(actual[-1].view(torch.bfloat16) == 0.0005035400390625)


@requires_rocm
@pytest.mark.parametrize("local", [False, True])
@torch.inference_mode()
def test_bounded_prefill_multiple_conversations(local, monkeypatch):
    """Mixed decode/prefill, zero-length and padded-tail conversations match the reference."""
    from vllm_cdna2.kernels.common.attention import attention as op

    if not hasattr(op, "_bounded_prefill"):
        pytest.skip("requires the Mini parity reader")
    torch.manual_seed(361)
    device = "cuda"
    heads, kv_heads, page = 24, 8, 64
    scale = HEAD_DIM**-0.5
    seqs = [(3, 300), (0, 0), (200, 900), (180, 500)]
    q_lens = [q_len for q_len, _ in seqs]
    actual, total = sum(q_lens), 512
    max_blocks = -(-max(kv_len for _, kv_len in seqs) // page)
    count_blocks = len(seqs) * max_blocks + 1
    kv = torch.randn(count_blocks, page, kv_heads, 2 * HEAD_DIM, device=device)
    kv[..., :HEAD_DIM] = torch.nn.functional.normalize(kv[..., :HEAD_DIM], dim=-1) * 2
    key_cache, value_cache = kv.bfloat16().split(HEAD_DIM, dim=-1)
    block_table = (torch.randperm(count_blocks - 1, device=device) + 1).view(len(seqs), max_blocks).int()
    q = (torch.randn(total, heads, HEAD_DIM, device=device) * 0.4).bfloat16()
    rel_logits = (torch.randn(actual, heads, REL_EXTENT, device=device) * 0.4).bfloat16()
    gate = (torch.randn(total, heads * HEAD_DIM, device=device) * 0.4).bfloat16()
    sinks = (torch.randn(total, heads, device=device) * 0.4).bfloat16()
    q[actual:] = float("nan")
    gate[actual:] = float("nan")
    sinks[actual:] = float("nan")
    rel_in = q.new_full((total + 128, heads, REL_EXTENT + 256), float("nan"))
    rel_in[: actual + 128] = shear_rel_logits(rel_logits, seqs, 128, local)
    cu_seqlens_q = torch.tensor(
        [0, *torch.tensor(q_lens).cumsum(0).tolist()], dtype=torch.int32, device=device
    )
    cache_seqlens = torch.tensor([kv_len for _, kv_len in seqs], dtype=torch.int32, device=device)
    window = REL_EXTENT - 1 if local else -1

    tiles = op._target_tiles(block_table.shape[1], key_cache.shape[1], window)
    per_row = op._partial_bytes(tiles, 1, heads // kv_heads, HEAD_DIM)
    # One conversation spans more than 128 query rows, so it is chunked.
    monkeypatch.setattr(op, "_PARTIAL_LIMIT", per_row * 160)

    ref, lse = _ref_attention(
        q[:actual],
        key_cache,
        value_cache,
        rel_logits,
        seqs,
        block_table,
        scale,
        window if local else None,
    )
    expected = ref.flatten(1) * gate[:actual].float().sigmoid()
    expected *= (lse - sinks[:actual].float()).sigmoid().repeat_interleave(HEAD_DIM, dim=1)

    result = torch.full_like(gate, float("nan"))
    op.gated_rel_attention(
        q,
        key_cache,
        value_cache,
        rel_in,
        gate,
        sinks,
        result,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max(q_lens),
        num_actual_tokens=total,
        softmax_scale=scale,
        window=window,
    )
    torch.testing.assert_close(result[:actual].float(), expected, atol=1e-2, rtol=1e-2)
    assert (result[actual:] == 0).all()

    result.fill_(float("nan"))
    op.rel_decode_attention(
        q,
        key_cache,
        value_cache,
        rel_in,
        gate,
        sinks,
        result,
        block_table=block_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_query_len=max(q_lens),
        num_actual_tokens=total,
        softmax_scale=scale,
        is_local=local,
        num_splits=1,
    )
    torch.testing.assert_close(result[:actual].float(), expected, atol=1e-2, rtol=1e-2)
    assert (result[actual:] == 0).all()


pytestmark = pytest.mark.architecture
