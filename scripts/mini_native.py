"""Private MI210 TP1 full attention experiment. No serving registration."""

import torch
import triton
import triton.language as tl

from scripts.mini_q8_worker import replace, require
from scripts.mini_reader_lab import metadata
from vllm_cdna2.io import save
from vllm_cdna2.kernels.common.attention import parity


@triton.jit
def _native_merge(Parts, Mass, Gate, Sink, Y, Cu, Seq, T, stride_lh, stride_gate, stride_sink):
    # One request. The graph reads the live length on every replay.
    tiles = tl.cdiv(tl.load(Seq), 64)
    parity._split_combine_kernel(
        Parts,
        Mass,
        Gate,
        Sink,
        Y,
        Cu,
        1,
        tiles,
        T,
        stride_lh,
        stride_gate,
        stride_sink,
        H=24,
        D=128,
        GATED=True,
        BLOCK_S=64,
    )


def geometry(q, k, v, bias, gate, sinks, out, table, seq, cu):
    t = len(q)
    require(q.shape == (t, 24, 128) and 1 <= t <= 512 and q.is_contiguous(), "TP1 queries")
    require(k.shape == v.shape and k.shape[2:] == (8, 128) and k.stride(-1) == v.stride(-1) == 1, "TP1 cache")
    require(k.size(1) in (16, 32, 64) and table.size(0) == 1 and table.stride(1) == 1, "TP1 pages")
    require(
        seq.shape == (1,) and cu.shape == (2,) and seq.is_contiguous() and cu.is_contiguous(),
        "Single request",
    )
    require(bias.shape == (t + 128, 24, 1280) and bias.stride(-1) == 1, "TP1 shear")
    require(
        gate.shape == out.shape == (t, 3072) and sinks.shape == (t, 24) and out.is_contiguous(), "TP1 output"
    )
    require(
        gate.stride(1) == sinks.stride(1) == 1
        and all(x.dtype == torch.bfloat16 for x in (q, k, v, bias, gate, sinks, out)),
        "BF16",
    )
    tiles = parity._target_tiles(table.size(1), k.size(1), -1)
    require(parity._partial_bytes(tiles, t, 24, 128) <= parity._PARTIAL_LIMIT, "Scratch limit")
    return tiles


def launch(q, k, v, bias, gate, sinks, out, kw, *, poison=False):
    table, seq, cu = (kw[key] for key in ("block_table", "cache_seqlens", "cu_seqlens_q"))
    tiles = geometry(q, k, v, bias, gate, sinks, out, table, seq, cu)
    t = len(q)
    splits = kw.get("num_splits", 26)
    require(
        1 <= splits <= 128 and kw.get("window", -1) == -1 and not kw.get("is_local", False),
        "Full attention only",
    )
    parts = q.new_empty((tiles * t, 24, 128), dtype=torch.float32)
    if poison:
        parts.fill_(torch.nan)
    mass = q.new_full((24, tiles * t), -torch.inf, dtype=torch.float32)
    reader = parity._rel_attention_kernel[(triton.cdiv(t, 8) * splits, 8, 1)](
        q,
        k,
        v,
        bias,
        parts,
        mass,
        table,
        seq,
        cu,
        kw["softmax_scale"] * parity._LOG2E,
        splits,
        t,
        *q.stride()[:2],
        *k.stride()[:3],
        *v.stride()[:3],
        *bias.stride()[:2],
        *parts.stride()[:2],
        mass.stride(0),
        table.stride(0),
        GROUP=3,
        D=128,
        PAGE=k.size(1),
        E_PAD=1280,
        WINDOW=-1,
        DRAFT=False,
        SPLIT=True,
        BLOCK_Q=8,
        BLOCK_H=4,
        BLOCK_N=64,
        num_warps=4,
        num_stages=1,
        matrix_instr_nonkdim=16,
        enable_fp_fusion=True,
    )
    merge = _native_merge[(t, 24)](
        parts,
        mass,
        gate,
        sinks,
        out,
        cu,
        seq,
        t,
        mass.stride(0),
        gate.stride(0),
        sinks.stride(0),
        num_warps=1,
        enable_fp_fusion=False,
    )
    return reader, merge


def receipts(root):
    cache = {}

    def record(pair):
        if pair not in cache:
            reader, merge = map(metadata, pair)
            require(
                reader["name"] == "_rel_attention_kernel"
                and reader["ops"].get("v_mfma_f32_16x16x16bf16_1k") == 48
                and reader["config"]["matrix_instr_nonkdim"] == 16
                and merge["name"] == "_native_merge",
                "Native kernels",
            )
            for code in (reader, merge):
                save(root / f"native-{code['sha256']}.json", code)
            cache[pair] = [reader["sha256"], merge["sha256"]]
        return cache[pair]

    return record


def install(model, config, root):
    from scripts.mini_q8_worker import install as quality

    record = receipts(root)

    def checked(q, k, v, bias, gate, sinks, out, kw, failure):
        table = kw["block_table"]
        seq = kw["cache_seqlens"].item()
        n = kw["num_actual_tokens"]
        require(0 < n <= seq <= 4096 and kw["cu_seqlens_q"].tolist() == [0, n], "Active positions")
        require(seq <= table.size(1) * k.size(1) <= 8192, "Compact page map")
        result = torch.empty_like(out)
        pair = launch(q, k, v, bias, gate, sinks, result, kw)
        hashes = [record(pair)]
        if n == 1:
            # Exercise the long reservation independently without extending
            # the real history. Poison all unused value partials.
            wide = table.new_full((1, triton.cdiv(262928, k.size(1))), -1)
            wide[:, : table.size(1)] = table
            other = torch.empty_like(out)
            large = launch(q, k, v, bias, gate, sinks, other, dict(kw, block_table=wide), poison=True)
            hashes.append(record(large))
            replace(other, result, failure)
        replace(out, result, failure)
        return hashes

    quality(model, config, root, direct=checked)
