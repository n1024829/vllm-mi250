"""Shared build and offline checks for the optional Mini target reader."""

from cdna2.fusion import replace

# Full-width Mini token strides also apply to views of a subset of KV groups.
# These are offline fixtures only. The live launch passes the tensor strides.
STRIDES = dict(stride_qt=24*128, stride_qh=128, stride_bt=24*1280, stride_bh=1280)
KQ = {"kq16": 16, "kq32": 32}


def kq_strides(page, heads=24):
    # Interleaved [page, KV head, slot, K|V] before the attention view.
    # A head slice retains the parent K stride but has compact FP32 partials.
    return dict(STRIDES, stride_kb=page*8*256, stride_kp=256, stride_kh=page*256,
                stride_ot=heads*128, stride_oh=128)


def specialize(kernel, *, kq=False, specialize_pages=False):
    # Expose the row alignment to the compiler without promising alignment
    # for arbitrary views. Don't specialize on sequence or page-table lengths.
    for name in (kq_strides(32) if kq or specialize_pages else STRIDES):
        kernel = replace(kernel, f"    {name},", f"    {name}: tl.constexpr,")
    if kq:
        # Group the queries of one head together. The same row permutation
        # drives masks, sheared bias, LSE and output addresses.
        kernel = replace(kernel, "q_idx = q0 + rows // BLOCK_H", "q_idx = q0 + rows % BLOCK_Q")
        kernel = replace(kernel, "head = kv_head * GROUP + rows % BLOCK_H",
                         "head = kv_head * GROUP + rows // BLOCK_Q")
        kernel = replace(kernel, "rows % BLOCK_H < GROUP", "rows // BLOCK_Q < GROUP")
        # Put 64 keys on the first axis of the score dot. The wider tile
        # also benefits from distributing the value dot over both axes.
        kernel = replace(kernel, "tl.dot(q, tl.trans(k))", "tl.trans(tl.dot(k, tl.trans(q)))")
        kernel = replace(kernel, "        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)",
                         """        if BLOCK_Q == 16:
            pv = tl.trans(tl.dot(tl.trans(v), tl.trans(p.to(v.dtype))))
        else:
            pv = tl.dot(p.to(v.dtype), v)
        acc = acc * alpha[:, None] + pv""")
    return kernel


def matrix_launch(source, size):
    # Only the derived target readers have the specialized signature.
    anchor = "        num_warps=4 if block_m <= 64 else 8,"
    return replace(source, anchor, anchor + f"""
        **({{"matrix_instr_nonkdim": {size}}} if reader is not _rel_attention_kernel else {{}}),""")


def check_reader(stats, block_q=16, matrix=16, *, original_qk8=False):
    expected = {(16, 16): 64, (16, 32): 32, (8, 32): 24, (8, 16): 32, (4, 16): 16}
    if original_qk8:
        # The original Q @ K.T ordering generates a different instruction stream.
        expected = {(8, 16): 48}
    if (any(stats[k] for k in ("sgpr_spill_count", "vgpr_spill_count", "scratch",
                               "private_segment_fixed_size")) or stats["dots"] != 2
            or stats["mfma"] != expected[block_q, matrix]
            or not stats["instructions"] or not all(f"{matrix}x{matrix}x" in s for s in stats["instructions"])):
        raise ValueError(f"Unexpected Mini reader code generation for Q{block_q} MFMA{matrix} {stats}")
