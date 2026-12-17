"""Compile and replay Mistral Quark MXFP4 on CPU with no model or GPU runtime."""
import argparse
import ast
import hashlib
import os
from pathlib import Path
import re
import tempfile
from unittest.mock import patch

import numpy as np
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2 import ml4, ml4_probe, packed, packed_ops, quark, quark_ops
from cdna2.io import save, sha
from cdna2.reference import e2m1
from fusion_compile import inspect, text_section
from fusion_reference import bf, nearest, unpack

TARGET = GPUTarget("hip", "gfx90a", 64)
VARIANTS = ml4_probe.VARIANTS
ACTIVATION_WIDTHS = (96, 384, 6144)


def extract_kernels(root, sources):
    ns = dict(__name__="offline_ml4", triton=triton, tl=tl)
    for name, digest, functions in sources:
        path = root/name
        if sha(path) != digest:
            raise ValueError(f"Expected pinned vLLM 0.35.0 source for {name}")
        tree = ast.parse(path.read_text(encoding="utf8"))
        tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in functions]
        exec(compile(tree, str(path.resolve()), "exec"), ns)
    return ns


def loop_counts(asm, bk):
    """Normalise emitted vector instructions for a two-wave 16x32 tile.

    Only the aligned Mistral shapes have this single repeating K loop.
    LLVM may lay out loop blocks before the header. Count the entire span,
    excluding prologue and epilogue, and verify the amount of matrix work.
    """
    body = asm.split(".Lfunc_end0:")[0].splitlines()
    marks = [i for i, line in enumerate(body) if "in Loop:" in line or "This Inner Loop Header" in line]
    if not marks:
        raise ValueError("Review the gfx90a loop layout")
    end = next(i for i in range(marks[-1]+1, len(body)) if body[i].startswith(".LBB"))
    ops = [line.strip().split()[0] for line in body[marks[0]:end] if line.lstrip().startswith("v_")]
    factor = 128 // bk
    mfma = sum(op.startswith("v_mfma_f32_16x16x16bf16") for op in ops) * factor
    if 128 % bk or mfma != 8:
        raise ValueError("Unexpected BF16 matrix instruction count")
    return dict(vector_ops_per_128=len(ops)*factor, bf16_mfma_per_128=mfma)


def compile_projections(shapes, pairs, variants, *, compact=False):
    """Compile aligned and fallback Quark schedules, with W2 gains when present."""
    fn = packed_ops.grouped_mm
    cases = []
    for p in shapes:
        for aligned in (True, False):
            seen = []
            for variant in variants:
                params = p.schedule(variant, aligned=aligned)
                if params["VARIANT"] in seen:
                    continue
                seen.append(params["VARIANT"])
                params["Den"] = None
                if p.repeat != 1 or p == pairs:
                    params["RowMax"] = None
                params["WeightMax"] = None
                types = ["*bf16", "*u8", "*u8"] + ([] if "RowMax" in params else ["*fp32"])
                if compact:
                    params.update(Sorted=None, Padded=None)
                    types.extend(["*i32", "*bf16", "i32"])
                else:
                    types.extend(["*i32", "*i32", "*i32", "*bf16", "i32"])
                sig = dict(zip((a for a in fn.arg_names if a not in params), types, strict=True))
                attrs = {(i,): [["tt.divisibility", 16]] for i, a in enumerate(fn.arg_names)
                         if aligned and sig.get(a, "").startswith("*")}
                obj = triton.compile(ASTSource(fn, signature=sig, constexprs=params, attrs=attrs),
                                     target=TARGET, options=dict(num_warps=2, num_stages=1, enable_fp_fusion=False))
                with tempfile.TemporaryDirectory() as temp:
                    stats = inspect(obj, Path(temp)/p.fmt, fn.fn.__name__)
                assert "v_mfma_" in obj.asm["amdgcn"]
                if aligned and p.experts == 128:
                    stats.update(loop_counts(obj.asm["amdgcn"], params["BK"]))
                if any(stats[key] != 0 for key in ("vgpr_spill_count", "sgpr_spill_count", "scratch_ops")):
                    raise ValueError(f"Review register spills in {params}: {stats}")
                cases.append(dict(params=params, aligned=aligned, stats=stats))
                print(p.n, p.k, aligned, params["VARIANT"], stats["vgpr_count"], stats["scratch_ops"], flush=True)
    return cases


def check_projection(p, act, w, s, ids, label, schedules, stock=None):
    from fusion_interpret import buf, ti
    from prefill_interpret import dot

    gain = np.linspace(.05, .95, len(ids), dtype=np.float32) if p.repeat == 1 else None
    slots, owners, end = packed.align(ids.tolist(), 0, p.experts)
    # One remote tile followed by a stale tile beyond the live boundary.
    owners.extend([-1, 0])
    slots.extend([0]*32)
    end[0] += 16
    route = [buf(np.array(v, np.int32)) for v in (slots, owners, end)]
    codes = np.stack((w % 16, w // 16), axis=-1).reshape(p.experts, p.n, p.k)
    assert np.all(s != 255)
    scale = np.exp2(s.astype(np.float32) - 127)
    want = bf(np.array([e2m1(i) for i in range(16)], np.float32)[codes] * scale.repeat(p.group, axis=2))
    expected = np.full((len(ids)+1, p.n), 0x7fc0, np.uint16)
    # Compare in original slot order, independently of block padding and sorting.
    for slot, e in enumerate(ids):
        if e >= 0:
            products = unpack(act[slot//p.repeat]) * unpack(want[e])
            total = np.add.accumulate(products, axis=1, dtype=np.float32)[:, -1]
            if gain is not None:
                total *= gain[slot]
            expected[slot] = bf(total)
    if stock is not None:
        # Supply only the compact aligner's live tiles to the pinned control.
        live = [buf(np.array(v, np.int32)) for v in (slots[:-32], owners[:-2], [end[0]-16])]
        control = buf(np.full_like(expected, 0x7fc0), True)
        stock(p, buf(act, True), buf(w), buf(s),
              None if gain is None else buf(gain), live, control, len(ids), len(owners)-2)
        np.testing.assert_array_equal(control.a, expected)
    variants = []
    for variant in schedules:
        params = p.schedule(variant)
        if params["VARIANT"] in variants:
            continue
        variants.append(params["VARIANT"])
        seen = []

        def capture(builder, a, b, d, precision, imprecise):
            assert b.dtype.scalar == tl.bfloat16
            seen.append(b.data.T.copy().view(np.uint16))
            return dot(builder, a, b, d, precision, imprecise)

        out = buf(np.full_like(expected, 0x7fc0), True)
        grid = (len(owners), triton.cdiv(p.n, 32))
        with patch.object(ti.InterpreterBuilder, "create_dot", capture):
            packed_ops.grouped_mm[grid](buf(act, True), buf(w), buf(s), None if gain is None else buf(gain),
                                         None, None,
                                         *route, out, len(ids), **params)
        np.testing.assert_array_equal(out.a, expected)
        if seen:
            bk = params["BK"]
            loaded = np.stack(seen).reshape(len(owners)-2, grid[1], -(-p.k//bk), 32, bk)
            ordered = loaded.transpose(0, 1, 3, 2, 4).reshape(len(owners)-2, grid[1]*32, -1)
            np.testing.assert_array_equal(ordered[:, :p.n, :p.k], want[owners[:-2]])
        else:
            assert (ids == -1).all()
        if len(ids) == 4:
            # Four raw top-k indices bypass the alignment kernel. Compare
            # each live slot with the same oracle and guard untouched slots.
            single = buf(np.full_like(expected, 0x7fc0), True)
            packed_ops.grouped_mm[(4, grid[1])](
                buf(act, True), buf(w), buf(s), None if gain is None else buf(gain),
                None, None, None, buf(ids.astype(np.int32)), None, single, 4, **params)
            np.testing.assert_array_equal(single.a, expected)
    print(label, variants, flush=True)
    return dict(label=label, variants=variants, stock=stock is not None, compact=len(ids) == 4,
                projection=vars(p), operands=(len(owners)-2)*p.n*p.k,
                activations=act.size, outputs=int((ids >= 0).sum())*p.n)


def offset():
    """Use sparse virtual storage to address the end of the unsplit W13 bank."""
    import mmap
    from fusion_interpret import buf
    p = next(ml4.shapes())[2]
    size = p.experts*p.n*p.k//2
    weight = np.ndarray(p.weight_shape, np.uint8, buffer=mmap.mmap(-1, size))
    scales = np.zeros(p.scale_shape, np.uint8)
    weight[-1, :32, -1] = 0xa0
    scales[-1, :32, -1] = 126
    route = [buf(np.array(v, np.int32)) for v in packed.align([-1, -1, -1, 127], 0, 128)]
    x = np.zeros((1, p.k), np.uint16)
    x[0, -1] = 0x3f80
    for variant in VARIANTS:
        out = buf(np.full((4, p.n), 0x7fc0, np.uint16), True)
        packed_ops.grouped_mm[(1, 1)](buf(x, True), buf(weight), buf(scales), None, None, None,
                                      *route, out, 4, **p.schedule(variant))
        assert (out.a[3, :32] == bf([-.5])[0]).all()
        assert (out.a[:3] == 0x7fc0).all() and (out.a[:, 32:] == 0x7fc0).all()
    return dict(expert=127, bytes=size, last_read=size-(p.n-32)*(p.k//2)-1)


def compile_all():
    shapes = [p for _, _, p in ml4.shapes()]
    shapes += [packed.Projection("quark_mxfp4", 3, 45, 96, r) for r in (1, 4)]
    shapes += [packed.Projection("quark_mxfp4", 2, n, 6144, r) for n, r in ((64, 4), (32, 1))]
    pairs = packed.Projection("quark_mxfp4", 1, 251*256, 128, 1)
    return dict(projections=compile_projections([*shapes, pairs], pairs, VARIANTS),
                compact=compile_projections(shapes, pairs, VARIANTS, compact=True),
                activation=compile_activation(),
                fused={str(k): compile_activation(k) for k in ACTIVATION_WIDTHS})


def compile_activation(k=None):
    if k is None:
        src = ASTSource(quark_ops.qdq, signature={"X": "*bf16", "Out": "*bf16", "groups": "i32"},
                        constexprs={"BLOCK": 8})
    else:
        src = ASTSource(quark_ops.silu_qdq, signature={"Pairs": "*bf16", "Out": "*bf16"},
                        constexprs={"BLOCK": 8, "K": k})
    obj = triton.compile(src, target=TARGET, options=dict(num_warps=2, enable_fp_fusion=False))
    # QDQ uses bounded contiguous activation offsets. The projection checker
    # also requires a 64-bit multiply for the multi-GiB expert bank strides.
    asm = obj.asm["amdgcn"]
    assert obj.metadata.target == TARGET and "gfx90a" in asm
    stats = {key: int(re.search(r"\." + key + r":\s+(\d+)", asm)[1])
             for key in ("vgpr_count", "vgpr_spill_count", "sgpr_spill_count", "wavefront_size")}
    stats.update(scratch_ops=len(re.findall(r"\bscratch_\w+", asm)),
                 text_sha256=hashlib.sha256(text_section(obj.asm["hsaco"])).hexdigest())
    assert stats["wavefront_size"] == 64 and "atomic_" not in asm
    assert not any(stats[k] for k in ("vgpr_spill_count", "sgpr_spill_count", "scratch_ops"))
    return stats


def fused_case(rng, k):
    """Compare actual interpreter kernels and an independent nearest-value table."""
    from fusion_interpret import buf

    pairs = bf(rng.standard_normal((8, 2*k), dtype=np.float32) * 3.)
    # Carry at 7, both signed zeros, halfway values and a masked final tile.
    pairs[0] = 0
    pairs[1:4, :k] = bf(16.)
    pairs[1:4, k:k+32] = 0
    pairs[1:4, k:k+8] = bf(np.array([-.0, -.25, .75, -1.25, 1.75, 2.5, -3.5, 5.])/16)
    pairs[1:4, k+8] = bf(np.array([6.96875, 7., 7.03125])/16)
    # SiLU(1) * 9.5625 is just below 7, but BF16 conversion rounds it to 7.
    pairs[4, :32] = bf(1.)
    pairs[4, k:k+32] = 0
    pairs[4, k] = bf(9.5625)
    gate, up = np.split(unpack(pairs), 2, axis=1)
    product = (gate / (1 + np.exp(-gate))) * up
    boundary = bf(product)
    assert product[4, 0] < 7 and unpack(boundary)[4, 0] == 7
    a = unpack(boundary).reshape(-1, 32)
    fraction, exponent = np.frexp(np.abs(a).max(axis=1, keepdims=True))
    scale = np.ldexp(np.float32(1.), np.maximum(-127, exponent - 3 + (fraction >= .875)))
    expected = bf(nearest(a / scale, [e2m1(i) for i in range(8)]) * scale).reshape(boundary.shape)
    assert unpack(expected)[4, 0] == 8
    control = buf(np.empty_like(boundary), True)
    quark_ops.qdq[(triton.cdiv(len(a), 8),)](buf(boundary, True), control, len(a), BLOCK=8)
    out = buf(np.full((len(pairs)+1, k), 0x7fc0, np.uint16), True)
    quark_ops.silu_qdq[(len(pairs), triton.cdiv(k, 256))](buf(pairs, True), out, K=k, BLOCK=8)
    np.testing.assert_array_equal(out.a[:-1], expected)
    np.testing.assert_array_equal(control.a, expected)
    assert (out.a[-1] == 0x7fc0).all()
    return dict(k=k, words=expected.size)


def inputs(rng, rows, k):
    from fusion_interpret import buf

    x = bf(rng.standard_normal((rows, k), dtype=np.float32))
    blocks = x.reshape(-1, 32)
    blocks[0] = 0
    for i, peak in enumerate((6., 6.96875, 7., 7.03125), 1):
        if i < len(blocks):
            blocks[i, :10] = bf([-.0, -.25, .75, -1.25, 1.75, 2.5, -3.5, 5., 1., peak])
    a = unpack(blocks)
    fraction, exponent = np.frexp(np.abs(a).max(axis=1, keepdims=True))
    scale = np.ldexp(np.float32(1.), np.maximum(-127, exponent - 3 + (fraction >= .875)))
    expected = bf(nearest(a / scale, [e2m1(i) for i in range(8)]) * scale)
    out = buf(np.full((len(blocks)+1, 32), 0x7fc0, np.uint16), True)
    quark_ops.qdq[(triton.cdiv(len(blocks), 8),)](buf(x, True), out, len(blocks), BLOCK=8)
    np.testing.assert_array_equal(out.a[:-1], expected)
    assert (out.a[-1] == 0x7fc0).all()
    return out.a[:-1].reshape(x.shape)


def pinned_control(upstream):
    """Replay the vLLM 0.35.0 dequantizer and BF16 projection on compact sample banks."""
    from fusion_interpret import buf

    ns = extract_kernels(upstream/"vllm/model_executor/layers/fused_moe", [
        ("experts/ocp_mx_routed_dequant.py", "f16a3df1af20dba5c6d3bbc8f7c6689f09947ec0ce51d3c0d5b19230d00ab3ee",
         ("_e2m1_to_f32", "_dequant_routed_mxfp4_kernel")),
        ("fused_moe.py", "42823bace6b83907529adbe6380ac332862e188a4281565f93b8e6057cdd6d5b",
         ("write_zeros_to_output", "fused_moe_kernel")),
    ])

    def launch(p, a, w, s, gains, route, out, slots, blocks):
        n, k = p.n, p.k
        groups = n*k//32
        dense = buf(np.full((p.experts, n, k), 0x7fc0, np.uint16), True)
        used = buf(np.arange(p.experts, dtype=np.int32))
        ns["_dequant_routed_mxfp4_kernel"][(triton.cdiv(groups, 256), p.experts)](
            w, s, used, dense, n*k//2, groups, groups, p.experts, ROWS=256)
        ns["fused_moe_kernel"][(blocks*triton.cdiv(n, 32),)](
            a, dense, None, out, None, None, None, gains, *route, None,
            n, k, blocks*16, slots, k, 1, n*k, 1, k, n, 1,
            0, 0, 0, 0, 0, 0, 0, group_n=0, group_k=0, naive_block_assignment=False,
            BLOCK_SIZE_M=16, BLOCK_SIZE_N=32, BLOCK_SIZE_K=64, GROUP_SIZE_M=4, SPLIT_K=1,
            MUL_ROUTED_WEIGHT=gains is not None, top_k=p.repeat, compute_type=tl.bfloat16,
            use_fp8_w8a8=False, use_int8_w8a8=False, use_int8_w8a16=False, per_channel_quant=False,
            per_out_ch_quant=False, HAS_BIAS=False, SWAP_AB=False)

    return launch


def interpret(directory, upstream):
    from fusion_interpret import cast, ti
    from prefill_interpret import dot
    from packed_check import exhaustive

    rng = np.random.default_rng(ml4_probe.SEED)
    cases = []
    with (patch.object(ti.InterpreterBuilder, "cast_impl", cast),
          patch.object(ti.InterpreterBuilder, "create_dot", dot)):
        fused = [fused_case(np.random.default_rng(ml4_probe.SEED), k) for k in ACTIVATION_WIDTHS]
        # The extreme E8M0 codes intentionally exercise overflow and NaNs.
        with np.errstate(over="ignore", invalid="ignore"):
            pairs = [exhaustive("quark_mxfp4", v) for v in VARIANTS]
        for name, n, k, repeat, ids in [
            ("skew", 32, 128, 1, [0]*17 + [1, -1, 2]),
            ("tail", 45, 96, 4, [2, 1, 0, -1]),
            ("empty", 32, 128, 4, [-1]*4),
            ("slice", 32, 384, 1, [0, 2, 1, -1]),
            ("one-up", 64, 128, 4, [2, 0, 1, -1]),
            ("one-down", 32, 128, 1, [1, 2, 0, 1]),
        ]:
            p = packed.Projection("quark_mxfp4", 3, n, k, repeat)
            act = inputs(rng, len(ids)//repeat, k)
            w = rng.integers(0, 256, p.weight_shape, np.uint8)
            s = rng.integers(118, 122, p.scale_shape, np.uint8)
            cases.append(check_projection(p, act, w, s, np.array(ids), name, VARIANTS))
        if directory:
            control = pinned_control(upstream)
            for row in ml4.samples(directory):
                p = row["projection"]
                ids = np.array([0, -1, -1, 1, 1, 0, -1, -1]*2)
                act = inputs(rng, len(ids)//p.repeat, p.k)
                w = np.frombuffer(row["weight"], np.uint8).copy().reshape(p.weight_shape)
                s = np.frombuffer(row["scales"], np.uint8).copy().reshape(p.scale_shape)
                cases.append(check_projection(p, act, w, s, ids, f"ml4-{row['layer']}-{row['name']}",
                                              VARIANTS, stock=control))
                one = np.array([1, -1, 0, -1])
                cases.append(check_projection(p, act[:4//p.repeat], w, s, one,
                                              f"one-{row['layer']}-{row['name']}", VARIANTS, stock=control))
        return dict(cases=cases, byte_pairs=pairs, offset=offset(), fused=fused,
                    emulated=["BF16 RNE", "ordered FP32 dot"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("interpret", "compile"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--samples", type=Path)
    parser.add_argument("--upstream", type=Path, default=Path("staging/vllm-0.35.0"))
    args = parser.parse_args()
    if not __debug__ or args.output.exists() or triton.__version__ != "3.9.0":
        parser.error("Use Triton 3.9.0, enabled assertions and a fresh report")
    if os.environ.get("TRITON_INTERPRET") != ("1" if args.mode == "interpret" else "0"):
        parser.error("Set TRITON_INTERPRET=1 to interpret or 0 to compile")
    checks = compile_all() if args.mode == "compile" else interpret(args.samples, args.upstream)
    save(args.output, dict(mode=args.mode, seed=ml4_probe.SEED, triton=triton.__version__, numpy=np.__version__,
                           device_execution=False, lock=sha(ml4.LOCK),
                           sources={Path(m.__file__).name: sha(m.__file__) for m in
                                    (ml4, ml4_probe, quark, quark_ops, packed, packed_ops)}, **checks))
