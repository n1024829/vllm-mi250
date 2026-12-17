"""Compile and replay Mistral Quark MXFP4 on CPU with no model or GPU runtime."""
import argparse
import hashlib
import os
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import triton
import triton.language as tl
from triton.compiler import ASTSource

from cdna2 import ml4, ml4_probe, packed, packed_ops, quark, quark_ops
from cdna2.io import save, sha
from cdna2.reference import e2m1
from fusion_compile import text_section
from fusion_reference import bf, nearest, unpack
from modelopt_check import TARGET, check_projection, compile_projections, extract_kernels, offset

VARIANTS = ml4_probe.VARIANTS[quark]


def compile_all():
    shapes = [p for _, _, p in ml4.shapes()]
    shapes += [packed.Projection("quark_mxfp4", 3, 45, 96, r) for r in (1, 4)]
    shapes += [packed.Projection("quark_mxfp4", 2, n, 6144, r) for n, r in ((64, 4), (32, 1))]
    pairs = packed.Projection("quark_mxfp4", 1, 251*256, 128, 1)
    shapes.append(pairs)
    fn = quark_ops.qdq
    src = ASTSource(fn, signature={"X": "*bf16", "Out": "*bf16", "groups": "i32"},
                    constexprs={"BLOCK": 8})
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
    return dict(projections=compile_projections(shapes, pairs, VARIANTS), activation=stats)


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

    def launch(p, a, w, s, outer, gains, route, out, slots, blocks):
        assert outer is None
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
        # The extreme E8M0 codes intentionally exercise overflow and NaNs.
        with np.errstate(over="ignore", invalid="ignore"):
            pairs = [exhaustive("quark_mxfp4", v) for v in VARIANTS]
        for name, n, k, repeat, ids in [
            ("skew", 32, 128, 1, [0]*17 + [1, -1, 2]),
            ("tail", 45, 96, 4, [2, 1, 0, -1]),
            ("empty", 32, 128, 4, [-1]*4),
            ("slice", 32, 384, 1, [0, 2, 1, -1]),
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
        return dict(cases=cases, byte_pairs=pairs, offset=offset("mxfp4"),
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
                           device_execution=False, lock=sha(ml4.LOCKS["mxfp4"]),
                           sources={Path(m.__file__).name: sha(m.__file__) for m in
                                    (ml4, ml4_probe, quark, quark_ops, packed, packed_ops)}, **checks))
