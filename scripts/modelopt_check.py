"""Offline gfx90a compilation and CPU interpreter checks for ModelOpt NVFP4."""
import argparse
import ast
from functools import partial
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2 import ml4, ml4_probe, modelopt, packed, packed_ops
from cdna2.io import save, sha
from cdna2.models import DATA
from cdna2.reference import e2m1, e4m3fn
from fusion_compile import inspect, text_section
from fusion_reference import bf, nearest, unpack

VARIANTS = ("direct", "lookup", "packed")
SEED = 20261215
TARGET = GPUTarget("hip", "gfx90a", 64)


def pinned_kernels(upstream):
    """Extract just the pinned vLLM 0.35.0 Triton functions, without importing ROCm."""
    root = upstream/"vllm/model_executor/layers"
    sources = [
        ("quantization/utils/nvfp4_emulation_utils.py",
         "91b28067031ce7c51fee2966eebe3c674291205c7635b759e19e9c2cb3bdc5cf",
         ("_nvfp4_quant_dequant_kernel", "_round_to_fp4", "_e2m1_inline")),
        ("fused_moe/fused_moe.py", "42823bace6b83907529adbe6380ac332862e188a4281565f93b8e6057cdd6d5b",
         ("write_zeros_to_output",)),
        ("fused_moe/experts/nvfp4_emulation_moe.py",
         "c7068ff662eeba5f39b6bb638237a2e30b8a14748c4d7eefa2f458d1fb1460ee",
         ("fused_moe_nvfp4_emulation_kernel",)),
    ]
    ns = extract_kernels(root, sources)
    return ns["_nvfp4_quant_dequant_kernel"], ns["fused_moe_nvfp4_emulation_kernel"]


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


def activation_args(k):
    return dict(k=k, num_blocks=k//16, BLOCK_SIZE=16, FP4_MAX_RECIPROCAL=1./6.,
                TILE_BLOCKS=min(64, triton.next_power_of_2(k//16)))


def compile_stock(fn, p, gains):
    const = dict(**ml4_probe.stock_config(p, tl), MUL_ROUTED_WEIGHT=gains,
                 stride_ak=1, stride_bk=1, stride_cn=1, stride_bsk=1)
    if not gains:
        const["topk_weights_ptr"] = None
    types = ["*bf16", "*u8", "*bf16", "*u8", "*fp32", "*fp32", "*i32", "*i32", "*i32"]
    sig = {a: types[i] if i < 9 else "i32" for i, a in enumerate(fn.arg_names) if a not in const}
    attrs = {(i,): [["tt.divisibility", 16]] for i, a in enumerate(fn.arg_names)
             if sig.get(a, "").startswith("*") or (a in sig and a.startswith("stride") and
                 (a != "stride_bsn" or p.k % 256 == 0))}
    obj = triton.compile(ASTSource(fn, signature=sig, constexprs=const, attrs=attrs), target=TARGET,
                         options=dict(num_warps=2, num_stages=1, enable_fp_fusion=False))
    assert "v_mfma_" in obj.asm["amdgcn"]
    with tempfile.TemporaryDirectory() as temp:
        stats = inspect(obj, Path(temp)/"control", fn.fn.__name__)
    return dict(projection=vars(p), gains=gains, stats=stats)


def compile_all(quantizer, stock):
    import hashlib

    activations = []
    shapes = [p for _, _, p in ml4.shapes("nvfp4")]
    shapes += [packed.Projection("modelopt_nvfp4", 3, 45, 80, r) for r in (1, 4)]
    shapes += [packed.Projection("modelopt_nvfp4", 2, n, 6144, r) for n, r in ((64, 4), (32, 1))]
    pairs = packed.Projection("modelopt_nvfp4", 1, 127*256, 128, 1)
    shapes.append(pairs)
    controls = [compile_stock(stock, p, p.repeat == 1 and p != pairs) for p in shapes if p.n % 32 == 0]
    for k in sorted({p.k for p in shapes}):
        args = activation_args(k)
        sig = dict(zip(quantizer.arg_names[:3], ("*bf16", "*bf16", "*fp32"), strict=True))
        obj = triton.compile(ASTSource(quantizer, signature=sig, constexprs=args), target=TARGET)
        activations.append(dict(k=k, text_sha256=hashlib.sha256(text_section(obj.asm["hsaco"])).hexdigest()))
    cases = compile_projections(shapes, pairs, VARIANTS)
    return dict(projections=cases, activations=activations, controls=controls)


def compile_projections(shapes, pairs, variants):
    """Shared Mistral W4A4 builds with the corresponding adapter's pointer signature."""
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
                if p.fmt == "quark_mxfp4":
                    params["WeightMax"] = None
                types = ["*bf16", "*u8", "*u8"] + ["*fp32" for a in ("RowMax", "WeightMax") if a not in params]
                types.extend(["*i32", "*i32", "*i32", "*bf16", "i32"])
                sig = dict(zip((a for a in fn.arg_names if a not in params), types, strict=True))
                attrs = {(i,): [["tt.divisibility", 16]] for i, a in enumerate(fn.arg_names)
                         if aligned and sig.get(a, "").startswith("*")}
                obj = triton.compile(ASTSource(fn, signature=sig, constexprs=params, attrs=attrs),
                                     target=TARGET, options=dict(num_warps=2, num_stages=1, enable_fp_fusion=False))
                with tempfile.TemporaryDirectory() as temp:
                    stats = inspect(obj, Path(temp)/p.fmt, fn.fn.__name__)
                assert "v_mfma_" in obj.asm["amdgcn"]
                if any(stats[key] != 0 for key in ("vgpr_spill_count", "sgpr_spill_count", "scratch_ops")):
                    raise ValueError(f"Review register spills in {params}: {stats}")
                cases.append(dict(params=params, aligned=aligned, stats=stats))
                print(p.n, p.k, aligned, params["VARIANT"], stats["vgpr_count"], stats["scratch_ops"], flush=True)
    return cases


def inputs(quantizer, rng, rows, k, calibration):
    """Check pinned Triton QDQ against independent nearest-even tables."""
    from fusion_interpret import buf
    x = bf(rng.standard_normal((rows, k), dtype=np.float32))
    x[:, :16] = 0
    x[0, 16:32] = bf(np.array([0, .25, .75, 1.25, 1.75, 2.5, 3.5, 5.] * 2) * np.float32(calibration))
    x[0, 31] = bf([6 * calibration])[0]
    g = np.array([1. / calibration], np.float32)
    a = unpack(x).reshape(rows, -1, 16)
    peak = np.abs(a).max(axis=-1, keepdims=True)
    scale = nearest(g * (peak * np.float32(1 / 6)), [e4m3fn(i) for i in range(127)])
    v = a * np.divide(g, scale, out=np.zeros_like(scale), where=scale != 0)
    q = nearest(v, [e2m1(i) for i in range(8)])
    q = np.where(v == 0, 0., q)
    expected = bf(q * (scale / g)).reshape(rows, k)
    args = activation_args(k)
    out = buf(np.full_like(x, 0x7fc0), True)
    tiles = triton.cdiv(k//16, args["TILE_BLOCKS"])
    quantizer[(rows, tiles)](buf(x, True), out, buf(g), **args)
    np.testing.assert_array_equal(out.a, expected)
    return expected


def check(quantizer, rng, p, w, s, global_scale, calibration, ids, label, stock=None):
    act = inputs(quantizer, rng, len(ids)//p.repeat, p.k, calibration)
    launch = None if stock is None else partial(ml4_probe.launch_stock, stock, tl)
    return check_projection(p, act, w, s, ids, label, VARIANTS, global_scale, launch)


def check_projection(p, act, w, s, ids, label, schedules, global_scale=None, stock=None):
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
    if p.fmt == "quark_mxfp4":
        assert global_scale is None and np.all(s != 255)
        scale = np.exp2(s.astype(np.float32) - 127)
    else:
        scale = np.array([e4m3fn(i) for i in range(127)], np.float32)[s] * global_scale[:, None, None]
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
        stock(p, buf(act, True), buf(w), buf(s), None if global_scale is None else buf(global_scale),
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
                                         None if global_scale is None else buf(global_scale), None,
                                         *route, out, len(ids), **params)
        np.testing.assert_array_equal(out.a, expected)
        if seen:
            bk = params["BK"]
            loaded = np.stack(seen).reshape(len(owners)-2, grid[1], -(-p.k//bk), 32, bk)
            ordered = loaded.transpose(0, 1, 3, 2, 4).reshape(len(owners)-2, grid[1]*32, -1)
            np.testing.assert_array_equal(ordered[:, :p.n, :p.k], want[owners[:-2]])
        else:
            assert (ids == -1).all()
    print(label, variants, flush=True)
    return dict(label=label, variants=variants, stock=stock is not None, projection=vars(p), operands=(len(owners)-2)*p.n*p.k,
                activations=act.size, outputs=int((ids >= 0).sum())*p.n)


def offset(fmt="nvfp4"):
    """Use sparse virtual storage to address the end of the unsplit W13 bank."""
    import mmap
    from fusion_interpret import buf
    p = next(ml4.shapes(fmt))[2]
    mx = fmt == "mxfp4"
    size = p.experts*p.n*p.k//2
    weight = np.ndarray(p.weight_shape, np.uint8, buffer=mmap.mmap(-1, size))
    scales = np.zeros(p.scale_shape, np.uint8)
    weight[-1, :32, -1] = 0xa0
    scales[-1, :32, -1] = 126 if mx else 56
    g = np.ones(p.experts, np.float32)
    g[-1] = .375
    route = [buf(np.array(v, np.int32)) for v in packed.align([-1, -1, -1, 127], 0, 128)]
    x = np.zeros((1, p.k), np.uint16)
    x[0, -1] = 0x3f80
    for variant in ml4_probe.VARIANTS[ml4_probe.ADAPTERS[fmt]]:
        out = buf(np.full((4, p.n), 0x7fc0, np.uint16), True)
        packed_ops.grouped_mm[(1, 1)](buf(x, True), buf(weight), buf(scales), None, None if mx else buf(g), None,
                                      *route, out, 4, **p.schedule(variant))
        assert (out.a[3, :32] == bf([-.5 if mx else -.375])[0]).all()
        assert (out.a[:3] == 0x7fc0).all() and (out.a[:, 32:] == 0x7fc0).all()
    return dict(expert=127, bytes=size, last_read=size-(p.n-32)*(p.k//2)-1)


def interpret(quantizer, stock, directory):
    from fusion_interpret import cast, ti
    from prefill_interpret import dot
    native = ti.InterpreterBuilder.create_fp_to_fp

    def e4m3_cast(builder, src, dst, mode):
        # Triton 3.9's CPU float8 conversion rounds 168 to 176 and
        # 126 to 64. Encode positive clamped scales with IEEE ties to
        # even and exponent carry. The oracle instead searches a table.
        if src.dtype.scalar == tl.float32 and dst.scalar == tl.float8e4nv:
            data = src.data
            assert np.all((data >= 0) & (data <= 448))
            exponent = np.maximum(-6, np.frexp(data)[1] - 1)
            significand = np.rint(np.ldexp(data, 3 - exponent)).astype(np.int32)
            code = (exponent + 6) * 8 + significand
            return ti.TensorHandle(code.astype(np.uint8), tl.float8e4nv)
        return native(builder, src, dst, mode)

    rng = np.random.default_rng(SEED)
    cases = []
    with (patch.object(ti.InterpreterBuilder, "cast_impl", cast),
          patch.object(ti.InterpreterBuilder, "create_fp_to_fp", e4m3_cast),
          patch.object(ti.InterpreterBuilder, "create_dot", dot), np.errstate(divide="ignore", invalid="ignore")):
        for name, n, k, repeat, ids in [
            ("skew", 32, 128, 1, [0]*17 + [1, -1, 2]),
            ("tail", 45, 80, 4, [2, 1, 0, -1]),
            ("empty", 32, 128, 4, [-1]*4),
            ("slice", 32, 384, 1, [0, 2, 1, -1]),
        ]:
            p = packed.Projection("modelopt_nvfp4", 3, n, k, repeat)
            cases.append(check(quantizer, rng, p, rng.integers(0, 256, p.weight_shape, np.uint8),
                               rng.integers(0, 127, p.scale_shape, np.uint8),
                               np.array([.00037, .025, .101], np.float32), 1/512, np.array(ids), name))
        # 256 packed bytes against every permitted nonnegative E4M3FN
        # scale, including subnormals. Pad with zero to fill whole tiles.
        p = packed.Projection("modelopt_nvfp4", 1, 512, 128, 1)
        raw = np.tile(np.arange(256, dtype=np.uint8), 128).reshape(p.weight_shape)
        scales = np.repeat(np.arange(128, dtype=np.uint8) % 127, 32).reshape(p.scale_shape)
        cases.append(check(quantizer, rng, p, raw, scales, np.array([.00015371], np.float32),
                           .002, np.array([0]), "all-valid-byte-pairs", stock))
        if directory:
            for row in ml4.samples(directory, "nvfp4"):
                p = row["projection"]
                cases.append(check(quantizer, rng, p, np.frombuffer(row["weight"], np.uint8).copy().reshape(p.weight_shape),
                                   np.frombuffer(row["scales"], np.uint8).copy().reshape(p.scale_shape),
                                   np.array(row["globals"], np.float32), row["input_scale"],
                                   np.array([0, -1, -1, 1, 1, 0, -1, -1]*2), f"ml4-{row['layer']}-{row['name']}", stock))
        return dict(cases=cases, offset=offset(), emulated=["BF16 RNE", "E4M3 RNE", "ordered FP32 dot"])


def main():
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
    kernels = pinned_kernels(args.upstream)
    checks = compile_all(*kernels) if args.mode == "compile" else interpret(*kernels, args.samples)
    save(args.output, dict(mode=args.mode, seed=SEED, triton=triton.__version__, numpy=np.__version__,
                           device_execution=False, lock=sha(DATA/"ml4.lock.json"),
                           sources={Path(m.__file__).name: sha(m.__file__) for m in
                                    (ml4, ml4_probe, modelopt, packed, packed_ops)},
                           **checks))


if __name__ == "__main__":
    main()
