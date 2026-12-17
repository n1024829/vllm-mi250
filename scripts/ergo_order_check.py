"""Compile or interpret the AVX2-order full-layer diagnostics, always offline."""
import argparse
import os
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import triton

from cdna2 import ergo_kernel_ops, ergo_exact_ops, ergo_order_ops as ops
from cdna2.io import read, save, sha
from scripts import ergo_cpu_order, ergo_kernel_model as model


def identity():
    return dict(device_execution=False, triton=triton.__version__, script=sha(__file__),
                sources={m.__name__: sha(m.__file__) for m in
                         (ergo_kernel_ops, ergo_exact_ops, ops, ergo_cpu_order, model)})


def compile_all(output):
    from triton.compiler import ASTSource
    from ergo_kernel_build import inspect, TARGET

    output.mkdir(parents=True, exist_ok=False)
    rows = {}
    bf, u8, i = "*bf16", "*u8", "*i32"

    def emit(name, fn, types, warps=4, **constants):
        sig = dict(zip((a for a in fn.arg_names if a not in constants), types, strict=True))
        attrs = {(idx,): [["tt.divisibility", 8]] for idx, a in enumerate(fn.arg_names) if a in sig}
        options = dict(num_warps=warps, num_stages=1, enable_fp_fusion=False)
        obj = triton.compile(ASTSource(fn, signature=sig, constexprs=constants, attrs=attrs),
                             target=TARGET, options=options)
        stats = inspect(obj, output / name, "order", constants)
        asm, ir = obj.asm["amdgcn"], obj.asm["ttir"]
        stats["barriers"] = len(re.findall(r"^\s*s_barrier\b", asm, re.M))
        if fn != ops.inverse:
            body = asm.split(".Lfunc_end0:")[0].splitlines()
            start, = [i for i, line in enumerate(body) if "This Inner Loop Header" in line]
            label = body[start].split(":")[0]
            end = next(i for i in range(start + 1, len(body))
                       if body[i].strip().endswith(label) and "s_cbranch" in body[i])
            stats["loop_barriers"] = sum(s.strip().startswith("s_barrier") for s in body[start:end])
        stats["wide"] += len(re.findall(r"arith\.(muli|shli)[^\n]*:\s*tensor<[\dx]+i64>", ir))
        if fn == ops.routed and not stats["wide"]:
            raise ValueError("Narrow bank addressing")
        if re.search(r"\bv_(?:fma|mac|pk_fma)_f32\b", asm):
            raise ValueError("Check FP32 reassociation")
        if fn == ops.inverse and ("v_rsq_f64" not in asm or "v_div_fixup_f64" not in asm):
            raise ValueError("Review the two RMS roundings")
        if constants.get("RELU2") and ir.count("arith.truncf") < 2:
            raise ValueError("Missing BF16 activation boundary")
        rows[name] = dict(stats=stats, constants=constants, options=options, signature=sig)
        print(name, stats["vgpr_count"], stats["shared"], stats.get("loop_barriers"), stats["spill_free"], flush=True)

    emit("inverse", ops.inverse, [bf, bf, "*fp32"])
    for indexed in (False, True):
        extra = {} if indexed else dict(Select=None)
        outputs = [i, bf] if indexed else [bf]
        schedules = [(size, waves) for size in (16, 32, 64) for waves in ((4,) if indexed else (1, 2, 4))]
        for size, waves in schedules:
            label = ("gather-" if indexed else "dense-") + f"{size}x{waves}"
            for stage in ("up", "relu2", "down"):
                down = stage == "down"
                emit(label+"-"+stage, ops.routed, [bf, u8, u8, i, *outputs], warps=waves, **extra,
                     K=4096 if down else 8192, N=8192 if down else 4096, ROWS=size,
                     DOWN=down, RELU2=stage == "relu2")
            for fused in (False, True):
                emit(label+"-shared-"+("relu2" if fused else "linear"), ops.shared, [bf, bf, *outputs],
                     warps=waves, **extra, ROWS=size, RELU2=fused)
    save(output / "manifest.json", dict(**identity(), target="hip:gfx90a:64", alignment=8, kernels=rows))


def projections(w, ref, prior, key, dense):
    from fusion_interpret import buf

    shared = key.startswith("shared_")
    down, fused = key.endswith("down"), key.endswith("activation")
    prefix = "shared_" if shared else ""
    proj = prefix + ("down_proj" if down else "up_proj")
    x = ref[prefix + "activation" if down else "input"]
    target = ref[key]
    k, n = x.shape[1], target.shape[1]
    size = 64
    if shared:
        fn = ops.shared
        args = [buf(x, True), buf(w[proj], True)]
        params = dict(ROWS=size, RELU2=fused)
    else:
        fn = ops.routed
        args = [buf(x, True), buf(w[proj]), buf(w[proj + "_scale"]), buf(ref["ids"])]
        params = dict(K=k, N=n, ROWS=size, DOWN=down, RELU2=fused)
    # Include every disagreement with the wave model, plus endpoints of
    # each row. Addresses are inferred from the authenticated arrays.
    changed = np.flatnonzero(prior[key] != target)
    start = np.arange(len(target)) * n
    positions = np.unique(np.concatenate([changed, start, start + n - 1]))
    padded = np.pad(positions, (0, -len(positions) % size), mode="edge").astype(np.int32)
    out = np.full(len(padded) + size, 0x7fc0, np.uint16)
    fn[(len(padded)//size,)](*args, buf(padded), buf(out, True), **params)
    np.testing.assert_array_equal(out[:len(padded)], target.ravel()[padded])
    if not (out[len(padded):] == 0x7fc0).all():
        raise ValueError("Gather wrote outside selection")
    for tile in ((16, 32, 64) if dense else ()):
        full = np.full((len(target)+1, n), 0x7fc0, np.uint16)
        fn[(size // tile, len(target))](*args, None, buf(full, True), **dict(params, ROWS=tile))
        np.testing.assert_array_equal(full[:-1, :size], target[:, :size])
        if not (full[:, size:] == 0x7fc0).all() or not (full[-1] == 0x7fc0).all():
            raise ValueError("Dense store outside requested tile")
    return dict(gather=len(positions), changed=len(changed), dense_per_tile=len(target)*size if dense else 0)


def merge(w, ref):
    from fusion_interpret import buf
    t, width = ref["input"].shape
    inv = np.full((t, 9), np.nan, np.float32)
    pair = [buf(ref[key], True) for key in ("down", "shared_down")]
    ops.inverse[(t, 9)](*pair, buf(inv))
    for key, slots in (("down", slice(8)), ("shared_down", slice(8, 9))):
        expected = ergo_cpu_order.inverse(model.unpack(ref[key]))
        np.testing.assert_array_equal(inv[:, slots].ravel(), expected)
    params = [buf(w["expert_output_norm.scale"]), buf(w["shared_expert_output_norm.scale"]),
              buf(ref["ids"]), buf(ref["gamma"])]
    out = np.full((t, width), 0x7fc0, np.uint16)
    ergo_kernel_ops.apply[(t, 8)](*pair, *params, buf(inv), buf(out, True), WIDTH=width, TILE=1024)
    np.testing.assert_array_equal(out, ref["mlp"])
    return dict(inverses=int(inv.size), final=int(out.size))


def check(directory, cpu, archive, output):
    from fusion_interpret import cast, ti
    from ergo_kernel_check import load_values

    report = dict(**identity(), numpy=np.__version__, model=sha(archive / "model.json"),
                  cpu=sha(cpu / "report.json"), cases={})
    earlier = read(archive / "model.json")
    audit = model.audit(directory, cpu)
    if earlier["audit"]["report"] != audit["report"] or earlier["model"] != sha(model.__file__):
        raise ValueError("Stale archive")
    w = model.weights(directory)
    if not all(model.scale_info(w[stage+"_proj_scale"])["integer"] for stage in ("up", "down")):
        raise ValueError("Unsupported weights")
    with patch.object(ti.InterpreterBuilder, "cast_impl", cast):
        for name in model.LENGTHS:
            ref = model.reference(cpu, name)
            prior = load_values(archive, name, ref, earlier["cases"][name])
            case = dict(merge=merge(w, ref))
            print(name, case, flush=True)
            for key in prior:
                case[key] = projections(w, ref, prior, key, name == "decode")
                print(name, key, case[key], flush=True)
            report["cases"][name] = case
    if report["script"] != sha(__file__) or report["sources"] != identity()["sources"]:
        raise ValueError("Source changed")
    save(output, report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("compile", "check"))
    cli.add_argument("output", type=Path)
    for key in ("directory", "cpu", "archive"):
        cli.add_argument("--"+key, type=Path)
    args = cli.parse_args()
    replay = args.mode == "check"
    if (not __debug__ or triton.__version__ != "3.9.0" or os.environ.get("TRITON_INTERPRET") != str(int(replay))
            or args.output.exists() or replay and not all((args.directory, args.cpu, args.archive))):
        cli.error("Use Triton 3.9.0, correct interpreter flag, reference paths and a fresh output")
    if replay:
        check(args.directory, args.cpu, args.archive, args.output)
    else:
        compile_all(args.output)
