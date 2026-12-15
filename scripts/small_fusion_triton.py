"""Offline compilation and CPU interpretation of one exact generated Small module."""
import argparse
import ast
import hashlib
import os
from pathlib import Path
import re
from unittest.mock import patch

import numpy as np
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2.io import read, save, sha
from cdna2.small_fusion import HIDDEN, INNER, LOCAL, TOP, TP, generate
from fusion_compile import inspect
import fusion_reference as ref


def load(directory):
    source = directory / "candidate.py"
    report = read(directory / "oracle.json")
    if (triton.__version__ != "3.9.0" or source.read_text(encoding="utf8") != generate()
            or report["source"] != sha(source) or report["table"] != sha(directory / "table.npy")
            or [c["tokens"] for c in report["cases"]] != [1, 8, 15, 16, 17, 65]):
        raise ValueError("Changed source, Triton version or CPU reference")
    tree = ast.parse(source.read_text(encoding="utf8"))
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef)
                 and any(ast.unparse(d) == "triton.jit" for d in f.decorator_list)]
    env = dict(__name__="small_offline_fusion", triton=triton, tl=tl)
    exec(compile(tree, str(source.resolve()), "exec"), env)
    return env, report


def compile_all(ns, out):
    records = []

    def emit(name, args, constants, warps=4, aligned=False):
        fn = ns[name]
        sig = dict(zip((key for key in fn.arg_names if key not in constants), args, strict=True))
        opts = dict(num_warps=warps, enable_fp_fusion=False, num_stages=1)
        attrs = {(pos,): [["tt.divisibility", 16]] for pos, key in enumerate(fn.arg_names)
                 if aligned and sig.get(key, "").startswith("*")}
        obj = triton.compile(ASTSource(fn, signature=sig, constexprs=constants, attrs=attrs),
                             target=GPUTarget("hip", "gfx90a", 64), options=opts)
        path = out / f"{len(records):02}{name}"
        stats = inspect(obj, path, name)
        if name == "_small_prepare":
            ir = obj.asm["ttir"]
            rounded = re.search(r"(%\w+) = arith.truncf [^\n]*to tensor<4096xbf16>", ir)
            if (not rounded or f"arith.extf {rounded[1]} " not in ir or stats["fma_ir"]
                    or (constants["NV"] and not stats["f64_div"])):
                raise ValueError("Lost BF16 activation boundary or changed the quantiser arithmetic")
        if name == "_small_sum8" and not (stats["fp32_add"] or stats["packed_fp32_add"]):
            raise ValueError("Missing FP32 sum")
        records.append(dict(name=name, constants=constants, options=opts, signature=sig, aligned=aligned,
                            stats=stats, hsaco=sha(path.with_suffix(".hsaco"))))
        print(path.name, constants, warps, stats["vgpr_count"], stats["vgpr_spill_count"], flush=True)

    fp, bf, i = "*fp32", "*bf16", "*i32"
    emit("_small_activate", [i, fp, fp, bf], dict(K=INNER, B=4096))
    emit("_small_sum8", [bf, "*i1", bf], dict(H=HIDDEN, BLOCK=256), 1)
    for nv in (True, False):
        operand = "*fp16" if nv else bf
        const = dict(K=INNER, B=4096, NV=nv)
        emit("_quantize_rows", [bf, operand, fp], const)
        for aligned in (False, True):
            for warps in (2, 4, 8):
                emit("_small_prepare", [i, fp, fp, "*i64", "*i1", "i32", operand, fp], const, warps, aligned)
        emit("_grouped_mm", [operand, "*u8", "*u8", fp, fp, fp, i, i, i, bf, "i32"],
             dict(K=INNER, N=HIDDEN, REPEAT=1, NV=nv, BM=16, BN=32, BK=64))
    return dict(kernels=records, target="gfx90a", measured_occupancy=None)


def signed_w2(operand, peak, ids, nv, width=HIDDEN):
    """One signed unit in each output, all other weights are zero."""
    data = operand.view(np.float16).astype(np.float32) if nv else ref.unpack(operand)
    if nv:
        data *= peak[:, None] * np.float32(1 / 1536)
    expert = ids.reshape(-1, 1)
    selected = np.take_along_axis(data, (np.arange(width) + expert) % INNER, axis=1)
    out = ref.bf(selected * np.where(expert % 2, -1., 1.).astype(np.float32))
    out[(out & 32767) == 0] = 0  # the dot starts from positive zero
    return out


def packed_w2(kernel, operand, peak, ids, nv, rank):
    """Interpret the stock packed W2 first tile at full local-bank strides."""
    from fusion_interpret import buf, dot, ti
    count = ids.size
    local = ids.ravel() - rank * LOCAL
    experts = np.unique(local[(0 <= local) & (local < LOCAL)]).astype(np.int32)
    assert len(experts)
    sorted_rows = np.full((len(experts), 16), count, np.int32)
    weights = np.zeros((LOCAL, HIDDEN, INNER // (2 if nv else 1)), np.uint8)
    scales = np.zeros((LOCAL, HIDDEN, INNER // (16 if nv else 32)), np.uint8)
    for block, expert in enumerate(experts):
        active = np.flatnonzero(local == expert)
        assert len(active) <= 16
        sorted_rows[block, :len(active)] = active
        global_id = rank * LOCAL + int(expert)
        scales[expert, :32] = 56 if nv else 127
        for j in range(32):
            col = (global_id + j) % INNER
            if nv:
                weights[expert, j, col // 2] = (10 if global_id % 2 else 2) << (4 * (col % 2))
            else:
                weights[expert, j, col] = 184 if global_id % 2 else 56
    x = buf(operand.view(np.float16) if nv else operand, not nv)
    out = buf(np.zeros((count, HIDDEN), np.uint16), True)
    with patch.object(ti.InterpreterBuilder, "create_dot", dot):
        kernel[(len(experts), 1)](
            x, buf(weights), buf(scales), buf(peak), buf(np.ones(LOCAL, np.float32)),
            buf(np.ones(1, np.float32)), buf(sorted_rows), buf(experts),
            buf(np.array([len(experts)*16], np.int32)), out, count,
            K=INNER, N=HIDDEN, REPEAT=1, NV=nv, BM=16, BN=32, BK=64)
    assert not out.a[:, 32:].any()
    return out.a[:, :32]


def partials(down, padding):
    values = ref.unpack(down).reshape(-1, TOP, HIDDEN)
    result = np.zeros_like(values[:, 0])
    for i in range(4):
        result += (np.float32(0) + values[:, i]) + values[:, i+4]
    result[padding] = 0
    return ref.bf(result)


def check_case(env, data, nv, table):
    from fusion_interpret import buf, compare
    ids, gamma, pad = (data[k] for k in ("ids", "gamma", "padding"))
    pairs, activation = data["pairs"], data["activation"]
    tokens, rows = len(ids), ids.size
    expected = data["nv" if nv else "mx"]
    peak = data["peak"] if nv else np.zeros(rows, np.float32)
    case = dict(tokens=tokens, format="nvfp4" if nv else "mxfp8")
    args = dict(K=INNER, B=4096, NV=nv)

    def empty():
        return buf(np.zeros((rows, INNER), np.float16 if nv else np.uint16), not nv)

    base, base_peak = empty(), buf(np.zeros(rows, np.float32))
    env["_quantize_rows"][(rows,)](buf(activation, True), base, base_peak, **args)
    compare("unfused", case, expected, base.a.view(np.uint16))
    compare("unfused_peak", case, peak, base_peak.a)
    active = ~pad.repeat(TOP)
    raw = buf(np.zeros((rows, INNER), np.uint16), True)
    env["_small_activate"][(rows,)](buf(pairs.view(np.int32)), buf(gamma), table, raw,
                                     K=INNER, B=4096)
    compare("activation", case, activation[active], raw.a[active])
    owners = ids.ravel() // LOCAL
    assert ((owners >= 0) & (owners < TP)).all()
    gold = signed_w2(expected, peak, ids, nv)
    totals = np.zeros((tokens, HIDDEN), np.float32)
    active_per_rank, hashes, negative = [], [], []
    interpreted_columns = 0
    for rank in range(TP):
        context = dict(case, rank=rank)
        keep = (owners == rank) & active
        active_per_rank.append(int(keep.sum()))
        local_pairs = pairs.copy()
        local_pairs[~keep] = 0x7fc0  # poison every inactive W13 row
        actual, maximum = empty(), buf(np.zeros(rows, np.float32))

        def prepare(gains, first):
            env["_small_prepare"][(rows,)](buf(local_pairs.view(np.int32)), buf(gains), table,
                                            buf(ids), buf(pad), first, actual, maximum, **args)

        prepare(gamma, rank * LOCAL)
        operand = actual.a.view(np.uint16)
        compare("fused", context, expected[keep], operand[keep])
        compare("maximum", context, np.where(keep, peak, np.float32(0)), maximum.a)
        assert not operand[~keep].any()
        target = np.where(keep[:, None], gold, np.uint16(0))
        down = signed_w2(operand, maximum.a, ids, nv)
        compare("signed W2", context, target, down)
        if tokens == 8:
            tile = packed_w2(env["_grouped_mm"], operand, maximum.a, ids, nv, rank)
            compare("packed W2", context, target[:, :32], tile)
            interpreted_columns += int(keep.sum()) * 32
        out = buf(np.full((tokens, HIDDEN), 65535, np.uint16), True)
        down[~active] = 0x7fc0
        env["_small_sum8"][(tokens, HIDDEN // 256)](buf(down, True), buf(pad), out, H=HIDDEN, BLOCK=256)
        compare("rank combine", context, partials(target, pad), out.a)
        totals += ref.unpack(out.a)
        hashes.append(hashlib.sha256(out.a).hexdigest())
        if tokens == 8 and rank == 0:
            for label, gains, start in (("shifted gain", np.roll(gamma, 1, axis=1), 0),
                                        ("wrong shard", gamma, LOCAL)):
                operand.fill(0)
                prepare(gains, start)
                negative.append(compare(label, context, expected[keep], operand[keep], True))
    assert sum(active_per_rank) == int(active.sum()) and not totals[pad].any()
    return dict(case, exact=True, local_rows=active_per_rank, partial_sha256=hashes,
                packed_w2_active_outputs=interpreted_columns, failures_detected=negative,
                fp32_rank_order_sum_sha256=hashlib.sha256(totals).hexdigest())


def interpret(env, directory, report):
    from fusion_interpret import buf, cast, native_cast, ti
    table = buf(np.load(directory / "table.npy"))
    cases = []
    with patch.object(ti.InterpreterBuilder, "cast_impl", cast), np.errstate(
            invalid="ignore", divide="ignore", over="ignore"):
        for row in report["cases"]:
            path = directory / ("tokens-%d.npz" % row["tokens"])
            assert row["fixture"] == sha(path)
            with np.load(path) as data:
                for nv in (True, False):
                    cases.append(check_case(env, data, nv, table))
                    print(row["tokens"], "nvfp4" if nv else "mxfp8", "exact", flush=True)
    assert ti.InterpreterBuilder.cast_impl is native_cast
    return dict(cases=cases, numpy=np.__version__, interpreter=sha(ti.__file__),
                adapters=["BF16 widening and round-to-nearest-even", "FP32 dot for signed unit rows"],
                collective_execution=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compile", "interpret"))
    parser.add_argument("oracle", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if not __debug__ or (os.environ.get("TRITON_INTERPRET") == "1") != (args.mode == "interpret"):
        parser.error("Assertions required and TRITON_INTERPRET=1 only for interpretation")
    env, report = load(args.oracle)
    args.out.mkdir(parents=True)
    results = (compile_all(env, args.out) if args.mode == "compile"
               else interpret(env, args.oracle, report))
    save(args.out / "summary.json", dict(device_execution=False, synthetic=True, triton=triton.__version__,
                                        oracle=sha(args.oracle / "oracle.json"), source=report["source"], **results))
