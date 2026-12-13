"""Compile native Small TP8 kernels offline for gfx90a using the stock plugin."""
import argparse
import ast
import hashlib
from pathlib import Path

import triton
import triton.language as tl
import triton.language.extra.libdevice as tldevice
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2.io import save
from cdna2.layouts import SMALL
from cdna2.models import models
from cdna2.runtime import verified_site
from cdna2.stage import check_tree


def sources(site):
    build = verified_site(site)
    backend = site / "cdna2_inkling"
    check_tree(backend, "stock")
    ns = dict(__name__="small_offline", triton=triton, tl=tl, tldevice=tldevice)
    for name in ("cdna2", "norm", "attention", "sconv", "linear", "attn_res"):
        path = backend / "ops" / (name + ".py")
        tree = ast.parse(path.read_text(encoding="utf8"))
        tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef)
                     and any(ast.unparse(d).startswith("triton.jit") for d in f.decorator_list)]
        exec(compile(tree, str(path.resolve()), "exec"), ns)
    return build, ns


def compile_small(ns):
    rows = []

    def emit(name, args, warps=4, stages=None, fusion=False, **const):
        fn = ns[name]
        sig = dict(zip([k for k in fn.arg_names if k not in const], args, strict=True))
        opts = dict(num_warps=warps, enable_fp_fusion=fusion)
        if stages is not None:
            opts["num_stages"] = stages
        src = ASTSource(fn, signature=sig, constexprs=const)
        obj = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options=opts)
        blob = obj.asm["hsaco"]
        if not blob.startswith(b"\x7fELF") or "gfx90a" not in obj.asm["amdgcn"]:
            raise ValueError("Expected a gfx90a ELF")
        rows.append(dict(name=name, signature=sig, constants=const, options=opts,
                         bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest()))
        print(name, const, flush=True)

    bf, fp, i, j = "*bf16", "*fp32", "*i32", "*i64"
    for nv in (True, False):
        x = "*fp16" if nv else bf
        for repeat, k in ((8, 4608), (1, 2304)):
            emit("_quantize_rows", [bf, x, fp], K=k, B=triton.next_power_of_2(k), NV=nv)
            emit("_grouped_mm", [x, "*u8", "*u8", fp, fp, fp, i, i, i, bf, "i32"],
                 stages=1, K=k, N=4608, REPEAT=repeat, NV=nv, BM=16, BN=32, BK=64)

    # 48 query heads and eight KV heads, split eight ways. The layer-major
    # planner matches a 128 KiB convolution page with 256 attention tokens.
    for local in (True, False):
        for split, block_q in ((True, 2), (True, 4), (True, 8), (False, 16)):
            emit("_rel_attention_kernel", [bf]*4 + [fp, fp, i, i, i, "fp32"] + ["i32"]*16,
                 warps=4 if split else 8, stages=1, fusion=True, GROUP=6, D=128, PAGE=256,
                 E_PAD=1280, WINDOW=1023 if local else -1, DRAFT=False, SPLIT=split,
                 BLOCK_Q=block_q, BLOCK_H=8, BLOCK_N=64)
        emit("_attn_prologue_kernel", [bf]*9 + [j, j, i, j, i, i] + ["i32"]*17 +
             ["fp32"]*4 + [bf]*4 + [fp] + [bf]*3 + [i, i, "i32", "i32", "fp32"],
             W=4, D=128, DYNAMIC=not local, BT=4, HQ=6, D_REL=16, E=1024, SHIFT_W=1536,
             HAS_TAU=not local, BLOCK_HQ=16, BLOCK_E=256, QR_TOKENS=4)
    emit("_split_combine_kernel", [fp, fp, bf, bf, bf, i]+["i32"]*6, warps=1,
         H=6, D=128, GATED=True, BLOCK_S=64)
    emit("_gate_sink_kernel", [fp, bf, fp, bf, bf]+["i32"]*5, H=6, D=128, BLOCK=512)
    emit("_log_scaling_tau_kernel", [j, fp, "i32"], FLOOR=8192, ALPHA=0.1, BLOCK=256)
    emit("_rms_norm_kernel", [bf, bf, bf, "i32", "fp32"], warps=16, fusion=True,
         N=4608, BLOCK=8192)
    for bt, bc in ((1, 1024), (2, 512), (4, 256)):
        for residual, add in ((False, False), (False, True), (True, True)):
            emit("_sconv_kernel", [bf]*6 + [j, i, j, i, i] + ["i32"]*10 + ["fp32"],
                 W=4, OFF=4864 if add else 256, WS=4608, H=1, HAS_RES=residual,
                 HAS_ADDEND=add, BT=bt, BLOCK_C=bc, SKIP_IDLE_CACHE=bt == 4)
    # QKVR, query-only, K/V, dynamic taps, gate and output projections.
    for bm, bn in ((16, 32), (16, 64), (32, 64)):
        for n, k in ((1896, 4608), (1640, 4608), (128, 4608), (4, 4608),
                     (384, 4608), (4608, 768)):
            emit("_k_group_kernel", [bf, bf, fp if k > 1024 else bf, "i32"],
                 stages=1, N=n, K=k, BM=bm, BN=bn, SPLIT=k > 1024)
    for dtype in (bf, fp):
        emit("_k_group_sum_kernel", [fp, dtype, "i32"], fusion=True, GROUPS=5, BLOCK=1024)
    for stack in range(1, 9):
        for queries, add in ((1, False), (1, True), (3, False)):
            emit("_attn_res_row_kernel", [bf, bf, bf, fp, bf, bf, "i32", "i32", "fp32", "fp32"],
                 warps=8, D=4608, NUM_Q=queries, N_STACK=stack, HAS_ADDEND=add,
                 NORMALIZE=True, APPLY_NORM=True, BLOCK_N=triton.next_power_of_2(stack+1),
                 BLOCK_A=4096, BLOCK_B=512)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report file")
    fingerprint, env = sources(args.site)
    result = compile_small(env)
    save(args.output, dict(model=SMALL, revision=models()[SMALL]["revision"], tp=8,
                           build=fingerprint, triton=triton.__version__, device_execution=False,
                           target="gfx90a", kernels=result))
    print(f"Compiled {len(result)} cases offline")
