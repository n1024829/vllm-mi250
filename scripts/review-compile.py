"""Offline gfx90a cross-compile for the measured target and Ergo merge."""
import argparse
import ast
import hashlib
from pathlib import Path
import re

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2.io import save, sha
from cdna2.runtime import verified_site
from cdna2.stage import check_tree


def compile_cases(site, output, *, parity=False):
    root = site/"cdna2_inkling"
    check_tree(root, "mini-parity" if parity else "measured")
    report = dict(build=verified_site(site), triton=triton.__version__, device_execution=False, kernels=[])
    ns = dict(__name__="review_kernels", triton=triton, tl=tl)
    for path in (root/"ops/cdna2.py", root/"ops/attention.py", site/"cdna2/triton_ops.py"):
        tree = ast.parse(path.read_text(encoding="utf8"))
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and any(ast.unparse(d).startswith("triton.jit") for d in n.decorator_list)]
        exec(compile(tree,str(path.resolve()),"exec"), ns)

    def emit(name, types, constants, warps=4, **options):
        fn = ns[name]
        signature = dict(zip([a for a in fn.arg_names if a not in constants], types, strict=True))
        opts = dict(num_warps=warps, num_stages=1, enable_fp_fusion=False)
        opts.update(options)
        obj = triton.compile(ASTSource(fn,signature=signature,constexprs=constants),
                             target=GPUTarget("hip","gfx90a",64), options=opts)
        blob = obj.asm["hsaco"]
        if not blob.startswith(b"\x7fELF") or "gfx90a" not in obj.asm["amdgcn"]:
            raise ValueError("Wrong target")
        if name == "_quantize_rows" and not re.search(r"arith\.muli[^\n]*:\s*i64", obj.asm["ttir"]):
            raise ValueError("Missing 64-bit activation offsets")
        report["kernels"].append(dict(name=name,sha256=hashlib.sha256(blob).hexdigest(),
                                      constants=constants,options=opts,bytes=len(blob)))
        print(name,constants,flush=True)

    bf, fp, i = "*bf16", "*fp32", "*i32"
    if parity:
        # The candidate uses the same target program for teacher, single
        # token and verification batches. Also compile both draft branches.
        for page in (16, 64, 128):
            for window in (1023, -1):
                for group, block_h in ((3, 4), (6, 8)):
                    emit("_rel_attention_kernel", [bf]*4+[fp,fp,i,i,i,"fp32"]+["i32"]*16,
                         dict(GROUP=group,D=128,PAGE=page,E_PAD=1280,WINDOW=window,DRAFT=False,
                              SPLIT=True,BLOCK_Q=64//block_h,BLOCK_H=block_h,BLOCK_N=64),
                         enable_fp_fusion=True)
                for split in (True, False):
                    emit("_rel_attention_kernel", [bf]*4+([fp,fp] if split else [bf,bf])+[i,i,i,"fp32"]+["i32"]*16,
                         dict(GROUP=3,D=128,PAGE=page,E_PAD=128,WINDOW=window,DRAFT=True,
                              SPLIT=split,BLOCK_Q=8,BLOCK_H=4,BLOCK_N=64), enable_fp_fusion=True)
        for gated, raw, block in ((True,False,64),(False,True,64),(False,False,4),(False,False,64)):
            emit("_split_combine_kernel",[fp,fp]+[fp if raw else bf]*3+[i]+["i32"]*6,
                 dict(H=24,D=128,GATED=gated,RAW=raw,BLOCK_S=block),1)
        save(output,report)
        return
    for nv in (True,False):
        x = "*fp16" if nv else bf
        for repeat,k in ((8,2304),(1,1152)):
            emit("_quantize_rows",[bf,x,fp],dict(K=k,B=triton.next_power_of_2(k),NV=nv))
            for bn in ((16,32) if nv else (32,)):
                emit("_grouped_mm",[x,"*u8","*u8",fp,fp,fp,i,i,i,bf,"i32"],
                     dict(K=k,N=2304,REPEAT=repeat,NV=nv,BM=16,BN=bn,BK=128 if nv else 64,LOADER=2),
                     2,waves_per_eu=3)
    for page in (16,64):
        for window in (1023,-1):
            for split, block_q in ((True,4), (False,4), (False,32)):
                emit("_rel_attention_kernel",[bf]*4+[fp,fp,i,i,i,"fp32"]+["i32"]*16,
                     dict(GROUP=3,D=128,PAGE=page,E_PAD=1280,WINDOW=window,DRAFT=False,SPLIT=split,
                          BLOCK_Q=block_q,BLOCK_H=4,BLOCK_N=64),
                     4 if block_q == 4 else 8, enable_fp_fusion=True)
    for block_s in (4,64):
        emit("_split_combine_kernel",[fp,fp,bf,bf,bf,i]+["i32"]*6,
             dict(H=24,D=128,GATED=True,BLOCK_S=block_s),1)
    emit("_gate_sink_kernel",[fp,bf,fp,bf,bf]+["i32"]*5,dict(H=24,D=128,BLOCK=512))
    emit("ergo_merge",[bf,bf,fp,fp,i,fp,bf],dict(WIDTH=8192,TOP=8,EPS=1e-12))
    report["ergo_source"] = sha(site/"cdna2/triton_ops.py")
    save(output,report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("site",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--parity", action="store_true", help="Compile only the Mini parity attention paths")
    args = cli.parse_args()
    compile_cases(args.site,args.output,parity=args.parity)
