"""Offline-only candidate. Fuse BF16 conversion and projection, retaining all FP32 logits."""
import argparse
import os
from pathlib import Path
import tempfile
from unittest.mock import patch

import numpy as np
import triton
import triton.language as tl

from cdna2.io import sha,save
from cdna2.mistral5_launch import OPTIONS


@triton.jit
def project_logits(X, W, Y, V:tl.constexpr, K:tl.constexpr, BN:tl.constexpr, BK:tl.constexpr):
    tl.static_assert(K % BK == 0 and V % BN == 0)
    row = tl.program_id(0).to(tl.int64)
    n = tl.program_id(1).to(tl.int64)*BN + tl.arange(0, BN)
    block = tl.zeros((BN,BK),tl.float32)
    for start in range(0,K,BK):
        col = start + tl.arange(0,BK)
        x = tl.load(X + row*K + col)
        w = tl.load(W + n[:,None]*K + col[None,:])
        block += x[None,:].to(tl.float32) * w.to(tl.float32)
    tl.store(Y + row*V + n, tl.sum(block,1))


def compile_head():
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource
    from fusion_compile import inspect
    signature = dict(X="*bf16",W="*bf16",Y="*fp32")
    constants = dict(V=262144,K=3072,BN=16,BK=128)
    src = ASTSource(project_logits,signature=signature,constexprs=constants)
    obj = triton.compile(src,target=GPUTarget("hip","gfx90a",64),options=OPTIONS)
    with tempfile.TemporaryDirectory() as folder:
        stats = inspect(obj,Path(folder)/"project_logits","project_logits")
    if any(stats[k] for k in ("vgpr_spill_count","sgpr_spill_count","private_segment_fixed_size","scratch_ops")):
        raise ValueError(stats)
    return dict(constants=constants,stats=stats)


def replay(path):
    from fusion_interpret import buf,cast,ti
    from fusion_reference import unpack
    with np.load(path,allow_pickle=False) as f:
        x,w,ids,winners = (f[k] for k in ("x","w","ids","winners"))
    if (x.shape != (40,3072) or w.shape != (len(ids),3072) or len(ids)%16 or
            x.dtype != np.uint16 or w.dtype != np.uint16 or not np.isin(winners,ids).all()):
        raise ValueError("Wrong input geometry")
    result = buf(np.full((len(x),len(w)),np.nan,np.float32))
    with patch.object(ti.InterpreterBuilder,"cast_impl",cast):
        project_logits[(len(x),len(w)//16)](buf(x,True),buf(w,True),result,
                                             V=len(w),K=3072,BN=16,BK=128,**OPTIONS)
    expected = (unpack(x).astype(np.float64) @ unpack(w).astype(np.float64).T).astype(np.float32)
    error = np.abs(result.a-expected)
    if not np.isfinite(error).all() or not np.array_equal(ids[expected.argmax(1)],winners):
        raise ValueError("Invalid oracle or output")
    return dict(fixture=sha(path),rows=len(x),sampled_words=len(w),scores=int(expected.size),
                exact=int((error==0).sum()),max_error=float(error.max()),
                top_matches=int((ids[result.a.argmax(1)]==winners).sum()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("compile","interpret"))
    cli.add_argument("out",type=Path)
    cli.add_argument("--fixture",type=Path)
    args = cli.parse_args()
    if (args.out.exists() or triton.__version__!="3.9.0" or
            os.environ.get("TRITON_INTERPRET")!=str(int(args.mode=="interpret"))):
        cli.error("Require fresh destination and matching offline interpreter mode")
    result = compile_head() if args.mode=="compile" else replay(args.fixture)
    save(args.out,dict(mode=args.mode,device_execution=False,compiler=triton.__version__,
                       source=sha(__file__),**result))
