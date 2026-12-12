"""Compile the pinned DFlash2 kernels offline without installing vLLM or PyTorch."""
import argparse
import ast
import hashlib
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2.compat import check_release
from cdna2.io import save
from cdna2.runtime import runtime


def kernels(source):
    # Load only Triton functions and their constexpr globals. Preserve the
    # real source locations for Triton's inspect.getsource and diagnostics.
    check_release(source)
    namespace = {"triton": triton, "tl": tl, "__name__": "dflash_offline"}
    for path in ("model_executor/models/qwen3_dflash2.py", "v1/worker/gpu/sample/gumbel.py",
                 "v1/worker/gpu/spec_decode/dflash2/speculator.py"):
        file = source / "vllm" / path
        tree = ast.parse(file.read_text(encoding="utf-8"))
        tree.body = [node for node in tree.body
                     if (isinstance(node, ast.FunctionDef)
                         and any(ast.unparse(d) == "triton.jit" for d in node.decorator_list))
                     or (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) in
                         ("_TL_RAND_MIN", "_DRAFT_NOISE_SALT"))]
        exec(compile(tree, str(file.resolve()), "exec"), namespace)
    return namespace


def compile_kernel(fn, types, **constants):
    names = fn.arg_names
    if set(names[len(types):]) != constants.keys():
        raise ValueError(f"Review {fn.__name__} signature against the pin")
    signatures = dict(zip(names[:len(types)], types, strict=True))
    src = ASTSource(fn=fn, signature=signatures, constexprs=constants)
    code = triton.compile(src, target=GPUTarget("hip", "gfx90a", 64), options={"num_warps": 4})
    blob = code.asm["hsaco"]
    if not blob.startswith(b"\x7fELF") or "gfx90a" not in code.asm["amdgcn"]:
        raise ValueError("Expected a gfx90a code object")
    return dict(name=fn.__name__, signature=signatures, constants=constants, bytes=len(blob),
                sha256=hashlib.sha256(blob).hexdigest())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    fns = kernels(args.source)
    results = [
        compile_kernel(fns["_dflash2_grouped_conv_kernel"], ["*bf16"] * 4 + ["i32"] * 5,
                       NUM_CHANNELS=2304, BLOCK_SIZE=8, GROUP_SIZE=16, TAPS=2, ELEMENT_BLOCK=512),
        compile_kernel(fns["_dflash2_score_edges_kernel"],
                       ["*bf16", "*bf16", "*i64", "*fp32", "*bf16", "*i32", "*fp32", "i32", "i32"],
                       NUM_STEPS=7, TOP_K=16, RANK=256, BLOCK_K=16, BLOCK_R=256),
        compile_kernel(fns["_selector_walk_kernel"],
                       ["*fp32", "*i64", "*i64", "*i64", "*fp32", "*i64", "*i64", "*fp32"],
                       num_steps=7, top_k=16, BLOCK_K=16, SAMPLE_PROBABILISTIC=False, USE_FP64=False),
    ]
    save(args.output, dict(vllm=runtime()["vllm_commit"], triton=triton.__version__,
                           target="gfx90a", executed=False, kernels=results))
    print(f"Compiled {len(results)} gfx90a kernels with Triton {triton.__version__}")


if __name__ == "__main__":
    main()
