"""Cross-compile the actual Ergo component kernels without a GPU or vLLM."""

import argparse
import hashlib
from pathlib import Path
import re

import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2 import triton_ops as ops
from cdna2.io import save, sha


def compile_ergo(output):
    output.mkdir(parents=True, exist_ok=False)
    objects = []
    bf, fp, u8, ids = "*bf16", "*fp32", "*u8", "*i32"

    def emit(case, kernel, dtypes, **constants):
        names = [name for name in kernel.arg_names if name not in constants]
        signature = dict(zip(names, dtypes, strict=True))
        source = ASTSource(kernel, signature=signature, constexprs=constants)
        options = dict(num_warps=4, enable_fp_fusion=kernel is not ops.ergo_merge)
        compiled = triton.compile(source, target=GPUTarget("hip", "gfx90a", 64), options=options)
        blob = compiled.asm["hsaco"]
        if not blob.startswith(b"\x7fELF") or "gfx90a" not in compiled.asm["amdgcn"]:
            raise ValueError("Wrong code object target")
        if kernel is ops.grouped_matvec and not re.search(
                r"arith\.(muli|shli)[^\n]*:\s*i64", compiled.asm["ttir"]):
            raise ValueError("Missing wide expert offset")
        (output / (case + ".hsaco")).write_bytes(blob)
        objects.append(dict(case=case, kernel=kernel.__name__, signature=signature,
                            constants=constants, options=options, bytes=len(blob),
                            sha256=hashlib.sha256(blob).hexdigest()))
        print(case, len(blob), flush=True)

    for width, mid in ((128, 128), (8192, 4096)):
        fmt = dict(ROW_GROUP=1, GROUP=32, FMT="mxfp4", BLOCK=256)
        for direction, k, n in (("up", width, mid), ("down", mid, width)):
            label = f"{width}-{direction}"
            emit(label + "-packed", ops.packed_matvec, [bf, u8, u8, fp], K=k, N=n, OUTER=1., **fmt)
            for fused in ([False, True] if direction == "up" else [False]):
                emit(label + ("-relu2" if fused else "-grouped"), ops.grouped_matvec,
                     [bf, u8, u8, ids, bf], K=k, N=n, ACTIVE=8, SLOTTED=direction == "down",
                     RELU2=fused, **fmt)
        emit(f"{width}-merge", ops.ergo_merge, [bf, bf, fp, fp, ids, fp, bf],
             WIDTH=width, TOP=8, EPS=1e-12)
    save(output / "manifest.json", dict(target="gfx90a", device_execution=False,
          triton=triton.__version__, source_sha256=sha(ops.__file__), objects=objects))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    compile_ergo(parser.parse_args().output)
