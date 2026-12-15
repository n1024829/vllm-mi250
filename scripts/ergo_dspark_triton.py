"""Interpret or compile stock vLLM 0.35 Ergo draft input and greedy kernels offline."""

import argparse
import ast
import os
from pathlib import Path
import re

import numpy as np
import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from cdna2.compat import check_release
from cdna2.cpu_drafts import spec
from cdna2.io import save, sha
from dspark_interpret import Buffer


CONFIG = spec("ergo")["config"]
PREPARE = "_prepare_dflash_inputs_kernel"
FIRST = "_argmax_partial"
FINAL = "_argmax_finish"
LAUNCH = dict(SAMPLE_FROM_ANCHOR=True, PAD_SLOT_ID=-1, CP_SIZE=1, CP_INTERLEAVE=1,
              BLOCK_SIZE=128, NUM_PAD_PROGRAMS=32)
WIDTH = CONFIG["vocab_size"]
SPLITS = WIDTH // 4096


def kernels(source):
    check_release(source)
    ns = dict(__name__="ergo_dspark", triton=triton, tl=tl)
    hashes = {}
    for relative in ("cp_utils.py", "spec_decode/dflash/speculator.py", "sample/greedy_argmax.py"):
        file = source / "vllm/v1/worker/gpu" / relative
        hashes[relative] = sha(file)
        tree = ast.parse(file.read_text(encoding="utf8"))
        tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef)
                     and n.name in ("cp_local_slot", "_pad_dflash_inputs", PREPARE, FIRST, FINAL)]
        exec(compile(tree, str(file.resolve()), "exec"), ns)
    return ns, hashes


def compile_all(ns, directory):
    i, j, f = "*i32", "*i64", "*fp32"
    rows = []
    for name, pointers, constants, warps in (
        (PREPARE, [i, j, "*i1", i, i, j, j, j, j, j, j, f, j, j, i, i, i, i, i, i, f, j, i]
         + ["i32"] * 11, LAUNCH, 4),
        (FIRST, ["*bf16", f, i], dict(N=WIDTH, SX=WIDTH, SPLITS=SPLITS, BLOCK=4096), 4),
        (FINAL, [f, i, j], dict(SPLITS=SPLITS, BLOCK=SPLITS), 1),
    ):
        fn = ns[name]
        sig = dict(zip((key for key in fn.arg_names if key not in constants), pointers, strict=True))
        obj = triton.compile(ASTSource(fn, signature=sig, constexprs=constants),
                             target=GPUTarget("hip", "gfx90a", 64), options=dict(num_warps=warps))
        blob, asm = obj.asm["hsaco"], obj.asm["amdgcn"]
        if not blob.startswith(b"\x7fELF") or "gfx90a" not in asm:
            raise ValueError("Expected an AMD gfx90a ELF code object")
        path = directory / (name + ".hsaco")
        path.write_bytes(blob)
        stats = {field: int(re.search(r"\." + field + r":\s+(\d+)", asm)[1]) for field in
                 ("vgpr_count", "sgpr_count", "sgpr_spill_count", "vgpr_spill_count")}
        rows.append(dict(name=name, warps=warps, constants=constants, signature=sig,
                         sha256=sha(path), **stats))
    return dict(target="gfx90a", objects=rows)


def interpret(ns):
    # An anchor plus the preceding eight proposals produces nine target rows.
    # Vary the rejected suffix from 0 to 8, reverse request states and poison padding.
    def i32(*values):
        return np.array(values, dtype=np.int32)

    arrays = [np.full(32, 99, dtype=d) for d in
              ["int32", "int64", "bool", "int32", "int32"] + ["int64"]*6 + ["float32", "int64"]]
    mask = CONFIG["dflash_config"]["mask_token_id"]
    cases = 0
    for page in (16, 64):
        span = 32768 // page + 3
        pages = np.random.default_rng(205).permutation(np.arange(1, 2*span+1, dtype="int32"))
        starts = (32764, page-3)
        positions = np.r_[32764:32773, page-3:page+6].astype("int64")
        for rejected in range(9):
            inputs = [positions, i32(0, 9, 18), i32(1, 0), i32(71, 23), i32(32, 48),
                      i32(9-rejected, 1+rejected), i32(rejected, 8-rejected),
                      np.zeros(2, "float32"), np.zeros(2, "int64"), pages]
            ns[PREPARE][(34, 1)](*map(Buffer, arrays + inputs), span, mask, page, page,
                                8, 8, 3, 24, CONFIG["max_position_embeddings"], 0, 2, **LAUNCH)
            eq = np.testing.assert_array_equal
            eq(arrays[0][:24], [23] + [mask]*7 + [71] + [mask]*7 + [0]*8)
            eq(arrays[2][:24], [False]*16 + [True]*8)
            eq(arrays[3][:4], [0, 8, 16, 16])
            eq(arrays[8][:24], list(range(16)) + [0]*8)
            eq(arrays[10][:24], [1]*8 + [0]*8 + [-1]*8)
            eq(arrays[5][16:24], [-1]*8)
            for r, n in enumerate((9-rejected, 1+rejected)):
                start = starts[r]
                end = start+n
                a, b = slice(8*r, 8*r+8), slice(9*r, 9*r+9)

                def slot(pos):
                    return int(pages[r*span + pos//page]) * page + pos % page

                eq(arrays[1][a], np.arange(end, end+8))
                eq(arrays[4][r], end+8)
                eq(arrays[5][a], [slot(p) for p in range(end, end+8)])
                eq(arrays[6][b], list(range(start, end)) + [0]*(9-n))
                eq(arrays[7][b], [slot(p) for p in range(start, end)] + [-1]*(9-n))
                eq(arrays[9][a], np.arange(end+1, end+9))
            cases += 1

    # FP32 interpreter inputs with BF16-exact values. Maxima include split ties and NaNs.
    data = np.zeros((4, WIDTH), dtype="float32")
    data[0, 4095:4097] = 2
    data[1, -1] = 1
    data[2] = np.nan
    data[3, 2] = np.nan
    data[3, WIDTH//2+3] = 2
    values = np.empty((4, SPLITS), dtype="float32")
    ids = np.empty((4, SPLITS), dtype="int32")
    result = np.empty(4, dtype="int64")
    ns[FIRST][(4, SPLITS)](*map(Buffer, (data, values, ids)), WIDTH, WIDTH, SPLITS, 4096)
    ns[FINAL][(4,)](*map(Buffer, (values, ids, result)), SPLITS, SPLITS)
    np.testing.assert_array_equal(result, [4095, WIDTH-1, 0, WIDTH//2+3])
    return dict(mixed_rejection_cases=cases, pages=[16, 64], greedy_ids=result.tolist(),
                greedy_dtype="float32", synthetic=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("interpret", "compile"))
    cli.add_argument("output", type=Path)
    cli.add_argument("--source", type=Path, default=Path("staging/vllm-0.35.0"))
    args = cli.parse_args()
    if triton.__version__ != "3.9.0" or (os.environ.get("TRITON_INTERPRET") == "1") != (args.mode == "interpret"):
        cli.error("Require Triton 3.9.0 and TRITON_INTERPRET=1 only for interpretation")
    ns, hashes = kernels(args.source)
    args.output.mkdir(parents=True)
    result = interpret(ns) if args.mode == "interpret" else compile_all(ns, args.output)
    save(args.output / "report.json", dict(device_execution=False, triton=triton.__version__,
                                           sources=hashes, **result))
    print(result)
