"""Interpret or compile stock vLLM 0.35 Ergo draft input and greedy kernels offline."""

import argparse
import ast
import os
from pathlib import Path

import numpy as np
import triton
import triton.language as tl

from cdna2.compat import check_release
from cdna2.cpu_drafts import spec
from cdna2.io import save, sha
from cdna2.runtime import source_dir
from dspark_interpret import Buffer, mixed_pages
from dspark_triton import PREPARE, PREPARE_ARGS, compile_kernel, prepare_constants, save_object


CONFIG = spec("ergo")["config"]
FIRST = "_argmax_partial"
FINAL = "_argmax_finish"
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
        (PREPARE, PREPARE_ARGS, prepare_constants(sample_from_anchor=True), 4),
        (FIRST, ["*bf16", f, i], dict(N=WIDTH, SX=WIDTH, SPLITS=SPLITS, BLOCK=4096), 4),
        (FINAL, [f, i, j], dict(SPLITS=SPLITS, BLOCK=SPLITS), 1),
    ):
        sig, blob, asm = compile_kernel(ns[name], pointers, constants, dict(num_warps=warps))
        path = directory / (name + ".hsaco")
        digest, stats = save_object(path, blob, asm)
        rows.append(dict(name=name, warps=warps, constants=constants, signature=sig,
                         sha256=digest, **stats))
    return dict(target="gfx90a", objects=rows)


def interpret(ns):
    mask = CONFIG["dflash_config"]["mask_token_id"]
    cases = 0
    for page in (16, 64):
        span = 32768 // page + 3
        pages = np.random.default_rng(205).permutation(np.arange(1, 2*span+1, dtype="int32"))
        for arrays, ends in mixed_pages(
            ns[PREPARE], sample_from_anchor=True, steps=8, starts=(32764, page-3), page=page,
            table=pages, anchors=(71, 23), prefill=(32, 48), mask=mask, max_len=CONFIG["max_position_embeddings"],
        ):
            # Ergo samples all eight queries, each predicting the next position.
            np.testing.assert_array_equal(arrays[8][:24], list(range(16)) + [0]*8)
            np.testing.assert_array_equal(arrays[10][:24], [1]*8 + [0]*8 + [-1]*8)
            for req, end in enumerate(ends):
                np.testing.assert_array_equal(arrays[9][req*8:req*8+8], np.arange(end+1, end+9))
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
    cli.add_argument("--source", type=Path, default=source_dir())
    args = cli.parse_args()
    if triton.__version__ != "3.9.0" or (os.environ.get("TRITON_INTERPRET") == "1") != (args.mode == "interpret"):
        cli.error("Require Triton 3.9.0 and TRITON_INTERPRET=1 only for interpretation")
    ns, hashes = kernels(args.source)
    args.output.mkdir(parents=True)
    result = interpret(ns) if args.mode == "interpret" else compile_all(ns, args.output)
    save(args.output / "report.json", dict(device_execution=False, triton=triton.__version__,
                                           sources=hashes, **result))
    print(result)
