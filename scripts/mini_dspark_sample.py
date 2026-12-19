"""Triton CPU interpreter checks of vLLM proposal caching, acceptance and recovery."""
import argparse
import ast
import os
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import triton
import triton.language as tl
from triton.runtime import interpreter as ti

from cdna2.compat import check_release
from cdna2.io import save
from cdna2.runtime import source_dir
from dspark_interpret import Buffer
from scripts.mini_kv_replay import bf_words


@triton.jit
def log1p_reference(x):
    # No HIP libdevice in the interpreter. Fixtures use a well-separated
    # residual (ratio near zero), or drop the entry completely.
    return tl.log(1.0 + x)


def load(root):
    check_release(root)
    ns = dict(__name__="cpu_sampler", triton=triton, tl=tl, tldevice=NS(log1p=log1p_reference))
    for file in ("spec_decode/draft_logits", "sample/gumbel", "spec_decode/rejection_sampler_utils"):
        path = root / "vllm/v1/worker/gpu" / (file+".py")
        tree = ast.parse(path.read_bytes())
        tree.body = [n for n in tree.body if
                     (isinstance(n, ast.FunctionDef) and n.decorator_list and
                      ast.unparse(n.decorator_list[0]).startswith("triton.jit"))
                     or (isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) in
                         ("_DRAFT_NOISE_SALT", "_TL_RAND_MIN"))]
        exec(compile(tree, str(path.resolve()), "exec"), ns)
    return NS(**ns)


def run(root):
    if not __debug__ or triton.__version__ != "3.9.0" or os.getenv("TRITON_INTERPRET") != "1":
        raise ValueError("Use the pinned Triton CPU interpreter with assertions")
    api = load(root)
    # The interpreter can promote a scalar/vector predicate to an integer
    # array. Its native memory helpers accept only NumPy boolean masks.
    builder = ti.InterpreterBuilder
    load0, store0 = builder.create_masked_load, builder.create_masked_store
    def mask(m):
        assert np.all((m.data == 0) | (m.data == 1))
        return ti.TensorHandle(m.data.astype(np.bool_), tl.int1)
    with patch.multiple(builder,
                        create_masked_load=lambda s, p, m, *a: load0(s, p, mask(m), *a),
                        create_masked_store=lambda s, p, v, m, *a: store0(s, p, v, mask(m), *a)):
        return exercise(api)


def exercise(api):
    # A non-power-of-two vocabulary, non-contiguous rows and permuted slots.
    n, vocab = 4, 29
    slots = np.array([2, 0, 3, 1], np.int32)
    seeds = np.arange(43, 47, dtype=np.int64)
    temp = np.ones(n, np.float32)
    base = np.array([262144, 61, 1021, 33], np.int64)
    pos = base[:, None]+np.arange(8, dtype=np.int64)
    cache = np.zeros((n, 7, vocab), np.uint16)
    proposed = np.zeros((n, 8), np.int64)
    maxima = np.zeros(n, np.float32)
    for col in range(7):
        top = (slots*7+col) % vocab
        q = np.full((n, 32), -30, np.float32)
        q[np.arange(n), top] = 30
        words = (q.view(np.uint32) >> 16).astype(np.uint16)
        choice = np.full(n, -1, np.int64)
        api._gumbel_sample_kernel[(n, 1)](
            Buffer(choice), 1, Buffer(maxima), 1, bf_words(cache), 7*vocab, vocab,
            Buffer(np.array([col], np.int32)), None, 0, None, bf_words(words), 32, None, 0,
            Buffer(slots), Buffer(seeds), Buffer(base+col), Buffer(temp), vocab,
            BLOCK_SIZE=32, IS_DRAFTING=True, APPLY_TEMPERATURE=True, USE_FP64=False,
            PER_TOKEN_COL=False, HAS_BIAS=False)
        np.testing.assert_array_equal(choice, top)
        np.testing.assert_array_equal(cache[slots, col], words[:, :vocab])
        proposed[:, col+1] = choice

    # One logit block with exactly representable maximum and sum-exp. Each
    # request gets a different rejection depth or a target-only bonus.
    indices = Buffer(np.arange(0, 8*n+1, 8, dtype=np.int32))
    local_max = Buffer(np.full(n*8, 30, np.float32))
    local_sum = Buffer(np.ones(n*8, np.float32))
    for cycle in range(8):
        expected = (slots + cycle) % 8
        p = np.full((n, 8, vocab), -30, np.float32)
        target = np.column_stack([proposed[:, 1:], slots+3])
        target[np.arange(n), expected] = vocab-1
        np.put_along_axis(p, target[..., None], 30, axis=2)
        sampled = np.full((n, 8), -1, np.int64)
        lengths = np.full(n, -1, np.int32)
        p_lse, q_lse = (Buffer(np.zeros(n, np.float32)) for _ in range(2))
        api._rejection_kernel[(n,)](
            Buffer(sampled), 8, Buffer(lengths), p_lse, q_lse, Buffer(p), vocab,
            None, 0, local_max, 1, local_sum, 1, Buffer(proposed), bf_words(cache), 7*vocab, vocab,
            None, local_max, 1, local_sum, 1, indices, Buffer(slots), Buffer(temp), Buffer(seeds),
            Buffer(pos), None, None, None, 0, None, 0., 1, PADDED_VOCAB_NUM_BLOCKS=1,
            HAS_DRAFT_LOGITS=True, SYNTHETIC_MODE=False, USE_BLOCK_VERIFICATION=False, FLY_WINDOW_SIZE=0)
        np.testing.assert_array_equal(lengths, expected)
        for row, accepted in enumerate(lengths):
            np.testing.assert_array_equal(sampled[row, :accepted], proposed[row, 1:accepted+1])
        recovery = np.full(n, -1, np.int64)
        api._resample_kernel[(n, 1)](
            Buffer(recovery), 1, Buffer(maxima), 1, Buffer(p), vocab, p_lse, bf_words(cache),
            7*vocab, vocab, None, q_lse, Buffer(lengths), indices, Buffer(np.repeat(slots, 8)),
            Buffer(proposed), Buffer(temp), Buffer(seeds), Buffer(pos), None, None, 0, None, None, 0, 0,
            vocab, BLOCK_SIZE=32, HAS_DRAFT_LOGITS=True, USE_FP64=False, USE_BLOCK_VERIFICATION=False,
            CONTEXT_WIDTH=0, WATERMARK=False, DEDUPLICATE_CONTEXTS=False, SKIP_MASKED_BLOCKS=False)
        np.testing.assert_array_equal(recovery, vocab-1)
    return dict(device_execution=False, synthetic=True, vocab=vocab, draft_rows=n*7,
                rejected=n*7, bonus=n, temperature=1., log1p="log(1+x)")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--root", type=Path, default=source_dir())
    args = cli.parse_args()
    if args.output.exists():
        raise ValueError("Use a fresh result")
    save(args.output, run(args.root))
