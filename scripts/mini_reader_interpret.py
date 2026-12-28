"""Optional CPU-only differential replay of the same Triton sources used for compilation."""

import argparse
import os
from unittest.mock import patch

import numpy as np
import torch

from scripts.mini_reader_build import ARMS, extract, reconstruct
from scripts.mini_reader_replay import CASES, LOG2E, bf, dot, inputs, replay


def kernels():
    import linecache

    import triton
    import triton.language as tl

    if os.environ.get("TRITON_INTERPRET") != "1" or triton.__version__ != "3.9.0":
        raise ValueError("Requires TRITON_INTERPRET=1 and Triton 3.9.0")
    source = extract("_rel_attention_kernel")
    code = "\n".join(
        [
            extract("_sigmoid"),
            extract("_split_combine_kernel"),
            *(reconstruct(source, a, 12)[0] for a in ARMS),
        ]
    )
    name = "<mini_cpu_reader>"
    linecache.cache[name] = (len(code), None, code.splitlines(True), name)
    ns = dict(triton=triton, tl=tl, __name__="mini_cpu_reader")
    exec(compile(code, name, "exec"), ns)
    return ns


def fixed_math():
    # Mirror the archived interpreter corrections. No change outside this scope.
    import triton.language as tl
    import triton.runtime.interpreter as ti

    original = ti.InterpreterBuilder.cast_impl

    def cast(self, x, dtype):
        if x.dtype.scalar == tl.float32 and dtype.scalar == tl.bfloat16:
            return ti.TensorHandle((bf(x.data).view(np.uint32) >> 16).astype(np.uint16), tl.bfloat16)
        return original(self, x, dtype)

    def product(self, a, b, d, *args):
        def unpack(t):
            if t.dtype.scalar != tl.bfloat16 or t.data.dtype != np.uint16:
                raise ValueError("BF16 operands required")
            return (t.data.astype(np.uint32) << 16).view(np.float32)

        return ti.TensorHandle(d.data + dot(unpack(a), unpack(b), 8), tl.float32)

    return patch.multiple(ti.InterpreterBuilder, create_dot=product, cast_impl=cast)


def launch(ns, arm, data, offset):
    def b(t):
        return torch.tensor(t, dtype=torch.bfloat16, device="cpu")

    q, bias, gate, sink, kv, table, cu, seq = data
    n, nt, h = len(seq), len(q), 12
    heads = slice(3 * offset, 3 * offset + h)
    parts = torch.zeros((3, nt, h, 128), device="cpu")
    masses = torch.full((h, 3, nt), -torch.inf, device="cpu")
    store = b(kv)[:, offset:]
    ptr = torch.from_numpy(cu)
    ns["_reader_" + arm][(2, 4, n)](
        b(q)[:, heads],
        store[:, :, :, :128],
        store[:, :, :, 128:],
        b(bias)[:, heads],
        parts,
        masses,
        torch.from_numpy(table),
        torch.from_numpy(seq),
        ptr,
        float(LOG2E / np.sqrt(128)),
        2,
        nt,
        3072,
        128,
        65536,
        256,
        8192,
        65536,
        256,
        8192,
        30720,
        1280,
        h * 128,
        128,
        3 * nt,
        6,
        GROUP=3,
        D=128,
        PAGE=32,
        E_PAD=1280,
        WINDOW=-1,
        DRAFT=False,
        SPLIT=True,
        BLOCK_Q=16 if arm == "control" else 8,
        BLOCK_H=4,
        BLOCK_N=64,
    )
    merge = ns["_split_combine_kernel"][(nt, h)]
    raw = torch.full((nt, h, 128), torch.nan, device="cpu")
    lse = torch.full((h, nt), torch.nan, device="cpu")
    y = torch.full_like(raw, 42, dtype=torch.bfloat16)
    merge(
        parts,
        masses,
        lse,
        lse,
        raw,
        ptr,
        n,
        3,
        nt,
        3 * nt,
        nt,
        h * 128,
        H=h,
        D=128,
        BLOCK_S=64,
        GATED=False,
        RAW=True,
    )
    merge(
        parts,
        masses,
        b(gate[:, heads]),
        b(sink[:, heads]),
        y,
        ptr,
        n,
        3,
        nt,
        3 * nt,
        h * 128,
        h,
        H=h,
        D=128,
        BLOCK_S=64,
        GATED=True,
        RAW=False,
    )
    live = int(cu[-1])
    if (
        not torch.isnan(raw[live:]).all()
        or y[live:].any()
        or not torch.isfinite(raw[:live]).all()
        or not torch.isfinite(lse[:, :live]).all()
        or not torch.isfinite(y).all()
    ):
        raise ValueError("masked output")
    return (parts, masses, raw[:live], lse[:, :live], y)


def main():
    ns = kernels()
    with fixed_math():
        for case in CASES:
            data = inputs(*case)
            for change in (False, True):
                if change:
                    data[5][0, 1] = len(data[4]) - 1
                for offset in (0, 4):
                    ref = launch(ns, "control", data, offset)
                    for arm in ("q8", "kq16", "kq32"):
                        out = launch(ns, arm, data, offset)
                        if not all(torch.equal(x, y) for x, y in zip(ref, out, strict=True)):
                            raise ValueError((case, offset, arm))
                    # Compare all live partials with a separately indexed CPU implementation.
                    for req, m in enumerate(case[-1]):
                        if not m:
                            continue
                        t = int(data[6][req])
                        for k in range(4):
                            expected = replay(data, req, k + offset)
                            parts = ref[0][:, t : t + m, 3 * k : 3 * k + 3].reshape(3, m * 3, 128)
                            np.testing.assert_allclose(
                                parts.numpy(), expected["partial"], atol=1e-6, rtol=2e-6
                            )
            print(case, "both slices and replacement pass", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__).parse_args()
    main()
