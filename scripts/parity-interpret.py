"""CPU replay of the locked target attention kernels, including a negative control.

Run with TRITON_INTERPRET=1 and pinned Triton 3.9.0. No device execution.
"""

import argparse
import ast
import inspect
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
import triton
import triton.language as tl
import triton.runtime.interpreter as ti

from cdna2.io import save, sha
from cdna2.runtime import verified_site
from cdna2.stage import check_tree
from dspark_interpret import Buffer

assert __debug__ and os.environ["TRITON_INTERPRET"] == "1" and triton.__version__ == "3.9.0"


def kernels(root, profile):
    check_tree(root, profile)
    source = root / "ops/attention.py"
    tree = ast.parse(source.read_text())
    names = {"_rel_attention_kernel", "_split_combine_kernel", "_sigmoid"}
    tree.body = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name in names]
    assert len(tree.body) == len(names)
    env = dict(__name__="attention_only", triton=triton, tl=tl)
    exec(compile(tree, str(source), "exec"), env)
    return env


def bf(data):
    x = np.ascontiguousarray(data, dtype=np.float32)
    a = x.view(np.uint32)
    b = Buffer(((a + 0x7FFF + ((a >> 16) & 1)) >> 16).astype(np.uint16))
    b.dtype = "bfloat16"
    return b


def restore(x):
    return (x.a.astype(np.uint32) << 16).view(np.float32)


def buf(a):
    return Buffer(np.ascontiguousarray(a, dtype=np.int32))


# The pinned interpreter multiplies BF16 storage words as integers and
# truncates casts. Reject unexpected native behavior and scope both adapters.
orig = ti.InterpreterBuilder.create_dot


def dot(self, a, b, d, input_precision, max_num_imprecise_acc):
    def unpack(t):
        if t.dtype.scalar == tl.bfloat16:
            assert t.data.dtype == np.uint16
            return ti.TensorHandle((t.data.astype(np.uint32) << 16).view(np.float32), tl.float32)
        return t

    # CPU BLAS can give the bottom rows a different accumulation order.
    # Use one fixed FP32 reduction for every row, without emulating MFMA.
    left, right = unpack(a).data, unpack(b).data
    result = d.data.copy()
    for i in range(left.shape[1]):
        result += left[:, i, None] * right[i, None, :]
    return ti.TensorHandle(result, tl.float32)


def tiny_dot():
    a = ti.TensorHandle(bf(np.ones((16, 16))).a, tl.bfloat16)
    c = ti.TensorHandle(np.zeros((16, 16), np.float32), tl.float32)
    r = ti.InterpreterBuilder().create_dot(a, a, c, None, 0).data
    assert (r == r[0, 0]).all()
    return float(r[0, 0])


native = tiny_dot()
assert native != 16
print("Stock BF16 ones dot", native, "expected 16.0", flush=True)
cast0 = ti.InterpreterBuilder.cast_impl


def cast(self, t, dtype):
    if t.dtype.scalar == tl.float32 and dtype.scalar == tl.bfloat16:
        assert np.isfinite(t.data).all()
        return ti.TensorHandle(bf(t.data).a, tl.bfloat16)
    return cast0(self, t, dtype)


def round_check():
    values = np.array([0.8420844078063965, 1.00390625, 1.01171875, -1.01171875], np.float32)
    raw = ti.InterpreterBuilder().cast_impl(ti.TensorHandle(values, tl.float32), tl.bfloat16).data
    return (raw.astype(np.uint32) << 16).view(np.float32).tolist()


prior = round_check()
print("Stock FP32 to BF16", prior, flush=True)
rounding_expected = [0.84375, 1.0, 1.015625, -1.015625]
assert prior != rounding_expected
shim = patch.multiple(ti.InterpreterBuilder, create_dot=dot, cast_impl=cast)


H, D, E = 3, 128, 1280


def inputs(length, page, seed):
    rng = np.random.default_rng(seed)
    pages = (length + page - 1) // page

    def sample(*shape):
        return rng.normal(size=shape) * 0.4 if seed else np.zeros(shape)

    q = sample(length, H, D)
    k, v = (sample(pages * page, D) for _ in range(2))
    gate, sink = sample(length, H, D), sample(length, H)
    # Absolute positions are remapped to each query tile's sheared layout.
    bias = sample(length, H) * 0.1
    if not seed:
        v[length - 1] = 1
        bias[-1] = -0.171875
    return q, k, v, gate, sink, bias


def launch(env, x, page, length, n, splits, window, parity=True, padding=0):
    q, k, v, gate, sink, bias = x
    pages = len(k) // page
    past, nt = length - n, n + padding
    shear = np.zeros((nt, H, E), np.float32)
    for i in range(n):
        end = past + min((i // 128 + 1) * 128, n)
        start = ((end + 127) // 128) * 128 - E
        j = max(0, past + i + 1 - 1024)
        assert start <= j
        shear[i, :, j - start : past + i + 1 - start] = bias[j : past + i + 1].T
    tiles = (len(k) + 63) // 64
    if window >= 0:
        tiles = min(tiles, (window + 63) // 64 + 1)
    count = tiles if parity else splits
    parts = Buffer(np.zeros((count, nt, H, D), np.float32))
    mass = Buffer(np.full((H, count, nt), -np.inf, np.float32))
    cu = buf([0, n])
    qb = 16 if parity else 4
    # Only the stock control computes log2(0) for an empty physical split.
    with np.errstate(divide="raise" if parity else "ignore"):
        env["_rel_attention_kernel"][(((n + qb - 1) // qb) * splits, 1, 1)](
            bf(q[past:length]),
            bf(k),
            bf(v),
            bf(shear),
            parts,
            mass,
            buf(np.arange(pages)),
            buf([length]),
            cu,
            1.4426950408889634 / D**0.5,
            splits,
            nt,
            H * D,
            D,
            page * D,
            D,
            D,
            page * D,
            D,
            D,
            H * E,
            E,
            H * D,
            D,
            count * nt,
            pages,
            GROUP=H,
            D=D,
            PAGE=page,
            E_PAD=E,
            WINDOW=window,
            DRAFT=False,
            SPLIT=True,
            BLOCK_Q=qb,
            BLOCK_H=4,
            BLOCK_N=64,
        )
    out = bf(np.full((nt, H, D), 42))
    combine = env["_split_combine_kernel"][(nt, H)]
    combine(
        parts,
        mass,
        bf(gate[past:length]),
        bf(sink[past:length]),
        out,
        cu,
        1,
        count,
        nt,
        count * nt,
        H * D,
        H,
        H=H,
        D=D,
        GATED=True,
        BLOCK_S=64 if parity or count > 4 else 4,
    )
    y = restore(out)
    assert np.isfinite(y).all() and not y[n:].any()
    if not parity:
        return y
    raw = Buffer(np.full(y.shape, np.nan, np.float32))
    lse = Buffer(np.full((H, nt), np.nan, np.float32))
    combine(
        parts,
        mass,
        lse,
        lse,
        raw,
        cu,
        1,
        count,
        nt,
        count * nt,
        nt,
        H * D,
        H=H,
        D=D,
        GATED=False,
        RAW=True,
        BLOCK_S=64,
    )
    assert np.isnan(raw.a[n:]).all() and np.isnan(lse.a[:, n:]).all()
    for i in range(n):
        stop = past + i + 1
        lo = max(0, stop - 1 - window) if window >= 0 else 0
        used = (stop + 63) // 64 - lo // 64
        assert np.isfinite(mass.a[:, :used, i]).all() and np.isneginf(mass.a[:, used:, i]).all()
        assert not parts.a[used:, i].any()
    return [parts.a.transpose(1, 0, 2, 3), mass.a.transpose(2, 0, 1), raw.a, lse.a.T, y]


def reference(x, length, window):
    q, k, v, gate, sink, bias = (restore(bf(t)).astype(np.float64) for t in x)
    j = length - 1
    lo = max(0, j - window) if window >= 0 else 0
    scores = q[j] @ k[lo:length].T / D**0.5
    extent = min(1024, length - lo)
    scores[:, -extent:] += bias[length - extent : length].T
    weights = np.exp(scores)
    lse = np.log(weights.sum(axis=1))
    raw = weights @ v[lo:length] / weights.sum(axis=1, keepdims=True)
    gated = raw / (1 + np.exp(-gate[j])) / (1 + np.exp(sink[j] - lse))[:, None]
    return raw, lse, gated


def replay(old, new):
    records = []
    for page in (16, 64):
        for length in (832, 833):
            x = inputs(length, page, 0)
            baseline = [launch(old, x, page, length, 1, s, 1023, False) for s in (13, 17)]
            fixed = [launch(new, x, page, length, 1, s, 1023)[-1] for s in (1, 13, 17)]
            a, b = [float(t.flat[0]) for t in baseline]
            assert (a == b) == (length == 832)
            if length == 833:
                assert [a, b] == [0.000507354736328125, 0.0005035400390625]
            assert all((t == b).all() for t in fixed)
            records.append(dict(page=page, keys=length, stock_13_17=[a, b], fixed_1_13_17=[b] * 3))
        for length, n, window, indices in (
            (144, 144, -1, [0, 127, 128, 131, 132, 143]),
            (2049, 17, 1023, [0, 1, 15, 16]),
            (2049, 17, -1, [0, 1, 15, 16]),
        ):
            x = inputs(length, page, 71)
            teacher = launch(new, x, page, length, n, 1, window, padding=2)
            maxima = np.zeros(3)
            for i in indices:
                stop = length - n + i + 1
                for size, s in ((1, 13), (1, 17), (8, 13), (8, 17)):
                    if size > stop:
                        continue
                    single = launch(new, x, page, stop, size, s, window, padding=1)
                    for name, a, b in zip(
                        ("parts", "log2", "raw", "lse", "gated"), teacher, single, strict=True
                    ):
                        if a[i].tobytes() != b[size - 1].tobytes():
                            d = a[i].view(np.int32) != b[size - 1].view(np.int32)
                            raise AssertionError(
                                (
                                    page,
                                    length,
                                    window,
                                    i,
                                    size,
                                    s,
                                    name,
                                    d.sum(),
                                    a[i][d][:5],
                                    b[size - 1][d][:5],
                                )
                            )
                for j, (got, expected) in enumerate(
                    zip(teacher[2:], reference(x, stop, window), strict=True)
                ):
                    diff = np.abs(got[i] - expected).max()
                    assert diff < (0.005, 0.00001, 0.005)[j], diff
                    maxima[j] = max(diff, maxima[j])
            records.append(
                dict(
                    page=page,
                    keys=length,
                    queries=n,
                    window=window,
                    rows=indices,
                    compared_query_sizes=[1, 8],
                    splits=[13, 17],
                    bitwise_equal=True,
                    max_abs_raw_lse_gated=maxima.tolist(),
                )
            )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--control", type=Path, help="Measured site (defaults to the sibling measured build)")
    args = parser.parse_args()
    fingerprint = verified_site(args.site)
    control = args.control or args.site.resolve().parents[1] / "measured/site"
    control_fingerprint = verified_site(control)
    old = kernels(control / "cdna2_inkling", "measured")
    new = kernels(args.site / "cdna2_inkling", "mini-parity")
    with shim:
        assert tiny_dot() == 16 and round_check() == rounding_expected
        records = replay(old, new)
    assert ti.InterpreterBuilder.create_dot is orig and tiny_dot() == native
    assert ti.InterpreterBuilder.cast_impl is cast0 and round_check() == prior
    save(
        args.output,
        dict(
            synthetic=True,
            device_execution=False,
            triton=triton.__version__,
            numpy=np.__version__,
            site=fingerprint,
            control_site=control_fingerprint,
            rows=records,
            original_ones_dot=native,
            corrected_ones_dot=16,
            original_rounding=prior,
            corrected_rounding=rounding_expected,
            adapter="BF16 unpack, fixed serial FP32 inner products and finite BF16 round-to-nearest-even",
            restored=True,
            script_sha256=sha(Path(__file__)),
            interpreter_sha256=sha(Path(inspect.getfile(ti))),
        ),
    )


if __name__ == "__main__":
    main()
