"""Isolate the Mini reader on frozen pages before another application run.

Use the extracted December reader sites. No inference server, timing or
qualification. CPU interpreter fixes the reduction order across all arms.
"""
import argparse
import ast
from contextlib import nullcontext
from importlib import import_module
from importlib.metadata import version
import os
from pathlib import Path

import numpy as np
import triton
import triton.language as tl

from cdna2.io import save, sha

SOURCES = {
    "control": "acc708eee6510bb193791a80f4029cfd124138e20d0367ec2a3908f0f6ee93b1",
    "mfma16": "3976420d244fe19f2e8df8735410db49e8353ac51c2613c52b461e8e1a657c38",
    "q8": "5423eef38f463bcf7dae363953d2edd4a6288093b7bacebe2925a03cda4697c9",
    "kq16": "4351de9676edf942bc53bdfa2a309d8062943b4b069b66a869349084314214eb",
    "kq32": "451ef9a715828cd81cac898372905d61603238586767c2ff8c5a74d0eafadae2",
}


def kernels(root, arm):
    path = (root/arm/"site/cdna2_inkling/ops/attention.py").resolve()
    if sha(path) != SOURCES[arm]:
        raise ValueError("Different reader source")
    tree = ast.parse(path.read_bytes())
    names = {"_reader_"+arm, "_split_combine_kernel", "_sigmoid"}
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = dict(__name__="fixed_"+arm, triton=triton, tl=tl)
    exec(compile(tree, str(path), "exec"), ns)
    return ns["_reader_"+arm], ns["_split_combine_kernel"]


def compare(ref, other):
    result = {}
    for name, a in ref.items():
        b = other[name]
        assert a.shape == b.shape and a.dtype == b.dtype
        assert np.array_equal(np.isfinite(a), np.isfinite(b))
        diff = a.view("u"+str(a.itemsize)) != b.view("u"+str(b.itemsize))
        count = int(diff.sum())
        if count:
            first = tuple(map(int, np.unravel_index(diff.argmax(), a.shape)))
            result[name] = dict(words=count, first=first, control=float(a[first]), candidate=float(b[first]))
    return result


def grouping_test(p, launch):
    """Change only FP32 grouping in the same reader. This is not an ISA emulator."""
    from unittest.mock import patch
    import triton.runtime.interpreter as ti

    def grouped(width):
        def dot(self, a, b, d, input_precision, max_num_imprecise_acc):
            assert a.dtype.scalar == b.dtype.scalar == tl.bfloat16
            x, y = [(t.data.astype(np.uint32) << 16).view(np.float32) for t in (a, b)]
            assert x.shape[1] % width == 0
            out = d.data.copy()
            for start in range(0, x.shape[1], width):
                partial = np.zeros_like(out)
                for i in range(start, start+width):
                    partial += x[:, i, None] * y[i, None, :]
                out += partial
            return ti.TensorHandle(out, tl.float32)
        with patch.object(ti.InterpreterBuilder, "create_dot", dot):
            return launch("control")

    assert ti.InterpreterBuilder.create_dot is p.dot
    return compare(grouped(8), grouped(16))


def replay(sites, n, past, device):
    if device:
        import torch
        def wrap(x, bf=False):
            return torch.from_numpy(x).to(device="cuda", dtype=torch.bfloat16 if bf else None)
        def array(x):
            return x.float().cpu().numpy()
    else:
        from dspark_interpret import Buffer
        p = import_module("parity-interpret")
        def wrap(x, bf=False):
            return p.bf(x) if bf else Buffer(x)
        def array(x):
            return p.restore(x) if x.dtype == "bfloat16" else x.a

    # Preserve parent Q/Bias/K/V strides across C4 half-head launches.
    nt, h, d = 8*n, 24 if n == 1 else 12, 128
    rng = np.random.default_rng(121900+past+n)
    def sample(*shape):
        return wrap(rng.standard_normal(shape, dtype=np.float32)*.5, True)
    q, bias = sample(nt, 24, d), sample(nt, 24, 1280)
    gate, sink = sample(nt, h, d), sample(nt, h)
    shared = past//32
    pages = shared+2*n
    columns = 8217 if past > 1024 else shared+3
    table = np.zeros((n, columns), dtype=np.int32)
    table[:, :shared] = rng.permutation(shared)
    table[:, shared:shared+2] = np.arange(shared, pages).reshape(n, 2)
    # Non-unit head and page strides, plus independent private tails.
    k, v = (sample(pages, 8, 32, 256) for _ in range(2))
    lengths = np.full(n, past+8, np.int32)
    cu = wrap(np.arange(n+1, dtype=np.int32)*8)
    table, seq = wrap(table), wrap(lengths)
    tiles = (columns+1)//2
    splits = 128 if past > 1024 else 5

    def launch(arm):
        reader, combine = kernels(sites, arm)
        parts = wrap(np.zeros((tiles, nt, h, d), np.float32))
        mass = wrap(np.full((h, tiles, nt), -np.inf, np.float32))
        opts = dict(num_stages=1, num_warps=4)
        if arm in ("mfma16", "kq16", "kq32"):
            opts["matrix_instr_nonkdim"] = 32 if arm == "kq32" else 16
        reader[(splits, h//3, n)](
            q, k, v, bias, parts, mass, table, seq, cu, 1.4426950408889634/d**.5,
            splits, nt, 24*d, d, *([32*8*256, 256, 32*256]*2), 24*1280, 1280, h*d, d,
            tiles*nt, columns, GROUP=3, D=d, PAGE=32, E_PAD=1280, WINDOW=-1,
            DRAFT=False, SPLIT=True, BLOCK_Q=16 if arm in ("control", "mfma16") else 8,
            BLOCK_H=4, BLOCK_N=64, **(opts if device else {}))
        raw = wrap(np.full((nt, h, d), np.nan, np.float32))
        lse = wrap(np.full((h, nt), np.nan, np.float32))
        out = wrap(np.zeros((nt, h, d), np.float32), True)
        merge = combine[(nt, h)]
        common = dict(H=h, D=d, BLOCK_S=64)
        if device:
            common.update(num_warps=1, enable_fp_fusion=False)
        merge(parts, mass, lse, lse, raw, cu, n, tiles, nt, tiles*nt, nt, h*d,
              GATED=False, RAW=True, **common)
        merge(parts, mass, gate, sink, out, cu, n, tiles, nt, tiles*nt, h*d, h,
              GATED=True, RAW=False, **common)
        result = dict(partial=array(parts), mass=array(mass), raw=array(raw), lse=array(lse), gated=array(out))
        assert all(np.isfinite(x).all() and x.any() for name, x in result.items() if name != "mass")
        assert np.isfinite(result["mass"]).sum() == h*n*sum((past+i)//64+1 for i in range(8))
        return result

    with nullcontext() if device else p.shim:
        ref = launch("control")
        if compare(ref, launch("control")):
            raise ValueError("Control is not repeatable")
        diff = {a: compare(ref, launch(a)) for a in SOURCES if a != "control"}
        return diff, None if device else grouping_test(p, launch)


def run(sites, out, device):
    if not __debug__ or out.exists():
        raise ValueError("Use assertions and a fresh output")
    if device:
        import torch
        if (os.environ.get("ROCR_VISIBLE_DEVICES") != "0" or os.getenv("TRITON_INTERPRET", "0") != "0"
                or torch.cuda.device_count() != 1 or not torch.version.hip
                or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx90a"
                or (triton.__version__, version("triton")) != ("3.8.0", "3.8.0+git669b31ac.rocm10.1.0")):
            raise ValueError("Wrong device or compiler")
    elif os.environ.get("TRITON_INTERPRET") != "1" or triton.__version__ != "3.9.0":
        raise ValueError("Expected the pinned offline interpreter")
    report = dict(source=sha(__file__), sites=SOURCES, device_execution=device, triton=triton.__version__,
                  complete=False, differences={}, grouping_sensitivity={})
    for past in ([129, 262176] if device else [129]):
        for n in (1, 4):
            key = f"{past}-{n}"
            diff, sensitivity = replay(sites, n, past, device)
            if not device:
                report["grouping_sensitivity"][key] = sensitivity
            report["differences"][key] = diff
            save(out, report)
            print(key, {a: list(r) for a, r in diff.items()}, flush=True)
    report["complete"] = True
    report["exact"] = [a for a in SOURCES if a != "control" and
                       all(not x[a] for x in report["differences"].values())]
    save(out, report)
    if len(report["exact"]) != len(SOURCES)-1:
        raise ValueError("Reader mismatch. Inspect the saved first differences.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("sites", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--device", action="store_true")
    args = cli.parse_args()
    run(args.sites, args.out, args.device)
