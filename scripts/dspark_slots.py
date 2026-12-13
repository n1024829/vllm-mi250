"""Run checked vLLM 0.35 input-preparation arithmetic on NumPy arrays, without Triton."""

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from cdna2.compat import check_release
from cdna2.io import save, sha


@dataclass
class Address:
    array: np.ndarray
    index: object = 0

    def __add__(self, offset):
        return Address(self.array, self.index + offset)

    def __sub__(self, offset):
        return self + (-offset)


def load(ptr, mask=None, other=None):
    if mask is None:
        return ptr.array[ptr.index]
    return np.where(mask, ptr.array[np.where(mask, ptr.index, 0)], other)


def store(ptr, value, mask=None):
    if mask is None:
        ptr.array[ptr.index] = value
    else:
        ptr.array[ptr.index[mask]] = np.broadcast_to(value, mask.shape)[mask]


def kernel(root):
    check_release(root)
    base = root / "vllm/v1/worker/gpu"
    files = [base / "cp_utils.py", base / "spec_decode/dflash/speculator.py"]
    tl = SimpleNamespace(load=load, store=store, arange=np.arange, where=np.where, minimum=np.minimum,
                         int32=np.int32, int64=np.int64)
    env = dict(tl=tl)
    names = {"_prepare_dflash_inputs_kernel", "_pad_dflash_inputs", "cp_local_slot"}
    for path in files:
        tree = ast.parse(path.read_bytes())
        mod = ast.parse("from __future__ import annotations")
        for fn in tree.body:
            if isinstance(fn, ast.FunctionDef) and fn.name in names:
                fn.decorator_list = []
                for node in ast.walk(fn):
                    if isinstance(node, ast.Attribute) and node.attr == "to":
                        node.attr = "astype"
                mod.body.append(fn)
        exec(compile(mod, str(path), "exec"), env)
    return tl, env["_prepare_dflash_inputs_kernel"], {path.name: sha(path) for path in files}


def simulate(root):
    tl, prepare, source = kernel(root)
    # Keep the same output buffers across shorter/longer calls. Deliberately
    # poison them initially. Rows cross 128-lane, 512-token and page boundaries.
    outputs = [np.full(544, -888, np.int64) for _ in range(13)]
    cases = 0
    for page in (16, 64):
        for rejected in range(8):
            for chunk in (512, 1, 127, 129):
                base = 262144 + rejected
                other = 1021
                span = base // page + 40
                table = np.arange(1, span*2+1, dtype=np.int32).reshape(2, span)
                if chunk > page:
                    table[0, base//page] = 0  # Null page in an old sliding-window region.
                positions = np.r_[base:base+chunk, other:other+8].astype(np.int64)
                inputs = [positions, [0, chunk, chunk+8], [1, 0], [17, 19], [23, 29], [0, 8-rejected],
                          [0, rejected], [0, 0], [37, 41], table.ravel()]
                buffers = [Address(np.asarray(a)) for a in outputs+inputs]
                for row in range(3):
                    for block in range((max(chunk, 8)+8+127)//128):
                        tl.program_id = (row, block).__getitem__
                        prepare(*buffers, span, 0, page, page, 8, 7, 3, 544, 262912, 0, 2,
                                SAMPLE_FROM_ANCHOR=False, PAD_SLOT_ID=-1, CP_SIZE=1, CP_INTERLEAVE=1,
                                BLOCK_SIZE=128, NUM_PAD_PROGRAMS=1)

                def slot(req, pos):
                    physical = int(table[req, pos//page])
                    return physical*page+pos%page if physical else -1

                # Independent scalar oracle. First request is still prefilling.
                ends = (base+chunk, other+8-rejected)
                context = [slot(0, p) for p in range(base, ends[0])]
                context.extend(slot(1, p) for p in range(other, ends[1]))
                query = [slot(i, p) for i, end in enumerate(ends) for p in range(end, end+8)]
                np.testing.assert_array_equal(outputs[0][:24], [29]+[0]*7+[17]+[0]*15)
                np.testing.assert_array_equal(outputs[1][:16], [p for end in ends for p in range(end, end+8)])
                np.testing.assert_array_equal(outputs[3][:4], [0, 8, 16, 16])
                np.testing.assert_array_equal(outputs[4][:3], [end+8 for end in ends]+[0])
                np.testing.assert_array_equal(outputs[5], query+[-1]*(544-16))
                np.testing.assert_array_equal(outputs[6][:len(positions)],
                                              positions[:len(context)].tolist()+[0]*rejected)
                np.testing.assert_array_equal(outputs[7][:len(positions)], context+[-1]*rejected)
                np.testing.assert_array_equal(outputs[10][:21], [1]*7+[0]*7+[-1]*7)
                cases += 1
    return dict(simulated=True, source=source, cases=cases, pages=[16, 64], max_context_rows=520)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Select a fresh result")
    save(args.output, simulate(args.root))
