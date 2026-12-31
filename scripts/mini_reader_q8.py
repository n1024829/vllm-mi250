"""Diagnostic Mini Q8 compiler and scratch comparison on one MI210."""

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

from scripts import mini_reader_build
from scripts.mini_reader_lab import replace

# Q16 gated BF16 outputs from both passes of job 12895.
REFERENCE = {
    "short1": "d07413c044c73c8424d1dabcaab71a0ebab7334a4a2e16f1dc42133712204c39",
    "short2": "8e37a702ca6ce2841686084890584b1182f43d64ff77fdf26903439391f591e5",
    "solo": "e2014898d14419a24e6ea886a20e0ecbc514e512539ca07a9db024c7b1682745",
    "burst": "891226bb46272fd168215bc61b37a69ac5360eba7a6630f4383d0278896f2f11",
    "padded": "27989d562789f7c535735bcc1dfc78494bf03b6f9ec50eabe81f15b35cc1fa15",
    "late": "de1f5f040bf32149d411e766ef1b470f73cefecb845573b96ec25d90c61d11f4",
    "private4": "84b515af63ae22fdd8567be788520c718ba58912031c121ad95d0446819cc7b8",
    "shared4": "9bb29c708cb22b5edfac1297be81297fb2889e00f19c502db80c78a55ed0b61b",
}


class ValueStrides:
    """Leave the Q8 score, masks, FP32 reductions and launch arguments intact."""

    @staticmethod
    def reconstruct(source, arm, heads):
        if arm != "q8v":
            return mini_reader_build.reconstruct(source, arm, heads)
        code, strides = mini_reader_build.reconstruct(source, "q8", heads)
        code = replace(code, "def _reader_q8(", "def _reader_q8v(")
        for dim in ("b", "p", "h"):
            name = "stride_v" + dim
            code = replace(code, f"    {name},", f"    {name}: tl.constexpr,")
            strides[name] = strides["stride_k" + dim]
        return code, strides


@dataclass(frozen=True)
class Case:
    name: str
    shape: tuple[tuple[int, int], ...]
    compact: bool = False

    @property
    def key(self):
        return "compact-" + self.name if self.compact else self.name

    def arms(self, stock):
        # C4 keeps the two-slice diagnostic grid even on a compact reservation.
        c4 = len(self.shape) == 4
        tuned = "+near" if c4 else "+split"
        grid = ("q8v" + tuned,)
        if not stock:
            grid = ("q8" + tuned, *grid)
        elif not c4:
            grid = ("q8v+base", *grid)
        return ("control", *(arm + clear for arm in grid for clear in ("", "+suffix")))


def plan(checks):
    for name in ("short1", "short2"):
        yield Case(name, checks[name], True)
    for past in (512, 2048, 3072, 3584, 4088):
        for count in (1, 2, 4):
            yield Case(f"c{count}-{past}", ((past, 8),) * count, True)
    for name in ("short1", "short2"):
        yield Case(name, checks[name])
    for past in (4088, 65536, 131072, 196608, 229376, 245760):
        for count in (1, 2):
            yield Case(f"c{count}-{past}", ((past, 8),) * count)
    yield Case("c4-4088", ((4088, 8),) * 4)
    for name in ("solo", "burst", "padded", "late"):
        yield Case(name, checks[name])
    for name in ("private4", "shared4"):
        yield Case(name, checks["burst"] * 2)


def compact_table(table):
    """Match the 4K profile's 128 page stride, even for one contiguous row."""
    if table.shape[1] < 128 or (table[:, 128:] != -1).any():
        raise ValueError("Would truncate a live page")
    return table.new_empty((len(table), 128)).copy_(table[:, :128])


def run_case(probe, ns, out, case, stock, controls):
    import torch

    if any(n < 0 or n > 8 or past + n > (4096 if case.compact else 262928) for past, n in case.shape):
        raise ValueError("Unsupported Mini Q8 fixture")
    data = list(probe.fixture(case.shape, case.name == "shared4"))
    if case.compact:
        data[5] = compact_table(data[5])
    arms = case.arms(stock)
    probe.emit("fixture", case=case.key, shape=case.shape, pages=data[5].stride(0), arms=arms)
    with patch.object(probe, "fixture", lambda *_: data):
        run, graphs, expected = probe.check_case(ns, out, case.key, case.shape, arms)
    ref = expected["control"].view(torch.int16).cpu().numpy()
    digest = hashlib.sha256(ref.tobytes()).hexdigest()
    if controls.setdefault(case.name, digest) != digest:
        raise ValueError("Q16 changed with page reservation, pass or compiler")
    probe.measure(case.key, run, graphs, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--compiler", choices=("stock", "global"), required=True)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()

    import torch
    import triton

    from scripts import mini_reader_device as probe

    probe.identity()
    stock = args.compiler == "stock"
    probe.require(triton.knobs.amd.use_buffer_ops == stock, "Compiler mode mismatch")
    cases = list(plan(probe.CHECKS))
    controls = REFERENCE.copy()
    if args.reference:
        receipt = json.loads(args.reference.read_text().splitlines()[-1])
        probe.require(receipt["kind"] == "complete" and receipt["cases"] == len(cases), "Incomplete controls")
        frozen = receipt["controls"]
        probe.require(set(frozen) == {case.name for case in cases}, "Missing Q16 cases")
        probe.require(controls.items() <= frozen.items(), "Changed Q16 controls")
        controls = frozen
    build, replay, kernels = probe.load(args.inputs)
    probe.require(build is mini_reader_build, "Unexpected builder")
    readers = ("control", "q8", "q8v")
    ns = probe.compile_lab(ValueStrides, kernels, readers, readers[1:])
    args.out.mkdir()
    probe.emit("comparison", compiler=args.compiler, reverse=args.reverse, cases=len(cases))
    with torch.cuda.stream(torch.cuda.Stream()):
        # Stock Q8 with dynamic V strides is only a numerical and compiler control.
        probe.small(ns, replay, readers, args.out)
        for case in reversed(cases) if args.reverse else cases:
            run_case(probe, ns, args.out, case, stock, controls)
    torch.cuda.synchronize()
    probe.emit("complete", stage="diagnostic", cases=len(cases), controls=controls)


if __name__ == "__main__":
    main()
