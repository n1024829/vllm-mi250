"""Isolated Mini C4 page-sharing comparison using the pinned MI210 reader probe."""

import argparse
import hashlib
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

PROBE = "0faf0d3a406e1bafb02092528279264aad84a5ec"
MODULES = {
    "device": "0277a467021e066bfb0e58a7c93fedbdc9c363130d945f0d6f19eaee841e0729",
    "lab": "ac1cd58d84e2da77360a4453f3a1cfb4ff2b0898f9ac46fec6a7a47ffae554c3",
    "clear": "9c0374fdc2fe5c36d8674a77d01e49151fb3a17cae95d10e92a4d56e6fec7b5b",
}
# Q16 output digests from both processes in each comparison of MI210 job 12895.
CONTROLS = {
    "independent": "84b515af63ae22fdd8567be788520c718ba58912031c121ad95d0446819cc7b8",
    "dense": "9bb29c708cb22b5edfac1297be81297fb2889e00f19c502db80c78a55ed0b61b",
}
PAGES = 8192
ARMS = ("control", "q8+near+suffix", "kq16_fma+near+suffix")


@dataclass(frozen=True)
class Case:
    name: str
    pages: int
    owners: str = "AAAA"
    group: str = "dense"
    ordered: bool = False


def plan():
    yield Case("independent", 0, "ABCD", "independent")
    for pages in (0, 2048, 4096, 5120, 6144, 7168, 7680, 8191, PAGES):
        yield Case(f"dense-{pages}", pages)
    for owners in ("AABB", "ABAB", "AAAB"):
        yield Case(owners, PAGES, owners)
    for pages in (0, 4096, 6144, PAGES):
        yield Case(f"ordered-{pages}", pages, ordered=True)
        for group in ("alternate", "ragged"):
            yield Case(f"{group}-{pages}", pages, group=group)


def place(kv, table, case, width=PAGES):
    """Replicate logical page values before changing the physical alias pattern."""
    import torch

    if not 0 <= case.pages <= width or len(case.owners) != 4 or table.shape[0] != 4:
        raise ValueError("Invalid C4 sharing plan")
    original = table[:, :width].long()
    if original.numel() != 4 * width or original.min() < 0 or original.max() >= len(kv) - 1:
        raise ValueError("Invalid prefix page")
    if len(original.unique()) != original.numel():
        raise ValueError("Expected private starting pages")

    target = original.sort(dim=1).values if case.ordered else original

    def copy_pages(src, dst):
        # At most 16 MiB per gathered slab. Source and destination owners are disjoint.
        for start in range(0, width, 128):
            slab = slice(start, start + 128)
            kv.index_copy_(0, dst[slab], kv.index_select(0, src[slab]))

    for row in (1, 2, 3):
        copy_pages(original[0], target[row])
    if case.ordered:
        # Owner 1 now holds a safe copy while owner 0 is reordered in place.
        copy_pages(target[1], target[0])
    table[:, :width].copy_(target)
    for row, label in enumerate(case.owners):
        table[row, : case.pages].copy_(target[case.owners.index(label), : case.pages])
    expected = 4 * (width - case.pages) + len(set(case.owners)) * case.pages
    if len(torch.unique(table[:, :width])) != expected:
        raise ValueError("Wrong number of physical pages")


def prepare(data, case):
    import torch

    q, bias, _, _, kv, table, _, _ = data
    if case.group == "independent":
        return
    if case.group == "alternate":
        generator = torch.Generator(device=q.device).manual_seed(1230)
        for t in (q, bias):
            t.normal_(std=0.5, generator=generator)
    place(kv, table, case)


def probe_modules():
    for name, digest in MODULES.items():
        spec = find_spec(f"scripts.mini_reader_{name}")
        if (
            not spec
            or not spec.origin
            or hashlib.sha256(Path(spec.origin).read_bytes()).hexdigest() != digest
        ):
            raise ValueError(f"Expected mini_reader_{name} from {PROBE}")
    from scripts import mini_reader_device

    return mini_reader_device


def run_case(probe, ns, out, case, controls):
    import torch

    shape = probe.CHECKS["burst"] * 2
    if case.group == "ragged":
        shape = tuple((past, n) for (past, _), n in zip(shape, (8, 1, 7, 0), strict=True))
    data = probe.fixture(shape, False)
    prepare(data, case)
    # Scope the fixture to this one call. The original checks, kernels and timer stay intact.
    with patch.object(probe, "fixture", lambda *_: data):
        run, graphs, expected = probe.check_case(ns, out, case.name, shape, ARMS)
    digest = hashlib.sha256(expected["control"].view(torch.int16).cpu().numpy().tobytes()).hexdigest()
    if controls.setdefault(case.group, digest) != digest:
        raise ValueError("Logical output changed with physical layout")
    probe.emit(
        "map",
        case=case.name,
        group=case.group,
        owners=case.owners,
        pages=case.pages,
        ordered=case.ordered,
        digest=digest,
    )
    probe.measure(case.name, run, graphs, expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    probe = probe_modules()
    import torch
    import triton

    probe.identity()
    if triton.knobs.amd.use_buffer_ops:
        raise ValueError("Requires the global-load compiler mode of job 12895")
    build, replay, kernels = probe.load(args.inputs)
    readers = ["control", "q8", "kq16_fma"]
    ns = probe.compile_lab(build, kernels, readers, readers[1:])
    args.out.mkdir()
    controls = CONTROLS.copy()
    cases = list(plan())
    probe.emit("comparison", source=PROBE, reverse=args.reverse, arms=ARMS)
    with torch.cuda.stream(torch.cuda.Stream()):
        probe.small(ns, replay, readers, args.out)
        for case in reversed(cases) if args.reverse else cases:
            run_case(probe, ns, args.out, case, controls)
    torch.cuda.synchronize()
    probe.emit("complete", stage="diagnostic", cases=len(cases), controls=controls)


if __name__ == "__main__":
    main()
