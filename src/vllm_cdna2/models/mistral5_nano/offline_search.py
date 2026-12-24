"""Rank Nano residual writers offline. No driver, checkpoint or timing required."""

import argparse
import json
import os
import re
import subprocess
import sys
from math import ceil
from pathlib import Path

from vllm_cdna2.io import sha
from vllm_cdna2.models.mistral5_nano.fusion import WRITERS


def geometry(writer, rows):
    # One 104-CU MI210 or MI250 die. Idealised even placement of whole
    # workgroups across four SIMDs per CU, before memory and scheduling costs.
    programs = rows * (3072 // writer.block)
    groups = ceil(programs / 104)
    per_lane = writer.block // (64 * writer.warps)
    return {
        "programs": programs,
        "groups_per_busiest_cu": groups,
        "lane_rounds": ceil(groups * writer.warps / 4) * per_lane,
    }


def rank(rows, resources):
    if rows not in (1, 4):
        raise ValueError("Expected C1 or C4")
    entries = []
    for name, stats in resources.items():
        writer = WRITERS[name]
        shape = geometry(writer, rows)
        score = (
            shape["lane_rounds"],
            shape["groups_per_busiest_cu"],
            -min(104, shape["programs"]),
            stats.get("vgpr", 0),
            writer.warps,
        )
        entries.append((score, name, shape))
    return [{"writer": name, **shape} for _, name, shape in sorted(entries)]


def inspect_assembly(asm):
    def field(key):
        match = re.search(rf"^\s*\.{key}:\s+(\d+)", asm, re.MULTILINE)
        if not match:
            raise ValueError(f"Missing AMD metadata {key}")
        return int(match[1])

    if "gfx90a" not in asm or field("wavefront_size") != 64:
        raise ValueError("Expected gfx90a wave64")
    if any(field(key) for key in ("vgpr_spill_count", "sgpr_spill_count", "private_segment_fixed_size")):
        raise ValueError("Register spill or private scratch")
    return {
        "vgpr": field("vgpr_count"),
        "sgpr": field("sgpr_count"),
        "lds": field("group_segment_fixed_size"),
    }


def compile_writer(writer):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from vllm_cdna2.models.mistral5_nano.ordered_writer import residual_write

    stats = []
    for expanded in (False, True):
        for update in ("*bf16", "*fp32"):
            # HIP specialises small tensor allocations separately. Check the
            # generic path, aligned pointers and the aligned 32-bit range.
            for attributes in (
                [],
                [["tt.divisibility", 16]],
                [["tt.divisibility", 16], ["tt.pointer_range", 32]],
            ):
                source = ASTSource(
                    fn=residual_write,
                    attrs={(i,): attributes for i in range(4)} if attributes else {},
                    signature=dict(Streams="*bf16", Update=update, Gains="*fp32", Out="*bf16"),
                    constexprs=dict(BLOCK=writer.block, EXPANDED=expanded),
                )
                obj = triton.compile(source, target=GPUTarget("hip", "gfx90a", 64), options=writer.options())
                if not obj.asm["hsaco"]:
                    raise ValueError("Missing code object")
                stats.append(inspect_assembly(obj.asm["amdgcn"]))
    return dict(variants=len(stats), **{key: max(item[key] for item in stats) for key in stats[0]})


def verify_writers():
    from vllm_cdna2.models.mistral5_nano.nano_study import check_triton

    compiler = check_triton()
    # The interpreter changes Triton imports process-wide. A broken harness
    # must stop the search, never silently downgrade it to a static ranking.
    proc = subprocess.run(
        [sys.executable, "-m", "vllm_cdna2.models.mistral5_nano.writer_oracle"],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        text=True,
        stdout=subprocess.PIPE,
        check=True,
        timeout=180,
    )
    checks = json.loads(proc.stdout)
    if checks.keys() != WRITERS.keys():
        raise ValueError("Incomplete writer checks")
    resources, rejected = {}, {}
    for name, writer in WRITERS.items():
        if checks[name] is not True:
            rejected[name] = "Interpreter mismatch"
            continue
        try:
            resources[name] = compile_writer(writer)
        except (ValueError, RuntimeError) as exc:
            rejected[name] = str(exc)
    return resources, rejected, compiler


def screen(limit=6, *, verify=False):
    if not 1 <= limit <= len(WRITERS):
        raise ValueError(f"Select 1â€“{len(WRITERS)} candidates per workload")
    resources, rejected, compiler = ({name: {} for name in WRITERS}, {}, None)
    if verify:
        resources, rejected, compiler = verify_writers()
    rankings = {f"c{n}": rank(n, resources) for n in (1, 4)}
    shortlist = {k: [r["writer"] for r in items[:limit]] for k, items in rankings.items()}
    return dict(
        kernel="nano.residual_write",
        target="gfx90a",
        device_execution=False,
        evidence="compile_and_interpret" if verify else "geometry_only",
        sources={
            name: sha(Path(__file__).with_name(name))
            for name in ("ordered_writer.py", "fusion.py", "offline_search.py", "writer_oracle.py")
        },
        compiler=compiler,
        resources=resources,
        rejected=rejected,
        rankings=rankings,
        shortlist=shortlist,
        policy_pairs=len(shortlist["c1"]) * len(shortlist["c4"]),
        # Compare each width independently before combining winners.
        trials=[dict(rows=n, writer=name) for n in (1, 4) for name in ("control", *shortlist[f"c{n}"])],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=6, help="Shortlist length per workload")
    parser.add_argument(
        "--verify", action="store_true", help="Run pinned CPU interpreter and gfx90a compiler"
    )
    args = parser.parse_args()
    report = screen(args.limit, verify=args.verify)
    print(json.dumps(report, indent=2))
    if not report["policy_pairs"]:
        raise SystemExit("No eligible writer")


if __name__ == "__main__":
    main()
