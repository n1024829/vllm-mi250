"""Offline screening for Nano ordered TP1 decode. No serving or device execution."""

import argparse
import json
from dataclasses import asdict, dataclass
from itertools import product
from math import ceil, prod
from pathlib import Path

from vllm_cdna2.io import sha

WIDTHS = (512, 2048)
EXPERTS = {"w1": (768, 4096, 10), "w2": (4096, 768, 1)}


@dataclass(frozen=True)
class Choice:
    op: str
    waves: int
    tile: int = 0

    @property
    def name(self):
        return f"{self.op}-w{self.waves}" + (f"-b{self.tile}" if self.tile else "")

    def options(self):
        return dict(num_warps=self.waves, num_stages=1, enable_fp_fusion=False)


GRID = {
    "gdp": tuple(Choice("gdp", w) for w in (1, 2, 4, 8)),
    "score": tuple(Choice("score", w) for w in (1, 2, 4, 8)),
    "mix": tuple(Choice("mix", w) for w in (1, 2, 4)),
    **{op: tuple(Choice(op, w, b) for w in (1, 2, 4) for b in (8, 16, 32, 64)) for op in EXPERTS},
}
CHOICES = {c.name: c for group in GRID.values() for c in group}
CONTROL = tuple(Choice(op, 1, 16 if op in EXPERTS else 0) for op in GRID)
BASELINE = tuple(c.name for c in CONTROL)


def launches(choice, rows):
    """Grid geometry for one layer. GDP state and routed experts remain serial across requests."""
    if rows not in (1, 4) or CHOICES.get(choice.name) != choice:
        raise ValueError("Unknown workload or kernel choice")
    if choice.op == "gdp":
        # One launch per update per request. Readout and normalisation are fixed.
        return (24, 4), 3 * rows
    if choice.op in EXPERTS:
        return (10, EXPERTS[choice.op][1] // choice.tile), rows
    return (rows, 16), 1


def cost(choice, rows, resources):
    """Idealised critical-path issue rounds, not time. See the study for limitations."""
    grid, repetitions = launches(choice, rows)
    groups = prod(grid)
    waves = choice.waves
    # A wave64 workgroup cannot span CUs. The second term bounds aggregate throughput.
    rounds = max(ceil(waves / 4), ceil(groups * waves / (104 * 4)))
    if choice.op == "gdp":
        # 128 serial FMAs for 16 rows, then a parallel 16 x 128 update.
        work = 128 + ceil(16 * 128 / (64 * waves))
    elif choice.op in EXPERTS:
        work = (EXPERTS[choice.op][0] // 32) * ceil(choice.tile * 32 / (64 * waves))
    else:
        work = 0
        for width in WIDTHS:
            columns, inner = (width, 256) if choice.op == "score" else (256, width)
            work += inner * ceil(columns / (64 * waves)) / len(WIDTHS)
    return dict(
        grid=grid,
        launches=repetitions,
        rounds=rounds * work * repetitions,
        wave_work=groups * waves * work * repetitions,
        vgpr=resources.get("vgpr", 0),
    )


def ranking(rows, resources):
    # Compare each operation with its own best admissible shape. This avoids
    # treating a GDP FMA, a sparse load and an MXFP4 unpack as equally costly.
    costs = {name: cost(CHOICES[name], rows, stats) for name, stats in resources.items()}
    groups = [[c.name for c in group if c.name in costs] for group in GRID.values()]
    if any(not group for group in groups):
        raise ValueError("Incomplete screen")
    # Single-user latency proxy vs balancing latency and total wave work for C4.
    metrics = ("rounds",) if rows == 1 else ("rounds", "wave_work")
    ratios = {}
    for group in groups:
        best = {m: min(costs[key][m] for key in group) for m in metrics}
        for key in group:
            ratios[key] = tuple(costs[key][m] / best[m] for m in metrics)
    plans = []
    for keys in product(*groups):
        if keys == BASELINE:
            continue
        relative = [value for key in keys for value in ratios[key]]
        score = (
            max(relative),
            sum(relative),
            sum(costs[k]["vgpr"] for k in keys),
            sum(costs[k]["wave_work"] for k in keys),
        )
        plans.append((score, keys))
    plans.sort()
    return dict(metrics=metrics, components=costs, eligible=len(plans)), {
        keys: dict(rank=i, score=score, plan=keys) for i, (score, keys) in enumerate(plans, 1)
    }


def nominations(plans):
    """Reserve one single-component comparison per axis, then diversify the top decile."""
    first = next(iter(plans))
    selected, covered = {first}, set(first)
    yield first
    for i in range(len(first)):
        for keys in plans:
            if keys[i] != first[i] and keys[:i] == first[:i] and keys[i + 1 :] == first[i + 1 :]:
                selected.add(keys)
                covered.update(keys)
                yield keys
                break
    for keys, entry in plans.items():
        if entry["rank"] > ceil(len(plans) / 10):
            break
        if covered.issuperset(keys):
            continue
        selected.add(keys)
        covered.update(keys)
        yield keys
    yield from (keys for keys in plans if keys not in selected)


def shortlist(resources, limit):
    results, ranks = {}, {}
    for rows in (1, 4):
        tag = f"c{rows}"
        results[tag], ranks[tag] = ranking(rows, resources)
    # Preserve independent rankings even when both nominate the same plan.
    # Alternate nominations and backfill duplicates so the budget counts unique plans.
    if len(ranks["c1"]) < 2 * limit:
        raise ValueError("Insufficient distinct plans")
    streams = {tag: nominations(plans) for tag, plans in ranks.items()}
    selected = {}
    for _ in range(limit):
        for tag, stream in streams.items():
            selected[next(keys for keys in stream if keys not in selected)] = tag
    for tag, plans in ranks.items():
        results[tag]["finalists"] = [
            dict(entry, nominated_by=selected[keys]) for keys, entry in plans.items() if keys in selected
        ]
    return results


def screen(limit=12, *, verify=False, radeon=False):
    if type(limit) is not int or limit not in range(10, 16) or (radeon and not verify):
        raise ValueError("Select 10–15 plans per workload and use --verify for a Radeon compile")
    resources = {name: {} for name in CHOICES}
    compiler, rejected = None, {}
    if verify:
        from vllm_cdna2.models.mistral5_nano.search_compile import verify_grid

        resources, rejected, compiler = verify_grid()
    results = shortlist(resources, limit)
    root = Path(__file__).resolve().parents[2]
    files = [
        Path(__file__).resolve().with_name(name + ".py")
        for name in (
            "kernel_search",
            "search_compile",
            "search_oracle",
            "ordered_device",
            "ordered_attention",
            "ordered_mx",
            "candidate",
            "nano_study",
        )
    ]
    files.extend(
        root / path
        for path in (
            "kernels/common/mxfp4/weights.py",
            "kernels/common/nvfp4/packed_ops.py",
            "models/mistral5/mistral5_fast.py",
            "models/mistral5/mistral5_ops.py",
        )
    )
    report = dict(
        model="mistral5_nano",
        control=BASELINE,
        parameters={name: asdict(c) for name, c in CHOICES.items()},
        kernel_order=list(GRID),
        target="gfx90a",
        device_execution=False,
        evidence="compile_and_interpret" if verify else "geometry_only",
        widths=WIDTHS,
        plans_per_workload=prod(map(len, GRID.values())),
        sources={file.relative_to(root).as_posix(): sha(file) for file in files},
        compiler=compiler,
        resources=resources,
        rejected=rejected,
        rankings=results,
    )
    if radeon:
        from vllm_cdna2.models.mistral5_nano.search_compile import portability

        keys = {key for entry in results["c1"]["finalists"] for key in entry["plan"]}
        report["gfx1201_compile_only"] = portability(keys.union(BASELINE))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, choices=range(10, 16), default=12)
    parser.add_argument("--verify", action="store_true", help="Pinned CPU interpreter and gfx90a compiler")
    parser.add_argument("--radeon", action="store_true", help="Also cross-compile finalists for gfx1201")
    args = parser.parse_args()
    print(json.dumps(screen(**vars(args)), indent=2))


if __name__ == "__main__":
    main()
