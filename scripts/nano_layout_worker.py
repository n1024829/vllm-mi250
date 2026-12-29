"""M2.25 isolated diagnostics. Run only through scripts.nano_layout."""

import os
import sys
from collections import Counter
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import patch

from vllm_cdna2.io import digest, read, save
from vllm_cdna2.models.mistral5_nano import performance as perf
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano import qualification_worker as worker
from vllm_cdna2.models.mistral5_nano import run_4k
from vllm_cdna2.models.mistral5_nano.http_4k import length_rejection
from vllm_cdna2.models.mistral5_nano.nano_full import require


def widths(kind, rows):
    if kind == "row":
        return 16, 16
    return (32, 8) if kind == "adaptive" and rows == 1 else (32, 32)


class LaunchTrace:
    """Inspect actual grid and constexpr arguments on a separate, untimed forward."""

    def __init__(self, kernel, kind):
        self.kernel = kernel
        self.kind = kind
        self.calls = Counter()

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def record(*args, **kwargs):
            k, n, repeat, width, tiled = args[5:10]
            rows, tail = divmod(grid[0], 10)
            part = {10: 0, 1: 1}[repeat]
            expected = widths(self.kind, rows)[part]
            storage = 32 if self.kind == "adaptive" and rows == 1 else 0
            require(
                not tail
                and (k, n) == ((768, 4096), (4096, 768))[part]
                and width == expected
                and grid[1] * width == n
                and tiled == (self.kind != "row")
                and kwargs.get("STORAGE", 0) == storage,
                "Unexpected expert launch",
            )
            result = launch(*args, **kwargs)
            self.calls[f"w{part + 1}/{width}/{rows}"] += 1
            return result

        return record

    def validate(self):
        expected = {}
        for rows, chunks in ((512, 7), (504, 1), (1, 7)):
            for part, width in enumerate(widths(self.kind, rows), 1):
                expected[f"w{part}/{width}/{rows}"] = 28 * chunks
        require(self.calls == expected, "Incomplete 4088 + 8 expert dispatch")


def trace(kind, original, engine, target, out, report, measure, reset):
    from vllm_cdna2.models.mistral5_nano import ordered_mx

    bank = target.model
    require(bank.tiles == ((0, 0) if kind == "row" else (32, 32)), "Wrong resident layout")
    baseline = out.parent.parent / "single-row/combined-1"
    if out != baseline:
        require(report["passes"] == read(baseline / "result.json")["passes"], "Cross-layout drift")
    launches = LaunchTrace(ordered_mx._expert_four, kind)
    routes = []

    def observe(prefix, layer_kind, streams, ids, cache, meta):
        if ids is not None:
            require(tuple(ids.shape) == (len(streams), 10), "Unexpected route shape")
            routes.append((prefix, digest(ids.tolist())))

    reset()
    # Setting the observer bypasses graph replay only for the route audit.
    with patch.object(bank, "observer", observe), patch.object(ordered_mx, "_expert_four", launches):
        row = worker.nf_generate_boundary(engine, "route-audit")
    launches.validate()
    require(len(routes) == 28 * 15, "Missing routes")
    q.check_pair(row, read(out.parent / "eager-1/boundary.json"))
    proof = dict(routes=digest(routes), calls=dict(launches.calls))
    save(out / "dispatch.json", proof)
    require(proof["routes"] == read(baseline / "dispatch.json")["routes"], "Different routed experts")
    # No observer or kernel wrapper in measured requests. The worker checks
    # exact graph replay counts and all 320 prefill calls on both requests.
    before = bank.ordered.petit_dispatch.copy()
    result = original(engine, target, out, report, measure, reset)
    delta = bank.ordered.petit_dispatch - before
    expected = Counter()
    if kind != "row":
        for part in ("w1", "w2"):
            expected[part, 32] = 28 * 8 * 2
        # Warmup and capture execute the single-row Python path once each.
        for index, width in enumerate(widths(kind, 1), 1):
            expected[f"w{index}", width] += 28 * 2
    require(delta == expected, f"Wrong measured tile dispatch {delta}")
    proof["measured"] = {f"{p}/{w}": count for (p, w), count in delta.items()}
    save(out / "dispatch.json", proof)
    return result


def blocks(torch, label, out):
    import mi210_nano_petit as probe

    from vllm_cdna2.models.mistral5 import mistral5_launch as launch
    from vllm_cdna2.models.mistral5_nano import weights
    from vllm_cdna2.models.mistral5_nano.ordered_mx import projector

    device = torch.device("cuda")
    kinds = ["row", "fixed"] + (["adaptive"] if label == "single" else [])
    orders = (kinds, kinds[::-1])
    banks = {}
    for seed in (2231, 2232):
        specs, items = probe.make_data(torch, seed)
        raw, tiled = [probe.make_bank(weights, device, specs, items, t) for t in ((0, 0), (32, 32))]
        for kind in kinds:
            bank = raw if kind == "row" else tiled
            count = Counter()
            extra = dict(single=(32, 8)) if kind == "adaptive" else {}
            project = projector(
                experts=True,
                panels=True,
                four=True,
                max_rows=512,
                tiles=bank.tiles,
                dispatch=count if any(bank.tiles) else None,
                **extra,
            )
            banks[seed, kind] = bank, project, count

    def bind(seed, rows, changed):
        args = probe.make_case(torch, device, rows, seed, changed)
        bound = {}
        for kind in kinds:
            bank, project, count = banks[seed, kind]
            scratch = probe.buffers(torch, bank, args[0])
            run = partial(probe.run_block, launch, bank, project, scratch, *args)
            bound[kind] = run, scratch, count
        return bound

    def check(bound, rows):
        control = None
        for kind in kinds + kinds[-2::-1]:
            run, scratch, count = bound[kind]
            count.clear()
            for value in scratch.values():
                value.fill_(float("nan"))
            run()
            require(all(torch.isfinite(x).all().item() for x in scratch.values()), "Nonfinite block")
            expected = {} if kind == "row" else {(f"w{i}", w): 1 for i, w in enumerate(widths(kind, rows), 1)}
            require(count == expected, "Wrong block dispatch")
            if control is None:
                control = {k: v.clone() for k, v in scratch.items()}
            require(probe.compare(torch, control, scratch) is None, "Block or rollback mismatch")

    for seed in (2231, 2232):
        for rows in probe.ROWS:
            for changed in (False, True):
                check(bind(seed, rows, changed), rows)
    stats = []
    for rows in probe.ROWS:
        for seed in (2231, 2232):
            bound = bind(seed, rows, False)
            check(bound, rows)
            for order in orders:
                samples = {kind: [] for kind in order}
                for _ in range(5):
                    for kind in order:
                        samples[kind].append(probe.timed(torch, bound[kind][0]))
                require(
                    all(perf.positive(t) for values in samples.values() for t in values), "Invalid block time"
                )
                stats.append(
                    dict(
                        rows=rows,
                        seed=seed,
                        order=order,
                        ms={k: probe.summary(v) for k, v in samples.items()},
                    )
                )
            check(bound, rows)
    save(
        out / "blocks.json",
        dict(parity="passed", rollback="passed", timings=stats, peak_bytes=torch.cuda.max_memory_allocated()),
    )


def main():
    require(os.getenv("SLURM_JOB_ID") and os.getenv("M225_WORKER") == "1", "Requires the Slurm controller")
    _, model, kit, checksum, root, arm = sys.argv[:6]
    # The legacy launcher assumes a dedicated host. Leave Slurm visibility intact.
    run_4k.ENV.pop("ROCR_VISIBLE_DEVICES", None)
    os.environ.update(run_4k.ENV)
    os.environ.update(perf.flags("eager" if arm in ("verify", "blocks", "eager-1") else "combined"))
    import torch

    root, kit, model = map(Path, (root, kit, model))
    require(root.name == os.environ["NANO_RUN_ID"], "Wrong worker directory")
    run_4k.verify(kit, checksum)
    compiler = worker.check_environment(torch)
    props = torch.cuda.get_device_properties(0)
    require("MI250" in props.name and props.multi_processor_count == 104, "Expected one MI250 die")
    save(
        root / arm / "hardware.json",
        dict(
            name=props.name,
            arch=props.gcnArchName,
            cus=props.multi_processor_count,
            memory=props.total_memory,
            torch=torch.__version__,
            hip=torch.version.hip,
            compiler=compiler,
        ),
    )
    if arm == "blocks":
        blocks(torch, kit.name, root / arm)
        return
    kind = root.name.split("-")[-1]
    with (
        patch.object(worker, "solo_4k", partial(trace, kind, worker.solo_4k))
        if arm.startswith("combined-")
        else nullcontext()
    ):
        sys.argv.insert(1, "worker")
        run_4k.main()
    result = read(root / arm / "result.json")
    require(
        result["stage"] == "complete" and result["manifest"] == checksum and result["arm"] == arm,
        "Rejected stage",
    )
    if arm == "verify":
        require(result["identity"]["reference"] == perf.REFERENCE_SHA256, "Wrong reference")
        return
    identity = read(root / "verify/result.json")["identity"]
    require(result["identity"] == digest(identity), "Changed model")
    if arm == "http":
        require(
            digest(result["boundary"]) == perf.BOUNDARY_OUTPUT
            and result["flags"] == perf.flags("combined")
            and perf.positive(result["seconds_4k"])
            and length_rejection(result["over_limit"]),
            "Bad HTTP result",
        )
        return
    expected = q.worker_inputs(kit, model, identity)[1]
    control = read(root / "eager-1/result.json")
    mode = arm.split("-")[0]
    require(digest(q.boundaries()) == perf.BOUNDARY_INPUT, "Changed boundary")
    save(root / arm / "summary.json", perf.summary(result, mode, True, expected, control))


if __name__ == "__main__":
    main()
