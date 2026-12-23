"""MI210/gfx90a component screen for M2.22 lossless Nano expert layouts."""

import argparse
import json
import os
import time
import traceback
from collections import Counter
from pathlib import Path
from statistics import median
from types import SimpleNamespace

TILES = (0, 8, 16, 32)
ROWS = (1, 17, 504, 512)
PREFIX = "layers.5.experts."
LAYOUTS = (
    (0, 0),
    (8, 0),
    (16, 0),
    (32, 0),
    (0, 8),
    (0, 16),
    (0, 32),
    (8, 8),
    (16, 16),
    (32, 32),
    (8, 32),
    (32, 8),
)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def summary(values):
    return dict(median=median(values), minimum=min(values), maximum=max(values), samples=len(values))


def make_data(torch, seed):
    from vllm_cdna2.models.mistral5_nano import layout

    specs = [
        (name, (kind, shape, axis))
        for name, (kind, shape, axis) in layout.schema()
        if name.startswith(PREFIX) and kind == "U8"
    ]
    generator = torch.Generator().manual_seed(seed)
    items = []
    for name, (_, shape, _) in specs:
        if name.endswith("_scale"):
            value = torch.randint(115, 130, shape, dtype=torch.uint8, generator=generator)
        else:
            value = torch.randint(0, 256, shape, dtype=torch.uint8, generator=generator)
        items.append((name, value))
    return specs, items


def make_bank(weights, device, specs, items, tiles):
    bank = weights.Bank(device, 0, 1, False, tiles)
    data = weights.stream(items, specs, device, 0, 1, count=512, draft=False, tiles=tiles)
    for index, item in enumerate(data.values()):
        bank.register_buffer(f"w{index}", item)
    bank.values = data
    return bank


def attach(bank, projector):
    counter = Counter()
    project = projector(
        experts=True,
        panels=True,
        four=True,
        max_rows=512,
        tiles=bank.tiles,
        dispatch=counter if any(bank.tiles) else None,
    )
    bank.ordered = SimpleNamespace(project=project)
    return project, counter


def make_case(torch, device, rows, seed, changed):
    generator = torch.Generator().manual_seed(seed + 1000 + rows * 7 + int(changed))
    x = torch.randn(rows, 768, generator=generator).bfloat16().to(device)
    ids = torch.randint(0, 512, (rows, 10), dtype=torch.int32, generator=generator)
    ids[:, 0] = 511
    if changed:
        ids = ids.flip(1)
    gains = torch.rand(rows, 10, generator=generator, dtype=torch.float32)
    if rows > 2:
        gains[::3, 2] = 0.0
    return x, ids.contiguous().to(device), gains.to(device)


def pair(bank, name):
    return (
        bank[PREFIX + name + ".weight"],
        bank[PREFIX + name + ".weight_scale"],
    )


def buffers(torch, bank, x):
    n = len(x)
    return dict(
        a=torch.empty_like(x),
        y1=x.new_zeros((n * 10, 4096)),
        hidden=x.new_zeros((n * 10, 4096)),
        y2=x.new_zeros((n * 10, x.size(1))),
        out=torch.empty_like(x),
    )


def run_block(launch, bank, project, scratch, x, ids, gains):
    up, down = pair(bank, "w1"), pair(bank, "w2")
    launch.expert_block(
        x,
        ids,
        gains,
        up,
        down,
        bank.clamp,
        (scratch["a"], scratch["y1"], scratch["hidden"], scratch["y2"]),
        scratch["out"],
        routing=None,
        projector=project,
    )


def initialize_block(launch, bank, project, scratch, x, ids, gains):
    run_block(launch, bank, project, scratch, x, ids, gains)


def measure(launch, bank, project, scratch, x, ids, gains):
    up, down = pair(bank, "w1"), pair(bank, "w2")
    project(scratch["a"], *up, ids, scratch["y1"], "packed", repeat=10, routing=None)
    project(scratch["hidden"], *down, ids, scratch["y2"], "packed", routing=None)
    launch.expert_block(
        x,
        ids,
        gains,
        up,
        down,
        bank.clamp,
        (scratch["a"], scratch["y1"], scratch["hidden"], scratch["y2"]),
        scratch["out"],
        routing=None,
        projector=project,
    )


def timed(torch, fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000.0


def compare(torch, control, candidate):
    for name in ("a", "y1", "hidden", "y2", "out"):
        left = control[name].view(torch.uint8)
        right = candidate[name].view(torch.uint8)
        if not torch.equal(left, right):
            changed = int((left != right).sum())
            return dict(tensor=name, changed_bytes=changed)
    return None


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--approved-mi210", action="store_true", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stop-epoch", type=int, required=True)
    parser.add_argument("--trials", type=int, default=5)
    args = parser.parse_args()
    start = time.time()
    deadline = args.stop_epoch

    def check():
        now = time.time()
        if not (0 < deadline - start <= 3600) or now >= deadline:
            raise TimeoutError("Deadline reached")

    report = dict(status="running", scope="M2.22 component screen", trials=args.trials)
    try:
        check()
        require(args.trials >= 5, "Need at least five warmed trials")
        import torch
        import triton

        from vllm_cdna2.models.mistral5 import mistral5_launch as launch
        from vllm_cdna2.models.mistral5_nano import layout, weights
        from vllm_cdna2.models.mistral5_nano.ordered_mx import projector

        require(torch.cuda.is_available() and torch.cuda.device_count() == 1, "Expected one gfx90a device")
        props = torch.cuda.get_device_properties(0)
        require(props.gcnArchName.split(":")[0] == "gfx90a", "Expected gfx90a")
        device = torch.device("cuda")
        report["hardware"] = dict(
            name=props.name,
            arch=props.gcnArchName,
            cus=props.multi_processor_count,
            torch=torch.__version__,
            hip=torch.version.hip,
            triton=triton.__version__,
            total_memory=props.total_memory,
        )

        # Validate the environment opt-in parsing before the component checks.
        for key in ("VLLM_CDNA2_NANO_PETIT_W1", "VLLM_CDNA2_NANO_PETIT_W2"):
            os.environ.pop(key, None)
        require(layout.petit_tiles(candidate=True, draft=False) == (0, 0), "Default tiles changed")
        for w1 in TILES:
            for w2 in TILES:
                os.environ["VLLM_CDNA2_NANO_PETIT_W1"] = str(w1)
                os.environ["VLLM_CDNA2_NANO_PETIT_W2"] = str(w2)
                require(layout.petit_tiles(candidate=True, draft=False) == (w1, w2), "Wrong opt-in parse")
        for key in ("VLLM_CDNA2_NANO_PETIT_W1", "VLLM_CDNA2_NANO_PETIT_W2"):
            os.environ.pop(key, None)
        report["opt_in"] = "passed"

        seeds = (2231, 2232)
        datasets = {seed: make_data(torch, seed) for seed in seeds}
        controls = {}
        control_projects = {}
        control_counters = {}
        for seed in seeds:
            specs, items = datasets[seed]
            bank = make_bank(weights, device, specs, items, (0, 0))
            project, counter = attach(bank, projector)
            require(not counter, "Control dispatch must stay empty")
            controls[seed] = bank
            control_projects[seed] = project
            control_counters[seed] = counter
        report["device_memory_after_load"] = int(torch.cuda.max_memory_allocated())

        cases = {}
        for seed in seeds:
            for rows in ROWS:
                for changed in (False, True):
                    cases[seed, rows, changed] = make_case(torch, device, rows, seed, changed)

        # Parity: every width combination on both matched weight sets, with
        # original and changed routes, followed by a fresh control rollback.
        parity = []
        for seed in seeds:
            specs, items = datasets[seed]
            for tiles in [(w1, w2) for w1 in TILES for w2 in TILES if (w1, w2) != (0, 0)]:
                check()
                candidate = make_bank(weights, device, specs, items, tiles)
                project, counter = attach(candidate, projector)
                for rows in ROWS:
                    for changed in (False, True):
                        x, ids, gains = cases[seed, rows, changed]
                        ctrl_out = buffers(torch, controls[seed], x)
                        run_block(launch, controls[seed], control_projects[seed], ctrl_out, x, ids, gains)
                        cand_out = buffers(torch, candidate, x)
                        counter.clear()
                        run_block(launch, candidate, project, cand_out, x, ids, gains)
                        expected = Counter({("w1", tiles[0]): 1, ("w2", tiles[1]): 1})
                        require(dict(counter) == dict(expected), f"Dispatch mismatch {tiles} {dict(counter)}")
                        diff = compare(torch, ctrl_out, cand_out)
                        require(diff is None, f"Parity mismatch {tiles} rows={rows} changed={changed} {diff}")
                        rollback = buffers(torch, controls[seed], x)
                        run_block(launch, controls[seed], control_projects[seed], rollback, x, ids, gains)
                        diff = compare(torch, ctrl_out, rollback)
                        require(diff is None, f"Rollback mismatch {tiles} rows={rows} {diff}")
                parity.append(dict(seed=seed, tiles=tiles, passed=True))
                del candidate, project, counter
                torch.cuda.empty_cache()
        report["parity"] = parity

        # Timing: both launch orders, matched weight rotation, five warmed
        # trials for W1, W2 and the full block at every row width.
        timings = {}
        for tiles in LAYOUTS:
            check()
            built = {}
            for seed in seeds:
                specs, items = datasets[seed]
                if tiles == (0, 0):
                    bank = controls[seed]
                    project, counter = control_projects[seed], control_counters[seed]
                else:
                    bank = make_bank(weights, device, specs, items, tiles)
                    project, counter = attach(bank, projector)
                built[seed] = (bank, project, counter)
            for rows in ROWS:
                key = f"{rows}"
                timings.setdefault(key, {}).setdefault(f"{tiles[0]}-{tiles[1]}", {})
                for order in ("AB", "BA"):
                    check()
                    control_seed, candidate_seed = (
                        (seeds[0], seeds[0]) if order == "AB" else (seeds[1], seeds[1])
                    )
                    x, ids, gains = cases[control_seed, rows, False]
                    cbank, cproj, _ = (
                        controls[control_seed],
                        control_projects[control_seed],
                        control_counters[control_seed],
                    )
                    bank, proj, counter = built[candidate_seed]
                    cbuf = buffers(torch, cbank, x)
                    tbuf = buffers(torch, bank, x)
                    initialize_block(launch, cbank, cproj, cbuf, x, ids, gains)
                    initialize_block(launch, bank, proj, tbuf, x, ids, gains)
                    arms = {"control": (cbank, cproj, cbuf), "candidate": (bank, proj, tbuf)}
                    for _ in range(2):
                        for arm in ("control", "candidate"):
                            b, p, s = arms[arm]
                            measure(launch, b, p, s, x, ids, gains)
                    samples = {arm: {"w1": [], "w2": [], "full": []} for arm in arms}
                    sequence = ("control", "candidate") if order == "AB" else ("candidate", "control")
                    for _ in range(args.trials):
                        for arm in sequence:
                            b, p, s = arms[arm]
                            up, down = pair(b, "w1"), pair(b, "w2")
                            samples[arm]["w1"].append(
                                timed(
                                    torch,
                                    lambda: p(s["a"], *up, ids, s["y1"], "packed", repeat=10, routing=None),
                                )
                            )
                            samples[arm]["w2"].append(
                                timed(
                                    torch, lambda: p(s["hidden"], *down, ids, s["y2"], "packed", routing=None)
                                )
                            )
                            samples[arm]["full"].append(
                                timed(
                                    torch,
                                    lambda: launch.expert_block(
                                        x,
                                        ids,
                                        gains,
                                        up,
                                        down,
                                        b.clamp,
                                        (s["a"], s["y1"], s["hidden"], s["y2"]),
                                        s["out"],
                                        routing=None,
                                        projector=p,
                                    ),
                                )
                            )
                    timings[key][f"{tiles[0]}-{tiles[1]}"][order] = {
                        arm: {metric: summary(values) for metric, values in metrics.items()}
                        for arm, metrics in samples.items()
                    }
                    del cbuf, tbuf, arms
                    torch.cuda.empty_cache()
            for seed in seeds:
                if tiles != (0, 0):
                    del built[seed]
            torch.cuda.empty_cache()
        report["timing"] = timings
        report["peak_memory"] = int(torch.cuda.max_memory_allocated())
        report["status"] = "complete"
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(json.dumps(dict(status="complete", parity=len(parity), peak_memory=report["peak_memory"])))
        return 0
    except Exception as error:
        status = "overrun" if isinstance(error, TimeoutError) else "failed"
        report.update(status=status, error=str(error), traceback=traceback.format_exc())
        args.out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        print(traceback.format_exc())
        return 75 if status == "overrun" else 1


if __name__ == "__main__":
    raise SystemExit(main())
