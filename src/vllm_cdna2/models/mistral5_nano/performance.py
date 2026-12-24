"""Bounded target-only comparisons. No device imports or provider actions."""

import math
import re
from contextlib import contextmanager
from statistics import median
from unittest.mock import patch
from zipfile import ZipFile

from vllm_cdna2.io import digest, save
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano.http_4k import length_rejection
from vllm_cdna2.models.mistral5_nano.nano_full import require
from vllm_cdna2.models.mistral5_nano.session import PACKAGE

REFERENCE_SHA256 = "da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317"
# Same 4088-token fixture and eight output IDs as the prior eager solo,
# mixed and HTTP passes. This is a regression check, not a CPU oracle.
BOUNDARY_INPUT = "da0a6d7cd4d03bfa65931518e47b82be8a5cab1eb0992eba254ece6cedf5577f"
BOUNDARY_OUTPUT = "670fab971ea71237baf9b2cc39b03eab472cf9f2ee9b42b2e17ced60ce31c853"
METRICS = ("ttft", "elapsed", "decode_tps", "prompt_tps")
FLAGS = ("VLLM_CDNA2_NANO_GRAPH_4K", "VLLM_CDNA2_NANO_PREFILL_4K")
MODES = {"eager": (0, 0), "graph": (1, 0), "prefill": (0, 1), "combined": (1, 1)}
# Keep the legacy screen matrix independent of the new paired experiments.
KERNEL_FLAGS = tuple(
    "VLLM_CDNA2_NANO_" + key for key in ("CONV_SILU", "GATED_RMS", "WAVE64_DECODE", "ORDERED_SOFTMAX")
)
KERNEL_COUNTS = ("conv_count", "rms_count", "wave64_count", "softmax_count")
KERNELS = {
    "control": (0, 0, 0, 0),
    "conv": (1, 0, 0, 0),
    "rms": (0, 1, 0, 0),
    "wave": (0, 0, 1, 0),
    "softmax": (0, 0, 0, 1),
    "stack": (1, 1, 1, 0),
}
VARIANTS = {**MODES, **dict.fromkeys(KERNELS, (1, 1))}
CASES = (*q.TIMED, "suffix-english", "suffix-code")


def flags(mode):
    settings = dict(zip(FLAGS, map(str, VARIANTS[mode]), strict=True))
    if mode in KERNELS:
        settings.update(zip(KERNEL_FLAGS, map(str, KERNELS[mode]), strict=True))
    return settings


def control(mode):
    return "control" if mode in KERNELS else "eager"


def kernel_counts(target):
    return [getattr(target.model.ordered, name) for name in KERNEL_COUNTS]


def check_kernels(mode, snapshots, *, boundary=False):
    """Capture counts one dispatch. A replay accounts for the same captured work."""
    before, after = snapshots
    require(all(type(v) is int and v >= 0 for v in (*before, *after)), "Invalid kernel counters")
    changes = [b - a for a, b in zip(before, after, strict=True)]
    enabled = KERNELS[mode]
    require(
        len(changes) == 4
        and all(v >= 0 and bool(v) == bool(on) for v, on in zip(changes, enabled, strict=True)),
        f"Wrong {mode} kernel dispatch: {changes}",
    )
    if boundary:
        # Eight 512/504-row prefill chunks and seven single-token decodes.
        expected = [n * bit for n, bit in zip((480, 480, 224, 568), enabled, strict=True)]
        require(changes == expected, f"Wrong 4K kernel counts: {changes}")
    return changes


def available(wheel):
    # Admission hint only. Live counter deltas are mandatory even for a declared path.
    with ZipFile(wheel) as archive:
        sources = b"\n".join(
            archive.read(name)
            for name in archive.namelist()
            if name.startswith(PACKAGE)
            and name.endswith(".py")
            and name.split("/")[-1] not in {"performance.py", "run_4k.py", "session.py"}
        )
    return tuple(flag.encode() in sources for flag in FLAGS)


def counters(target):
    values = [
        getattr(target.decode_graph, "replay_count", 0),
        getattr(target.model.ordered, "prefill_count", 0),
    ]
    require(all(type(x) is int and x >= 0 for x in values), "Invalid dispatch counters")
    return values


def dispatch(mode, before, after):
    require(all(type(x) is int and x >= 0 for x in (*before, *after)), "Invalid dispatch counters")
    delta = [y - x for x, y in zip(before, after, strict=True)]
    require(
        len(delta) == 2
        and all(
            type(d) is int and d >= 0 and bool(d) == bool(enabled)
            for d, enabled in zip(delta, VARIANTS[mode], strict=True)
        ),
        f"Wrong {mode} dispatch: {delta}",
    )
    return delta


def trial_dispatch(mode, case, length, before, after):
    """The fixed suffixes are one 62/63-row prefill. Short prompts stay eager."""
    graph, prefill = VARIANTS[mode]
    suffix = case.startswith("suffix-")
    require(all(type(x) is int and x >= 0 for x in (*before, *after)), "Invalid trial counters")
    delta = [y - x for x, y in zip(before, after, strict=True)]
    # The first token comes from prefill. The warm graph must handle every
    # remaining token. Each eligible prefill has 32 GDP and 8 sparse layers.
    require(delta == [graph * (length - 1), 40 * prefill * suffix], f"Wrong {case} dispatch: {delta}")
    return delta


def positive(value):
    return type(value) in (float, int) and math.isfinite(value) and value > 0


def valid_gap(value):
    return type(value) in (float, int) and 0 <= value <= q.nf.ATOL


def check_boundary(mode, phase, sample):
    graph, prefill = VARIANTS[mode]
    if mode in KERNELS:
        check_kernels(mode, sample["kernels"], boundary=True)
    delta = dispatch(mode, *sample["dispatch"])
    # Eight chunks (7 x 512 + 504), each 32 GDP + 8 sparse. Token one
    # comes from prefill. A new 4096 body warms on its first decode.
    cold = phase == "first"
    require(
        delta == [graph * (7 - cold), prefill * 320]
        and len(sample["captures"]) == graph * cold
        and all(positive(t) for t in sample["captures"]),
        f"Wrong {phase} 4K dispatch or capture",
    )
    require(
        sample["digest"] == BOUNDARY_OUTPUT and valid_gap(sample["max_error"]),
        "4K output drift",
    )
    require(
        all(positive(sample[k]) for k in METRICS)
        and sample["elapsed"] > sample["ttft"]
        and math.isclose(sample["prompt_tps"] * sample["ttft"], 4088)
        and math.isclose(sample["decode_tps"] * (sample["elapsed"] - sample["ttft"]), 7),
        "Invalid 4K timing",
    )


def paired_boundary(reports, modes):
    """Two independent launches per mode. Never pool first-use and warm requests."""
    result = {}
    for mode in modes:
        result[mode] = {}
        for phase in ("first", "warm"):
            stats = result[mode][phase] = {}
            for key in METRICS:
                values = [reports[f"{mode}-{i}"]["boundary"][phase][key] for i in (1, 2)]
                stats[key] = dict(median=median(values), minimum=min(values), maximum=max(values))
    return result


@contextmanager
def capture_times(torch, samples):
    """Host time in graph capture contexts, including entry and exit. Timed trials must have none."""
    import time

    class measured(torch.cuda.graph):
        def __enter__(self):
            self.start = time.perf_counter()
            return super().__enter__()

        def __exit__(self, *args):
            result = super().__exit__(*args)
            samples.append(time.perf_counter() - self.start)
            return result

    with patch.object(torch.cuda, "graph", measured):
        yield


def summary(row, mode, full, expected, control):
    require(
        row["mode"] == mode and row["flags"] == flags(mode) and row["full"] is full, "Wrong campaign settings"
    )
    require(
        positive(row["peak_bytes"]) and positive(row["stage_seconds"]["load"]), "Missing resource evidence"
    )
    samples = row["capture_seconds"]
    require(
        all(positive(t) for t in samples) and bool(samples) == bool(VARIANTS[mode][0]),
        "Missing or unexpected capture",
    )
    passes = row["passes"]
    require(
        len(passes) == (2 if full else 1)
        and all(isinstance(p["digest"], str) and re.fullmatch("[0-9a-f]{64}", p["digest"]) for p in passes)
        and len({p["digest"] for p in passes}) == 1,
        "Dirty passes",
    )
    for p in passes:
        require(
            p["errors"].keys() == expected.keys() and all(valid_gap(x) for x in p["errors"].values()),
            "Incomplete parity",
        )
    for phase in ("parity", "timing"):
        dispatch(mode, *row["dispatch"][phase])
        if mode in KERNELS:
            check_kernels(mode, row["kernels"][phase])
    if full:
        if mode in KERNELS:
            totals = row["prefill_ms"]
            require(
                all(
                    positive(totals[name])
                    for name in (
                        "target",
                        "gdp",
                        "attention",
                        "routed",
                        "ffn",
                        "conv",
                        "rms",
                        "recurrence",
                        "sparse",
                    )
                ),
                "Missing prefill profile",
            )
        for phase in ("first", "warm"):
            check_boundary(mode, phase, row["boundary_perf"][phase])
        if row["arm"].endswith("-2"):
            dispatch(mode, *row["dispatch"]["mixed"])
            require(row["mixed"] == BOUNDARY_OUTPUT, "Mixed 4K drift")
        require(
            row["isolation"]["overlap"] is True
            and row["isolation"]["recovered"] is True
            and row["boundary"] == control["boundary"] == BOUNDARY_OUTPUT
            and row["chat"] == control["chat"],
            "Boundary, isolation or chat drift",
        )
    result = {}
    for case in CASES:
        name = case.removeprefix("suffix-")
        ref = expected[name]
        tokens = ref["tokens"][-q.nf.CAP :] if case != name else ref["tokens"]
        prompt_len = len(q.CASES[name][1]) + len(ref["tokens"]) - len(tokens)
        trials = row["trials"][case]
        for trial in trials:
            # The worker synchronizes after observing the last token. Wall time
            # includes that final synchronization, while decode rate excludes it.
            last = trial["last_token_seconds"]
            require(
                all(positive(trial[k]) for k in METRICS)
                and positive(last)
                and trial["ttft"] < last <= trial["elapsed"]
                and math.isclose(trial["prompt_tps"] * trial["ttft"], prompt_len)
                and math.isclose(trial["decode_tps"] * (last - trial["ttft"]), len(tokens) - 1),
                "Invalid trial timing",
            )
            trial_dispatch(mode, case, len(tokens), *trial["dispatch"])
            if mode in KERNELS:
                check_kernels(mode, trial["kernels"])
        require(
            all(
                (r["digest"], r["length"], r["finish"]) == (digest(tokens), len(tokens), ref["finish"])
                for r in trials
            ),
            "Unmatched timed work",
        )
        result[case] = {key: q.distribution([r[key] for r in trials]) for key in METRICS}
    return dict(
        cases=result,
        capture_seconds=samples,
        peak_bytes=row["peak_bytes"],
        load_seconds=row["stage_seconds"]["load"],
        dispatch=row["dispatch"],
        kernels=row.get("kernels"),
        prefill_ms=row.get("prefill_ms"),
        boundary=row.get("boundary_perf"),
    )


def schedule(launch, root, left, campaign, features, manifest, references):
    """Stop on the first failed gate. A new build always starts from verify."""
    level, selected = campaign.split("-")
    full = level == "qualify"
    require(
        level in ("screen", "qualify")
        and (
            selected in ("graph", "prefill", "combined", "all")
            or selected in KERNELS
            and selected != "control"
        )
        and not (full and selected == "all"),
        "Invalid campaign",
    )
    baseline = control(selected)
    modes = [baseline]
    state = dict(
        status="running",
        campaign=campaign,
        manifest=manifest,
        production_enabled=False,
        attempted_order=[],
        order=[],
        skipped={},
        seconds={},
        reports={},
        target_checks="pending",
        http="pending" if full else "not planned",
        mtp="deferred",
    )
    matrix = {selected: VARIANTS[selected]} if selected in KERNELS else MODES
    for mode, bits in matrix.items():
        if mode == "eager":
            continue
        if selected not in ("all", mode):
            state["skipped"][mode] = "not selected"
        elif any(bit and not present for bit, present in zip(bits, features, strict=True)):
            state["skipped"][mode] = "unavailable in wheel"
        else:
            modes.append(mode)
    status = root / "status.json"
    first = {}

    def execute(name, mode, minimum, cap):
        limit = min(int(left()), cap)
        state.update(stage=name, timeout_seconds=limit)
        if limit < minimum:
            state.update(status="incomplete", reason="insufficient time")
            return False
        state["attempted_order"].append(name)
        save(status, state)
        start = left()
        try:
            row = launch(name, limit, mode, level)
        finally:
            state["seconds"][name] = start - left()
        require(state["seconds"][name] <= limit and left() >= 0, "Late stage")
        require(row["manifest"] == manifest and row["arm"] == name, "Wrong result identity")
        if row["stage"] == "rejected":
            require(name != "verify" and row["failure"], "Invalid rejection")
            state.update(status="rejected", failure=row["failure"])
            return False
        require(row["stage"] == "complete", "Incomplete result")
        if name == "verify":
            require(row["identity"]["reference"] == REFERENCE_SHA256, "Changed campaign reference")
            state["identity"] = digest(row["identity"])
        else:
            require(row["identity"] == state["identity"], "Wrong checkpoint")
            if name == "http":
                require(
                    digest(row["boundary"]) == first[mode]["boundary"]
                    and length_rejection(row["over_limit"])
                    and row.get("recovered") is True
                    and positive(row["seconds_4k"])
                    and row["flags"] == flags(mode),
                    "Invalid HTTP evidence",
                )
                state.update(http="passed", http_seconds_4k=row["seconds_4k"])
            else:
                report = summary(row, mode, full, references(), first.get(baseline, row))
                if name.endswith("-1"):
                    first[mode] = row
                else:
                    require(
                        row["passes"][0]["digest"] == first[mode]["passes"][0]["digest"], "Cross-launch drift"
                    )
                state["reports"][name] = report
        state["order"].append(name)
        return True

    try:
        if len(modes) == 1:
            state.update(status="skipped", reason="no available candidate")
            return state
        orders = [[m + "-1" for m in modes], [m + "-2" for m in reversed(modes)]]
        state["planned_orders"] = orders
        if full:
            require(digest(q.boundaries()) == BOUNDARY_INPUT, "Changed 4K fixture")
        if not execute("verify", "eager", 1, 600):
            return state
        for index, order in enumerate(orders):
            if index and full and not execute("http", selected, 420, 900):
                return state
            for name in order:
                minimum = 1200 if name == "eager-2" else 780
                if not execute(name, name.split("-")[0], minimum if full else 480, 1650 if full else 1080):
                    return state
        if full:
            state["boundary_stats"] = paired_boundary(state["reports"], modes)
        state.update(
            status="complete" if full else "screened",
            orders=orders,
            target_checks="passed" if full else "screen only",
        )
        return state
    except BaseException as exc:
        state.update(status="stopped", failure=str(exc))
        raise
    finally:
        save(status, state)
