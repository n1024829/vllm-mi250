"""Bounded target-only comparisons. No device imports or provider actions."""

from contextlib import contextmanager
from unittest.mock import patch
from zipfile import ZipFile

from vllm_cdna2.io import digest, save
from vllm_cdna2.models.mistral5_nano import qualification as q
from vllm_cdna2.models.mistral5_nano.nano_full import require
from vllm_cdna2.models.mistral5_nano.session import PACKAGE

REFERENCE_SHA256 = "da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317"
FLAGS = ("VLLM_CDNA2_NANO_GRAPH_4K", "VLLM_CDNA2_NANO_PREFILL_4K")
MODES = {"eager": (0, 0), "graph": (1, 0), "prefill": (0, 1), "combined": (1, 1)}
CASES = (*q.TIMED, "suffix-english", "suffix-code")


def flags(mode):
    return dict(zip(FLAGS, map(str, MODES[mode]), strict=True))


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
            for d, enabled in zip(delta, MODES[mode], strict=True)
        ),
        f"Wrong {mode} dispatch: {delta}",
    )
    return delta


def boundary_dispatch(mode, before, after):
    """Isolated 4088 + 8 after short requests, with a cold 4096-row graph."""
    graph, prefill = MODES[mode]
    # Eight chunks of 17–512 rows each hit 32 recurrent and 8 attention layers.
    # Token one comes from prefill. Switching to 4K warms the first decode.
    delta = dispatch(mode, before, after)
    require(delta == [6 * graph, 8 * 40 * prefill], f"Partial 4K dispatch: {delta}")


def trial_dispatch(mode, case, length, before, after):
    """The fixed suffixes are one 62/63-row prefill. Short prompts stay eager."""
    graph, prefill = MODES[mode]
    suffix = case.startswith("suffix-")
    require(all(type(x) is int and x >= 0 for x in (*before, *after)), "Invalid trial counters")
    delta = [y - x for x, y in zip(before, after, strict=True)]
    # The first token comes from prefill. The warm graph must handle every
    # remaining token. Each eligible prefill has 32 GDP and 8 sparse layers.
    require(delta == [graph * (length - 1), 40 * prefill * suffix], f"Wrong {case} dispatch: {delta}")
    return delta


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
    require(row["peak_bytes"] > 0 and row["stage_seconds"]["load"] > 0, "Missing resource evidence")
    samples = row["capture_seconds"]
    require(
        all(t > 0 for t in samples) and bool(samples) == bool(MODES[mode][0]), "Missing or unexpected capture"
    )
    passes = row["passes"]
    require(len(passes) == (2 if full else 1) and len({p["digest"] for p in passes}) == 1, "Dirty passes")
    for p in passes:
        require(
            p["errors"].keys() == expected.keys() and all(0 <= x <= q.nf.ATOL for x in p["errors"].values()),
            "Incomplete parity",
        )
    for phase in ("parity", "timing"):
        dispatch(mode, *row["dispatch"][phase])
    if full:
        if row["arm"].endswith("-1"):
            boundary_dispatch(mode, *row["dispatch"]["boundary"])
            require(
                all(row["boundary_perf"][k] > 0 for k in ("ttft", "prompt_tps", "elapsed", "decode_tps")),
                "Missing 4K timing",
            )
        require(
            row["isolation"]["overlap"]
            and row["isolation"]["recovered"]
            and row["boundary"] == control["boundary"]
            and row["chat"] == control["chat"],
            "Boundary, isolation or chat drift",
        )
    result = {}
    for case in CASES:
        name = case.removeprefix("suffix-")
        ref = expected[name]
        tokens = ref["tokens"][-q.nf.CAP :] if case != name else ref["tokens"]
        trials = row["trials"][case]
        for trial in trials:
            trial_dispatch(mode, case, len(tokens), *trial["dispatch"])
        require(
            all(
                (r["digest"], r["length"], r["finish"]) == (digest(tokens), len(tokens), ref["finish"])
                for r in trials
            ),
            "Unmatched timed work",
        )
        result[case] = {
            key: q.distribution([r[key] for r in trials])
            for key in ("ttft", "elapsed", "decode_tps", "prompt_tps")
        }
    return dict(
        cases=result,
        capture_seconds=samples,
        peak_bytes=row["peak_bytes"],
        load_seconds=row["stage_seconds"]["load"],
        dispatch=row["dispatch"],
        boundary=row.get("boundary_perf"),
    )


def schedule(launch, root, left, campaign, features, manifest, references):
    """Stop on the first failed gate. A new build always starts from verify."""
    level, selected = campaign.split("-")
    full = level == "qualify"
    require(
        level in ("screen", "qualify")
        and selected in ("graph", "prefill", "combined", "all")
        and not (full and selected == "all"),
        "Invalid campaign",
    )
    modes = ["eager"]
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
    for mode, bits in MODES.items():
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
                    and row["over_limit"]
                    and row["seconds_4k"] > 0
                    and row["flags"] == flags(mode),
                    "Invalid HTTP evidence",
                )
                state.update(http="passed", http_seconds_4k=row["seconds_4k"])
            else:
                report = summary(row, mode, full, references(), first.get("eager", row))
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
        if not execute("verify", "eager", 1, 600):
            return state
        for index, order in enumerate(orders):
            if index and full and not execute("http", selected, 420, 900):
                return state
            for name in order:
                if not execute(name, name.split("-")[0], 780 if full else 480, 1500 if full else 1080):
                    return state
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
