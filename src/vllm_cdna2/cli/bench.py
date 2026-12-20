"""Matched, diagnostic Mini runs. Never promote them to qualified campaign trials."""

import argparse
import math
import re
import statistics
import uuid
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from threading import Barrier

from vllm_cdna2 import isolation, serve
from vllm_cdna2.catalog import MINI, checkpoint_check, model_shape, models
from vllm_cdna2.cli.report import paired, request_metrics
from vllm_cdna2.io import append, read, rows, save
from vllm_cdna2.runtime import build_identity, linear_plan, runtime

PROMPTS = (
    " Benchmark prompt using integers, names, and repeated words.",
    " Held-out measurements for a forest station on the hill.",
)
CONCURRENCY = (4,)
LOAD_PROMPTS = (
    PROMPTS[0],
    " The morning train stops at the harbour before crossing the river.",
    " Add the numbers 14, 38, 52 and 76, then double the result.",
    " Write a Python function to sort a list of dates in reverse order.",
)


def complete(row, concurrency=1):
    return (
        row["status"] == "pass"
        and row["done"]
        and row["finish_reason"] == "length"
        and row["first_event_tokens"] == 1
        and row["concurrency"] == concurrency
        and len(row["prompt_token_ids"]) == row["input_tokens"] == 1024
        and len(row["output_token_ids"]) == row["output_tokens"] == 128
        and all(t and t > 0 and math.isfinite(t) for t in (row["tpot_s"], row["ttft_s"]))
    )


def prompt(text):
    seed = serve.prompt_tokens(text)
    return (seed * math.ceil(1024 / len(seed)))[:1024]


def measure(out, index):
    tokens = prompt(PROMPTS[index])
    for block in range(-3, 5):
        row = serve.stream_request(tokens, 128, f"1024-{block}-0")
        row.update(engine=index, concurrency=1, block=block)
        append(out / ("warmups.jsonl" if block < 0 else "requests.jsonl"), row)
        if not complete(row):
            raise ValueError(f"Incomplete streaming evidence for block {block}")
        print(
            f"engine {index} block {block}: {1 / row['tpot_s']:.3f} tok/s, "
            f"TTFT {1000 * row['ttft_s']:.1f} ms",
            flush=True,
        )


def measure_concurrent(out, levels, dispatch):
    """One simultaneous cohort per size, after the first engine's serial timings."""
    prompts = [prompt(text) for text in LOAD_PROMPTS[: max(levels)]]
    log = out / "logs/server.log"
    for size in levels:
        ready = Barrier(size)

        def stream(slot):
            case = f"1024-c{size}-{slot}"
            ready.wait(timeout=10)
            try:
                return serve.stream_request(prompts[slot], 128, case)
            except (OSError, HTTPException, ValueError, KeyError) as exc:
                return dict(prompt_id=case, status="failed", error=str(exc))

        offset = log.stat().st_size
        with ThreadPoolExecutor(max_workers=size) as pool:
            batch = list(pool.map(stream, range(size)))
        for row in batch:
            append(out / "concurrent.jsonl", dict(row, engine=0, block=0, concurrency=size))
        if dispatch["mode_requested"] == "decode-graph":
            counts = serve.graph_counts(log.read_bytes()[offset:].decode(errors="replace"))
            dispatch.setdefault("concurrent_graph_counts", {})[str(size)] = counts
            save(out / "dispatch.json", dispatch)


def concurrent_metrics(out, levels):
    """Never report a partial or serialised cohort as a concurrency result."""
    if not levels:
        return []
    data = rows(out / "concurrent.jsonl")
    dispatch = read(out / "dispatch.json")
    results = []
    for size in levels:
        batch = [r for r in data if r["concurrency"] == size]
        result = dict(concurrency=size, requests=len(batch))
        if dispatch["mode_requested"] == "decode-graph":
            counts = dispatch.get("concurrent_graph_counts", {}).get(str(size), {})
            result["full_graph_steps"] = counts.get(str(size), 0)
        if (
            len(batch) != size
            or not all(complete(r, size) and valid_stream(r) for r in batch)
            or len({r["prompt_id"] for r in batch}) != size
            or len({tuple(r["prompt_token_ids"]) for r in batch}) != size
        ):
            result["error"] = "Missing, invalid or duplicate streams"
        elif (overlap := min(r["last"] for r in batch) - max(r["first"] for r in batch)) <= 0:
            result["error"] = "Decode intervals did not all overlap"
        else:
            result.update(
                request_metrics(batch)[0],
                user_decode_tps=[1 / r["tpot_s"] for r in batch],
                user_ttft_ms=[1000 * r["ttft_s"] for r in batch],
                user_total_s=[r["end"] - r["start"] for r in batch],
                decode_overlap_s=overlap,
                elapsed_s=max(r["end"] for r in batch) - min(r["start"] for r in batch),
            )
        results.append(result)
    return results


def checks(out, index, first, full):
    alpha, beta = isolation.seeds(serve.prompt_tokens)
    target, partner = isolation.inputs(alpha, beta, (65, 65))["AB"]
    setup = dict(target=target, partner=partner, first_request=first)
    for row in isolation.greedy_checks(serve.greedy_batch, **setup):
        append(out / "accuracy.jsonl", dict(row, engine=index))
        if row["verdict"] != "pass":
            save(out / "first-failure.json", {"schema_version": 2, "greedy_setup": setup, "failure": row})
            raise ValueError(f"Greedy isolation failed: {row['case']}")
        if row["case"] == "A-vs-AB":
            first = row["expected"]
    shapes = isolation.GEOMETRIES if full else [(65, 65), (65, 1025), (1025, 65)]
    for row in isolation.matrix(serve.teacher, alpha, beta, out, geometries=shapes, greedy_setup=setup):
        append(out / "accuracy.jsonl", dict(row, engine=index))
        if row["verdict"] != "pass":
            raise ValueError(f"Batch check failed: {row['case']} {row['geometry']}")
    return first


def run(directory, checkpoint, mode, full, engine=None, *, serial_only=False):
    errors = checkpoint_check(checkpoint, hash_weights=True)
    if errors:
        raise ValueError(f"Checkpoint verification failed: {errors}")
    directory.mkdir(parents=True, exist_ok=True)
    if engine != 1 and any(directory.iterdir()):
        raise ValueError("Use a new output directory")
    model = models()[MINI]
    trial = dict(
        runtime="plugin",
        tp=1,
        mode=mode,
        checkpoint=str(checkpoint),
        prefix_cache=False,
        model=MINI,
        shape=model_shape(model),
        revision=model["revision"],
        full_matrix=full,
        image=runtime()["stock_image"],
        input_tokens=1024,
        output_tokens=128,
        concurrency=1,
        **build_identity(),
    )
    levels = [] if serial_only else list(CONCURRENCY)
    if levels:
        trial["concurrent_users"] = levels
    first = None
    data = []
    failed = []
    if engine == 1:
        if trial != read(directory / "config.json"):
            raise ValueError("Build or configuration changed between starts")
        previous = directory / "engine-0"
        read(previous / "metrics.json")
        evidence = rows(previous / "accuracy.jsonl")
        first = next(r["expected"] for r in evidence if r["case"] == "A-vs-AB")
        failed.extend(r["case"] for r in evidence if r["verdict"] != "pass")
        data.extend(rows(previous / "requests.jsonl"))
    else:
        save(directory / "config.json", trial)
    for index, group in enumerate(("screening", "confirmation")):
        if engine is not None and engine != index:
            continue
        out = directory / f"engine-{index}"
        out.mkdir()
        config = trial if index == 0 else dict(trial, concurrent_users=[])
        with serve.serving(config, out, engine=index) as dispatch:
            # PIDs can repeat across separate Docker namespaces.
            dispatch.update(start_id=uuid.uuid4().hex, build_sha256=trial["build_sha256"])
            save(out / "dispatch.json", dispatch)
            first = checks(out, index, first, full)
            print(f"engine {index}: batch checks passed", flush=True)
            log = out / "logs/server.log"
            offset = log.stat().st_size
            measure(out, index)
            data.extend(rows(out / "requests.jsonl"))
            if mode == "decode-graph":
                counts = serve.graph_counts(log.read_bytes()[offset:].decode(errors="replace"))
                dispatch.update(full_graph_counts=counts, graph_replay_verified=counts.get("1", 0) >= 5 * 127)
                save(out / "dispatch.json", dispatch)
            metrics = request_metrics(rows(out / "requests.jsonl"))
            if index == 0 and levels:
                measure_concurrent(out, levels, dispatch)
                for result in concurrent_metrics(out, levels):
                    metrics.append(result)
                    print(f"{result['concurrency']} users: {result}", flush=True)
            for i in range(len(read(serve.DATA / "prompts.json")[group])):
                (row,) = serve.application(group, only=i)
                append(out / "accuracy.jsonl", dict(row, engine=index))
                if row["verdict"] != "pass":
                    failed.append(row["case"])
            save(out / "metrics.json", metrics)
    if engine == 0:
        return
    metrics = request_metrics(data) + concurrent_metrics(directory / "engine-0", levels)
    save(
        directory / "result.json",
        dict(verdict="diagnostic", failed_application_cases=failed, metrics=metrics, fresh_starts=2),
    )


def compare(baseline, candidate, *, measured_profile=False, fusion_pair=None):
    old, new = (read(p / "config.json") for p in (baseline, candidate))
    # The original diagnostic archives predate the optional launch size.
    old_warps, new_warps = (c.pop("mini_expert_warps", 4) for c in (old, new))
    modes = old["mode"], new["mode"]
    hashes = [c.pop("build_sha256", None) for c in (old, new)]
    paths = [c.pop("mini_projection", "grouped") for c in (old, new)]
    linear = [c.pop("mini_linear", None) for c in (old, new)]
    waves = [c.pop("mini_decode_waves", None) for c in (old, new)]
    fusions = [c.pop("mini_fusion", None) for c in (old, new)]
    same_wheel = hashes[0] is not None and hashes[0] == hashes[1]
    profile_pair = (
        same_wheel
        and modes == ("decode-graph", "decode-graph")
        and {old_warps, new_warps} == {2, 4}
        and fusions == [None, None]
        and all(
            (paths[i], waves[i], linear[i])
            == (("grouped", None, None) if w == 4 else ("lut-32x128+lut-32x64", 3, linear_plan()))
            for i, w in enumerate((old_warps, new_warps))
        )
    )
    fusion_change = (
        same_wheel
        and modes == ("decode-graph", "decode-graph")
        and old_warps == new_warps == 2
        and fusions[0] != fusions[1]
        and None in fusions
        and all(v in (None, "A", "B", "activation") for v in fusions)
    )
    if fusions[0] != fusions[1] and not fusion_change:
        raise ValueError("Compare a single experimental fusion against the same wheel")
    build_test = profile_pair or modes == ("decode-graph", "decode-graph") and old_warps == new_warps
    changes = {
        k: [a, b]
        for k, a, b in (
            ("mode", *modes),
            ("mini_expert_warps", old_warps, new_warps),
            ("mini_projection", *paths),
            ("mini_linear", *linear),
            ("mini_decode_waves", *waves),
        )
        if a != b
    }
    profile_change = (
        measured_profile
        and build_test
        and old_warps == 2
        and paths == ["grouped", "lut-32x128+lut-32x64"]
        and waves == [None, 3]
        and linear == [None, linear_plan()]
    )
    if profile_pair:
        profile_change = True
    if fusion_change:
        changes["mini_fusion"] = fusions
    if fusion_pair is not None:
        arm, identities = fusion_pair
        if (
            measured_profile
            or arm not in ("A", "B")
            or hashes != identities
            or changes
            or not build_test
            or old_warps != 2
            or paths[0] != "lut-32x128+lut-32x64"
            or waves[0] != 3
            or linear[0] != linear_plan()
        ):
            raise ValueError("Expected verified Mini fusion pair with unchanged tuning")
        changes["mini_fusion"] = ["control", arm]
    if measured_profile and not profile_change:
        raise ValueError("Expected A and E settings")
    if (
        dict(old, mode=new["mode"]) != new
        or old_warps not in (2, 4)
        or new_warps not in (2, 4)
        or (len(changes) != 1 and not profile_change)
        or not (
            build_test
            or (modes == ("eager", "decode-graph") and old_warps == new_warps)
            or (modes == ("decode-graph", "decode-graph") and (old_warps, new_warps) == (4, 2))
        )
    ):
        raise ValueError(
            "Expected matched runs changing only mode, launch size or one Mini projection setting"
        )
    if build_test and (
        (same_wheel and not (profile_pair or fusion_change))
        or any(not re.fullmatch("[0-9a-f]{64}", h or "") for h in hashes)
    ):
        raise ValueError("Expected distinct verified build hashes")
    measurements = []
    warmups = []
    result = {"verdict": "diagnostic", "runs": {}, "change": changes}
    devices = set()
    for j, (path, warps) in enumerate(((baseline, old_warps), (candidate, new_warps))):
        summary = read(path / "result.json")
        engines = [path / f"engine-{i}" for i in range(2)]
        dispatch = [read(p / "dispatch.json") for p in engines]
        devices.update(d.get("device_name") for d in dispatch)
        if len(devices) != 1 or (measured_profile and not all(devices)):
            raise ValueError("Mismatched or missing device identity")
        result["device"] = next(iter(devices))
        mode = read(path / "config.json")["mode"]
        if (
            summary["fresh_starts"] != 2
            or len({d.get("start_id") or d["server_pid"] for d in dispatch}) != 2
            or any(d["engine"] != i or d["mode_requested"] != mode for i, d in enumerate(dispatch))
        ):
            raise ValueError("Missing fresh starts or wrong execution mode")
        if build_test and any(
            d.get("build_sha256") != hashes[j] or d.get("prefix_cache") is not False for d in dispatch
        ):
            raise ValueError("Missing matching build and cache evidence")
        for group, blocks, collected in (
            ("warmups", range(-3, 0), warmups),
            ("requests", range(5), measurements),
        ):
            data = [r for p in engines for r in rows(p / f"{group}.jsonl")]
            if [(r["engine"], r["block"]) for r in data] != [
                (i, b) for i in range(2) for b in blocks
            ] or not all(complete(r) and (not build_test or valid_stream(r)) for r in data):
                raise ValueError(f"Incomplete {group} evidence")
            collected.append(data)
        data = measurements[-1]
        name = mode if warps == 4 else f"{mode}-{warps}warps"
        if build_test:
            name = ("control", "candidate")[j]
        metrics = request_metrics(data) + concurrent_metrics(engines[0], old.get("concurrent_users"))
        result["runs"][name] = {
            "metrics": metrics,
            "build_sha256": hashes[j],
            "total_s": statistics.median(r["end"] - r["start"] for r in data),
            "application_failures": summary["failed_application_cases"],
        }
        if mode == "decode-graph":
            result["replay_verified"] = result.get("replay_verified", True) and all(
                d.get("full_graph_counts", {}).get("1", 0) >= (635 if build_test else 2)
                and d.get("graph_replay_verified") is True
                for d in dispatch
            )
            if build_test and not result["replay_verified"]:
                raise ValueError("Unverified serial FULL replay")
    result.update(paired(*measurements))
    if result["pairs"] != 10 or paired(*warmups)["pairs"] != 6:
        raise ValueError("Requests do not match across the two runs")
    for warm, measured in zip(warmups, measurements, strict=True):
        prompts = [r["prompt_token_ids"] for r in measured[::5]]
        if prompts[0] == prompts[1] or any(
            r["prompt_token_ids"] != prompts[r["engine"]] for r in warm + measured
        ):
            raise ValueError("Expected a different held-out prompt and consistent warmups per engine")
    result["identical_outputs"] = sum(
        a["output_token_ids"] == b["output_token_ids"] for a, b in zip(*measurements, strict=True)
    )
    result["identical_warmups"] = sum(
        a["output_token_ids"] == b["output_token_ids"] for a, b in zip(*warmups, strict=True)
    )
    result["token_mismatches"] = sum(
        x != y
        for a, b in zip(*measurements, strict=True)
        for x, y in zip(a["output_token_ids"], b["output_token_ids"], strict=True)
    )
    return result


def valid_stream(row):
    try:
        return (
            row["start"] < row["first"] < row["last"] <= row["end"] < math.inf
            and 2 <= row["token_events"] <= 128
            and row["error"] is None
            and math.isclose(row["first"] - row["start"], row["ttft_s"])
            and math.isclose(row["last"] - row["first"], 127 * row["tpot_s"])
            and all(type(i) is int and i >= 0 for i in row["prompt_token_ids"] + row["output_token_ids"])
        )
    except (KeyError, TypeError):
        return False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    launch = commands.add_parser("run")
    launch.add_argument("--mode", choices=["eager", "decode-graph"], required=True)
    launch.add_argument("--checkpoint", type=Path, required=True)
    launch.add_argument("--output", type=Path, required=True)
    launch.add_argument("--full-matrix", action="store_true")
    launch.add_argument("--serial-only", action="store_true", help="Skip the four-user spot check")
    launch.add_argument("--engine", type=int, choices=(0, 1), help="Run only one start for AB/BA scheduling")
    for name in ("curve", "mixed"):
        experiment = commands.add_parser(name)
        experiment.add_argument("--checkpoint", type=Path, required=True)
        experiment.add_argument("--output", type=Path, required=True)
        experiment.add_argument("--tp", type=int, choices=(1, 2), default=1)
        experiment.add_argument("--trials", type=int, choices=(3, 5), default=3)
    analysis = commands.add_parser("compare")
    analysis.add_argument("baseline", type=Path)
    analysis.add_argument("candidate", type=Path)
    args = parser.parse_args(argv)
    if args.action in ("curve", "mixed"):
        from vllm_cdna2.models.inkling2_mini.traffic import experiment

        return experiment(args)
    if args.action == "run":
        run(
            args.output,
            args.checkpoint,
            args.mode,
            args.full_matrix,
            args.engine,
            serial_only=args.serial_only,
        )
    else:
        import json

        print(json.dumps(compare(args.baseline, args.candidate), indent=2))


if __name__ == "__main__":
    main()
