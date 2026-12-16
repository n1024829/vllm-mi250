"""Private grouped expert trials and the independent Mini loop controller benchmark."""

import argparse
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from statistics import median

from cdna2 import verifier
from cdna2.io import digest, read, rows, save, sha
from cdna2.models import MINI, ROOT, models
from cdna2.runtime import runtime, verified_site
from scripts import dspark_pair as pair, mini_loader as loader, verifier_round, verifier_select
from scripts import loop_down as loop, loop_down_device
from scripts import mini_sensitivity, verifier_stage, verifier_study
from scripts.dspark_pair import require
from scripts.mini_loader_device import statistics
from scripts.mi210 import startup_audit, weight_recheck

BASE = ROOT / "staging/mini-parity"
LOADERS = {"decode-packed16": "packed16", "decode-exact16": "exact16"}
ROUTES = {"expert-routes-c1": 1, "expert-routes-c2": 2}
VERIFY = "expert-verifier"
TRIALS = {"expert-dspark-c1": 1, "expert-dspark-c2": 2}
ORDER = (("control", 0), ("expert", 0), ("expert", 1), ("control", 1))
NAMES = (*ROUTES, VERIFY, *TRIALS, *LOADERS, loop.JOB)
SENSITIVITY = "expert-sensitivity"
HOST = (startup_audit.JOB, weight_recheck.JOB)
ALL = (*NAMES, SENSITIVITY, *HOST)
FORMATS = ("nvfp4", "mxfp8")
PATTERNS = ("repeated", "skewed", "dispersed")
ARMS = verifier.expert_arms(True)


def specs():
    for name, clients in ROUTES.items():
        yield name, 20, dict(clients=clients, proposals=7, repeats=3, capture=True)
    yield VERIFY, 20, dict(widths=[8, 16], patterns=list(verifier.PATTERNS), rotations=15,
                           arms={f: list(verifier.expert_arms(f == "nvfp4")) for f in FORMATS})
    for name, clients in TRIALS.items():
        yield name, 55, dict(clients=clients, proposals=7, repeats=3, order=list(map(list, ORDER)),
                             gain=verifier_select.MIN_GAIN, wins=verifier_select.MIN_WINS,
                             max_regression=verifier_select.MAX_REGRESSION)
    for name, mode in LOADERS.items():
        yield name, 15, dict(loader=mode, projections=["w13", "w2"], routed_rows=[8, 64, 128],
                             patterns=list(PATTERNS), cases=28, blocks=20, launches=10)
    yield loop.JOB, 10, dict(cases=len(loop.CASES), widths=list(loop.WIDTHS), streams=list(loop.STREAMS),
                             layers=list(loop.LAYERS), rotations=[False, True], samples=loop.SAMPLES,
                             arms={str(w): list(loop.arms(w)) for w in loop.WIDTHS},
                             weights_sha256=loop.WEIGHTS_SHA256, source_sha256=loop.KERNEL_SHA256)
    yield SENSITIVITY, 40, dict(cases=96, rotations=15, selector=False,
                                fixtures_sha256=digest(read(mini_sensitivity.FIXTURES)))


def device(config):
    card, = config["devices"]
    require("MI210" in card["name"] and "synthetic" not in card["name"] and card["arch"] == "gfx90a"
            and card["supported"] is True and config["vllm"].split("+")[0] == runtime()["vllm"]
            and config["revision"] == models()[MINI]["revision"], "Unexpected component environment")


def check_loop_report(summary):
    """Check the complete redacted comparison, including both launch orders."""
    require(summary["checks"] == len(loop.CASES) and re.fullmatch("[a-f0-9]{64}", summary["summary_sha256"]),
            "Incomplete controller receipt")
    for (width, streams, rotate), row in zip(loop.CASES, summary["comparisons"], strict=True):
        arms = set(loop.arms(width))
        require(row["width"] == width and row["streams"] == streams and row["rotate"] is rotate
                and set(row["median_us"]) == arms and set(row["ratios"]) == arms.difference(loop.SHORTLIST)
                and all(math.isfinite(t) and t > 0 for t in row["median_us"].values()),
                "Wrong controller case or controls")
        for base, ratios in row["ratios"].items():
            require(set(ratios) == arms - {base}, "Missing paired comparison")
            for stats in ratios.values():
                require(type(stats["wins"]) is int and 0 <= stats["wins"] <= loop.SAMPLES
                        and all(math.isfinite(stats[k]) and stats[k] > 0 for k in ("speedup", "forward", "reverse")),
                        "Invalid controller timing")


def loop_summary(data, site):
    device(data)
    require(data["site"] == site and data["complete"] is True and data["triton"] == "3.9.0"
            and data["component_only"] is True and data["qualifies"] is False
            and data["source"] == loop.KERNEL_SHA256 and data["weights_sha256"] == loop.WEIGHTS_SHA256,
            "Unexpected controller experiment")
    comparisons, binaries = [], {}
    for (width, streams, rotate), row in zip(loop.CASES, data["cases"], strict=True):
        samples = row["samples_us"]
        require(row["width"] == width and row["streams"] == streams and row["rotate"] is rotate
                and row["calls"] == len(loop.LAYERS) and row["words_per_check"] == row["calls"]*streams*width*loop.N
                and set(samples) == set(row["launches"]) == set(loop.arms(width)), "Incomplete controller case")
        seen = set()
        for arm, launch in row["launches"].items():
            grid, constants, options = loop.spec(arm, streams, width)
            code = launch["code"]
            symbol = "_loop_down" if arm in loop.SHORTLIST else "_grouped_linear_kernel"
            require(launch["grid"] == list(grid) and launch["constants"] == constants and launch["options"] == options
                    and code["name"] == symbol and code["text_sha256"] not in seen
                    and all(re.fullmatch("[a-f0-9]{64}", code[k]) for k in ("text_sha256", "assembly_sha256"))
                    and binaries.setdefault((width, arm), code) == code, "Changed controller dispatch")
            seen.add(code["text_sha256"])
        ratios = loop_down_device.comparisons(samples)
        require(ratios == row["ratios"], "Changed controller timings")
        comparisons.append(dict(width=width, streams=streams, rotate=rotate, ratios=ratios,
                                median_us={arm: median(values) for arm, values in samples.items()}))
    summary = dict(checks=len(comparisons), comparisons=comparisons, summary_sha256=digest(data))
    check_loop_report(summary)
    return summary


def binary(record, mode, symbol):
    require(record["name"] == symbol and record["mode"] == mode and record["denorm"] == 3
            and all(re.fullmatch("[a-f0-9]{64}", record[k]) for k in ("binary_sha256", "assembly_sha256")),
            "Wrong loader binary or denormal mode")


def loader_summary(data, mode, site):
    device(data)
    require(data["site"] == site and data["source_sha256"] == loader.PIN and data["seed"] == 8411
            and data["triton"] == "3.9.0" and data["component_only"] is True
            and data["qualifies"] is False and data["capture"] is False, "Wrong loader experiment")
    operands = data["operands"]
    require(set(operands) == {"control", mode}, "Missing unpack evidence")
    for arm, operand in operands.items():
        binary(operand["dispatch"], arm, "_decode")
        require(operand["exact_words"] == 131072 and operand["sha256"] == operands["control"]["sha256"]
                and re.fullmatch("[a-f0-9]{64}", operand["sha256"]), "Unpack mismatch")
    expected = [(f, p, n, pat) for f in FORMATS for p in ("w13", "w2")
                for n in (8, 64, 128) for pat in (PATTERNS if n > 8 else PATTERNS[:1])]
    comparisons = []
    for key, check, timed in zip(expected, data["checks"], data["timings"], strict=True):
        fmt, proj, n, pattern = key
        selected = mode if fmt == "nvfp4" and n > 8 else "control"
        require(check == {k: v for k, v in timed.items() if k != "timing"}
                and (check["format"], check["projection"], check["rows"], check["pattern"]) == key
                and check["requested"] == mode and check["selected"] == selected
                and set(check["launches"]) == {"control", selected}, "Wrong loader dispatch")
        launches = check["launches"]
        for arm, entry in launches.items():
            binary(entry, arm, "_grouped_mm_" + arm)
            constants, opts = loader.parameters(arm, 8 if proj == "w13" else 1, fmt == "nvfp4", n)
            require(entry["constants"] == constants and entry["options"] == opts and entry["grid"] == [n, 72]
                    and entry["exact_words"] == n * 2304 and entry["output_sha256"] == launches["control"]["output_sha256"]
                    and all(re.fullmatch("[a-f0-9]{64}", entry[k]) for k in ("output_sha256", "text_sha256")),
                    "Changed grouped projection")
        timing = timed["timing"]
        require(set(timing["samples_ms"]) == set(launches) and timing == statistics(timing["samples_ms"]),
                "Wrong loader timing")
        if selected != "control":
            require(check["addresses_mod16"] == [0] * 10
                    and launches[selected]["text_sha256"] != launches["control"]["text_sha256"],
                    "Misaligned or reused control")
            comparisons.append(dict(projection={proj: True}, pattern={pattern: True}, rows=n,
                                    control_ms=timing["medians_ms"]["control"],
                                    candidate_ms=timing["medians_ms"][mode],
                                    control_over_candidate=timing["paired_speed_ratio"],
                                    by_launch_order=timing["by_launch_order"], paired_mad=timing["paired_mad"]))
    return dict(checks=28, comparisons=comparisons, summary_sha256=digest(data))


def components(folder, site, *, sensitivity=False):
    config, complete = read(folder / "config.json"), read(folder / "complete.json")
    device(config)
    values = rows(folder / "components.jsonl")
    source = (BASE / "site" / loader.OPS).read_text(encoding="utf8")
    require(config["build_sha256"] == site and config["seed"] == verifier.SEED
            and config["planner"] == sha(ROOT / "cdna2/verifier_ops.py")
            and config["source"] == sha(folder / "verifier_projections.py")
            and (folder / "verifier_projections.py").read_text(encoding="utf8") == verifier.projection_sources(source)
            and complete == dict(cases=96 if sensitivity else 20, checkpoint_verified=True, config=sha(folder / "config.json"),
                                 data=sha(folder / "components.jsonl")), "Wrong verifier components")
    if sensitivity:
        matrix = mini_sensitivity.sensitivity(values)
        return dict(checks=96, matrix=matrix, summary_sha256=digest(complete)), values
    # Validate every pattern even when a route capture failed. No synthetic weighting for selection.
    matrix = {}
    for row in values:
        width, fmt, pattern = row["tokens"], row["format"], row["pattern"]
        group = matrix.setdefault(f"{width}/{fmt}", {})
        require(fmt in FORMATS and pattern not in group and all(
            row[k] == v for k, v in verifier.histogram(verifier.routes(width, pattern)).items()
        ), "Wrong component geometry")
        timings = verifier_select.stats(row, "ms", verifier.expert_arms(fmt == "nvfp4"), "control")
        group[pattern] = dict(median_ms={arm: t["time"] for arm, t in timings.items()},
                              rejected=row["rejected"])
    require(set(matrix) == {f"{n}/{f}" for n in (8, 16) for f in FORMATS}
            and all(set(group) == set(verifier.PATTERNS) for group in matrix.values()), "Incomplete verifier")
    return dict(checks=20, matrix=matrix, summary_sha256=digest(complete)), values


def leg(root, site, clients, variant="control", index=0, table=None, capture=False):
    result = verifier_study.verify(root)
    job = dict(variant=variant, clients=clients, index=index, repeats=3, fusion=False,
               build=site, baseline=verified_site(BASE / "site"), table=table, capture=capture)
    require(result["source"] == "device" and result["job"] == job and result["clients"] == clients
            and result["build"] == site and result["proof"]["version"] == 3
            and result["repeats"] == 3 and result["cases"] == pair.CASES_SHA, "Wrong DSpark leg")
    if capture:
        require(result["routes"]["calls"].get(str(8 * clients), 0) > 0, "Missing full verifier visits")
    else:
        require(len(result["batches"]) == 36 // clients, "Incomplete application batches")
    return result


def capture_summary(result):
    return dict(clients=result["clients"], route_calls=result["routes"]["calls"],
                route_groups=result["routes"]["grouped"], reference=result["reference"],
                summary_sha256=digest(result))


def choose(parent, site, clients):
    # Recheck raw receipts against the supervisor's previously accepted summaries.
    state = read(parent.parent / "status.json")

    def bound(name, summary):
        record = state[name]
        require(record["state"] == "pass" and record["code"] == 0
                and record["detail"]["report_sha256"] == digest(summary), "Stale component or route data")

    captures = []
    for name, n in ROUTES.items():
        result = leg(parent / name / "capture", site, n, capture=True)
        bound(name, capture_summary(result))
        captures.append(result)
    require(captures[0]["controls"] == captures[1]["controls"] and captures[0]["start"] != captures[1]["start"],
            "Mismatched controls or repeated capture")
    require(captures[0]["device"] == captures[1]["device"]
            and captures[0]["version"] == captures[1]["version"], "Changed route environment")
    summary, values = components(parent / VERIFY / "expert", site)
    bound(VERIFY, summary)
    table, report = verifier_select.experts(values, [c["routes"] for c in captures])
    # A single-client engine cannot exercise a 16-row dispatch.
    enabled = {k: v for k, v in table.items() if k.startswith("8/") or clients == 2}
    selection = dict(source="device", build=site, captures=digest(captures), components=digest(summary),
                     expert=report, table=verifier_select.validate(dict(expert=enabled, linear={})))
    return selection, captures[clients - 1]


def application(root, site, clients, *, run=False):
    selection, captured = choose(root.parent, site, clients)
    if run:
        save(root / "selection.json", selection)
    require(read(root / "selection.json") == selection, "Changed expert selection")
    table = selection["table"]
    result = dict(clients=clients, selected={k: {arm: True} for k, arm in table["expert"].items()},
                  selection_sha256=digest(selection), requests=0)
    if not table["expert"]:
        require(not any((root / f"{v}-{i}").exists() for v, i in ORDER), "Unexpected unselected trial")
        return result
    builds = root / "builds"
    candidate = verifier_stage.prepare(builds, "expert", selection, create=run)
    require(candidate != site, "Unchanged candidate")
    legs = []
    for label, index in ORDER:
        path = root / f"{label}-{index}"
        if run:
            verifier_round.run_engine(path, builds, site, selection, label, clients, index, 3)
        legs.append(leg(path, site if label == "control" else candidate, clients, label, index,
                        None if label == "control" else table))
    comparison = verifier_study.compare(legs)
    require(comparison["requests"] == 72 and comparison["reference"] == captured["reference"]
            and legs[0]["controls"] == captured["controls"] and captured["start"] not in comparison["starts"]
            and legs[0]["device"] == captured["device"] and legs[0]["version"] == captured["version"]
            and all(a == b for a, b in (row["counters"] for row in comparison["pairs"])),
            "Changed outputs, acceptance, recovery or controls")
    return dict(result, requests=72, candidate_over_control=comparison["candidate_over_control"],
                reference=comparison["reference"], build_sha256=candidate, summary_sha256=digest(comparison),
                **{k: [median(row[arm][k] for row in comparison["pairs"]) for arm in ("control", "candidate")]
                   for k in verifier_study.METRICS})


def verify(name, root, site):
    if name == startup_audit.JOB:
        summary = startup_audit.supervised(root.parent.parent)
        require(summary == read(root / "summary.json"), "Changed startup timings")
        return summary
    if name == weight_recheck.JOB:
        return weight_recheck.pilot_summary(read(root / "pilot/summary.json"))
    if name == loop.JOB:
        return loop_summary(read(root / "device/controller/summary.json"), site)
    if name in LOADERS:
        return loader_summary(read(root / "device/loaders/summary.json"), LOADERS[name], site)
    if name in ROUTES:
        return capture_summary(leg(root / "capture", site, ROUTES[name], capture=True))
    if name in (VERIFY, SENSITIVITY):
        return components(root / "expert", site, sensitivity=name == SENSITIVITY)[0]
    return application(root, site, TRIALS[name])


def execute(name):
    require(os.environ["MI_JOB"] == name and os.environ["ROCR_VISIBLE_DEVICES"] == "0", "Wrong decode job")
    root = Path(os.environ["DECODE_RESULTS"])
    require(root.name == name and root.parent.name == "decode", "Unexpected output path")
    root.mkdir(mode=0o700)
    if name == startup_audit.JOB:
        save(root / "summary.json", startup_audit.supervised(root.parent.parent))
        return
    if name == weight_recheck.JOB:
        weight_recheck.benchmark(Path(os.environ["INKLING2_MINI_CHECKPOINT"]), root / "pilot", pilot=True)
        return
    site = verified_site(BASE / "site")
    if name == loop.JOB:
        require(sha(ROOT / "scripts/loop_down_ops.py") == loop.KERNEL_SHA256, "Unreviewed controller kernel")
        subprocess.run(["bash", "scripts/loop-down.sh", "--execute", str(BASE),
                        os.environ["INKLING2_MINI_CHECKPOINT"], str(root / "device")], cwd=ROOT, check=True)
    elif name in LOADERS:
        mode = LOADERS[name]
        subprocess.run(["bash", "scripts/mini-loader-hardware.sh", str(BASE),
                        os.environ["INKLING2_MINI_CHECKPOINT"], str(root / "device"), mode, mode], cwd=ROOT, check=True)
    elif name in (VERIFY, SENSITIVITY):
        args = (["--expert-sensitivity"] if name == SENSITIVITY else
                ["-u", "-m", "cdna2.verifier_device", "--checkpoint", "/model", "--output", "/results"])
        verifier_round.launch(BASE / "site", root / "expert", args, BASE)
    else:
        builds = root / "builds"
        shutil.copytree(BASE, builds / "control")
        if name in ROUTES:
            verifier_round.run_engine(root / "capture", builds, site, None, "control", ROUTES[name], 0, 3, True)
        else:
            application(root, site, TRIALS[name], run=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--execute", required=True, choices=ALL)
    execute(cli.parse_args().execute)
