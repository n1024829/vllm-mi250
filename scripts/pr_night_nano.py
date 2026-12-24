"""Pinned Nano qualification stages for pr-night. No credentials or model imports."""

import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import NamedTuple

# Only reviewed desktop builds can receive the read-only model mount.
# Each pair is a Git revision and its private kit manifest SHA-256.
PINS = {
    16: (
        "857a5f78213788918b837170f646a0ae9bd7de6e",
        "7358fa200818b657bfb5df828d89ec01e27bcf544a85f6b2f014f157d7770eb3",
    ),
    19: (
        "4b87bdfd4573ce739a1a53386a0afa0bef31d35e",
        "be080112071a6c7025a8f5b166d27e2729648ef0f9650eeff9fee8825a8d2efe",
    ),
    20: (
        "0b5f4ee884bb2c2ff0f1b7005e290265cb1804b3",
        "e78b8f5f1561903a50085a448713ecaedb217dfbc796121f077ab35f6df568c1",
    ),
    3: (
        "dce1f3129eed249350ae11f99b37c4c86d4f470a",
        "43597e040f906fbc654693ec83ef993b777a44e3d541f5ed5b6291491a8eed4f",
    ),
    21: (
        "b155267da3bc130c5be45118a3b835f331f1f62d",
        "984e9916e8cad3878bcfd9d4e22d3e500669557fb371775bdb64bf8d1c227d61",
    ),
}
WRITERS = "f3cfdff0f976e2608907209e74882195ecaa8225e123b364deabee99fa6a3d78"
FINALISTS = "1f0be52d6e767bed36ac137e6ed5c7e479b97d08dfdf8edeb20be57fa37b8ffa"
# #20 reports its canonical JSON digest, distinct from the sealed file digest above.
MODEL_SCREEN = "040a6a9b4600e60014fa189afac2ad5563f8e901332a975aa6a424911e129c7d"
CHECKPOINT = "734979ee6f2e51b194a223139ce58b00f7a6dde2"
GRAPH = "scripts/nano_c4_campaign.py"
REFERENCE = "scripts/nano_c4_reference.py"
SCREEN = "scripts/mi210_nano_writers.py"
MODEL = "src/vllm_cdna2/models/mistral5_nano/run_finalist_model.py"
COMPARE = "scripts/nano_graph_writer.py"


class Stage(NamedTuple):
    pr: int
    source: str
    minutes: int
    needs: tuple[str, ...] = ()
    option: str = ""

    @property
    def partition(self):
        return "MI210" if self.source == SCREEN else "MI250"


# Slurm gets every eligible stage before the controller waits for results.
# Graph and reference summaries are wheel-specific, including on the integrated build.
STAGES = {
    "nano-graph": Stage(16, GRAPH, 210),
    "nano-c1": Stage(20, MODEL, 180, (), "c1"),
    "nano-ref-graph": Stage(19, GRAPH, 210),
    "nano-ref": Stage(19, REFERENCE, 190, ("nano-ref-graph",)),
    "nano-writers": Stage(3, SCREEN, 10, ("nano-graph", "nano-ref")),
    "nano-wide": Stage(20, MODEL, 210, ("nano-ref-graph", "nano-ref", "nano-graph"), "c4-wide"),
    "nano-narrow": Stage(20, MODEL, 210, ("nano-ref-graph", "nano-ref", "nano-graph"), "c4-narrow"),
    "nano-integrated-graph": Stage(21, GRAPH, 210),
    "nano-integrated-ref": Stage(21, REFERENCE, 190, ("nano-integrated-graph",)),
    "nano-integrated-screen": Stage(21, SCREEN, 10, ("nano-integrated-ref", "nano-writers")),
    "nano-writer-c1": Stage(21, COMPARE, 120, ("nano-integrated-screen",), "b64w1"),
    "nano-writer-c4": Stage(21, COMPARE, 120, ("nano-integrated-screen",), "b128w2"),
    "nano-extended": Stage(21, GRAPH, 180, ("nano-writer-c1", "nano-writer-c4"), "c1=b64w1,c4=b128w2"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(raw):
    def unique(pairs):
        data = dict(pairs)
        require(len(pairs) == len(data), "Duplicate Nano field")
        return data

    value = json.loads(raw, object_pairs_hook=unique)
    require(isinstance(value, dict), "Expected Nano object")
    json.dumps(value, allow_nan=False)
    return value


def read(path):
    return parse(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def eligible(pr):
    n = pr["number"]
    return (
        n in PINS
        and pr["head"]["sha"] == PINS[n][0]
        and any(label["name"] == "ready-gpu" for label in pr.get("labels", []))
    )


def verify_bundle(bundle, number):
    _, seal = PINS[number]
    kit = bundle / "kit"
    path = kit / "manifest.json"
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == seal, "Nano kit manifest changed")
    manifest = parse(raw)
    wheel = manifest["wheel"]
    require(re.fullmatch(r"vllm_cdna2-[\w.-]+\.whl", wheel), "Unexpected Nano wheel")
    for name, expected in manifest["files"].items():
        f = kit / name
        require(f.is_file() and not f.is_symlink() and digest(f) == expected, "Nano kit file changed")
    if number in (3, 20, 21):
        expected = FINALISTS if number == 20 else WRITERS
        require(digest(bundle / "report.json") == expected, "Nano offline report changed")
    return wheel, manifest["files"][wheel]


def check_model(model, plan):
    # Metadata only on login. The model runners hash every shard on compute.
    files = plan["files"]
    require({p.name for p in model.iterdir()} == {*files, "config.json"}, "Wrong Nano model folder")
    require(digest(model / "config.json") == plan["config_sha256"], "Wrong Nano config")
    for name, info in files.items():
        f = model / name
        require(f.is_file() and not f.is_symlink() and f.stat().st_size == info["size"], "Wrong Nano shard")


def check_timing(row):
    values = [row[key] for key in ("minimum", "median", "maximum")]
    require(
        all(type(x) in (float, int) for x in values)
        and 0 < values[0] <= values[1] <= values[2] <= sys.float_info.max,
        "Invalid Nano timing range",
    )


def validate_finalist(option, summary):
    rows = 1 if option == "c1" else 4
    tile = "w1-w1-b16" if option == "c4-narrow" else "w1-w2-b32"
    reports = summary["reports"]
    require(
        summary.get("screen") == MODEL_SCREEN
        and summary.get("checkpoint") == CHECKPOINT
        and summary["plan"]["key"] == f"gdp-w1/score-w8/mix-w4/{tile}/w2-w2-b8"
        and summary["plan"]["name"] == option
        and type(summary["plan"]["rows"]) is int
        and summary["plan"]["rows"] == rows
        and isinstance(reports, dict)
        and set(reports) == {f"{phase}-{arm}" for phase in ("parity", "AB", "BA") for arm in ("off", option)},
        "Incomplete finalist comparison",
    )
    base = reports["parity-off"]
    require(re.fullmatch("[a-f0-9]{64}", base["routes"]), "Missing Nano routes")
    for label, report in reports.items():
        phase, arm = label.split("-", 1)
        require(
            report["name"] == arm
            and report["hardware"] == base["hardware"]
            and "MI250" in report["hardware"]
            and report["compiler"] == base["compiler"]
            and report["compiler"]
            and all(type(report.get(k)) is int and report[k] > 0 for k in ("peak_bytes", "free_bytes"))
            and report["dispatch"],
            "Changed finalist runtime or missing memory or dispatch",
        )
        if phase == "parity":
            require(report["decisions"] == 640 and report["routes"] == base["routes"], "Route drift")
            cold = [True] * (10 if rows == 1 else 2)
        else:
            batches = {"english", "code"} if rows == 1 else {"english-code-french-maths"}
            require(set(report["timing"]) == batches, "Missing finalist timing")
            cold = [True] + [False] * (4 * len(batches) - 1)
            for batch, timings in report["timing"].items():
                for key in ("batch_tps", "elapsed"):
                    check_timing(timings[key])
                # #20 measures three fixed 64-decision trials per batch. The
                # reciprocal reverses the order, including the middle trial.
                for speed, duration in (("minimum", "maximum"), ("median", "median"), ("maximum", "minimum")):
                    require(
                        math.isclose(
                            float(timings["batch_tps"][speed]) * timings["elapsed"][duration],
                            64 * rows,
                            rel_tol=1e-12,
                        ),
                        "Inconsistent finalist work",
                    )
                for user in batch.split("-"):
                    for metric in ("ttft", "decode_tps", "p95_s"):
                        check_timing(timings[f"{user}_{metric}"])
        for first, observed in zip(cold, report["dispatch"], strict=True):
            steps = 63 - int(first)
            selected = arm == option
            require(
                observed
                == dict(
                    body=steps,
                    head=steps,
                    finalist=steps if selected else 0,
                    captures=int(first and selected),
                )
                and all(type(x) is int for x in observed.values()),
                "Wrong finalist dispatch",
            )


def check_memory(memory):
    # #19 and #21 use the same accounting fields. Peak reservation is
    # historical, so it need not coexist with the final free-byte reading.
    fields = (
        "cache_bytes",
        "peak_bytes",
        "peak_reserved",
        "free_bytes",
        "total_bytes",
        "allocator_slack",
        "transient_high_water",
    )
    require(all(type(memory.get(key)) is int for key in fields), "Missing memory counters")
    cache, peak, reserved, free, total, slack, transient = (memory[key] for key in fields)
    require(
        0 < cache <= peak <= reserved <= total
        and 0 < free <= total
        and 0 <= slack <= reserved
        and 0 <= transient <= peak,
        "Invalid memory counters",
    )


def validate_summary(stage, summary, wheel):
    seal = PINS[stage.pr][1]
    require(summary.get("wheel") == wheel and summary.get("manifest") == seal, "Wrong Nano build")
    require(summary.get("rollback") is True, "Missing Nano rollback")
    require(
        summary.get("passed", True) is True and summary.get("status", "complete") == "complete",
        "Failed Nano stage",
    )
    if stage.source == GRAPH:
        require(
            summary.get("passed") is True
            and summary.get("stages") == ["first", "reverse", "http-four", "restore", "http-two"]
            and summary.get("writer_policy", "off") == (stage.option or "off"),
            "Incomplete graph campaign",
        )
    elif stage.source == REFERENCE:
        require(
            summary.get("passed") is True
            and summary.get("orders") == [["serial", "concurrent"], ["concurrent", "serial"]]
            and set(summary["results"]) == {"serial-1", "concurrent-1", "concurrent-2", "serial-2"}
            and all(row["statistics"] and row["memory"] for row in summary["results"].values()),
            "Incomplete reference",
        )
        for result in summary["results"].values():
            free = result["memory"]["free_bytes"]
            require(type(free) is int and free > 0, "Missing memory headroom")
            stats = result["statistics"]
            check_memory(result["memory"])
            for key in ("aggregate_tps", "seconds"):
                check_timing(stats[key])
            for user in ("english", "code", "french", "maths"):
                for key in ("ttft", "elapsed", "decode_tps"):
                    check_timing(stats["users"][user][key])
                row = stats["users"][user]
                require(
                    all(
                        row["ttft"][k] < row["elapsed"][k] <= stats["seconds"][k]
                        for k in ("minimum", "median", "maximum")
                    ),
                    "Inconsistent reference duration",
                )
    elif stage.source == MODEL:
        validate_finalist(stage.option, summary)
    elif stage.source == COMPARE:
        require(
            summary["order"] == ["off", stage.option, stage.option, "off"]
            and type(summary["exact_steps"]) is int
            and type(summary["rows"]) is int
            and summary["exact_steps"] == 14
            and summary["rows"] == (1 if stage.option == "b64w1" else 4),
            "Incomplete writer comparison",
        )
    else:
        require(summary.get("status") == "complete", "Incomplete writer screen")


def receipt(name, raw, job, wheel):
    stage = STAGES[name]
    sha, seal = PINS[stage.pr]
    require(re.fullmatch("[1-9][0-9]*", job), "Invalid Nano job")
    validate_summary(stage, parse(raw), wheel)
    return dict(
        stage=name, job=job, sha=sha, manifest=seal, wheel=wheel, summary=hashlib.sha256(raw).hexdigest()
    )


def check_receipt(name, evidence, job, root):
    # Verify against the producer's pinned kit, never a self-declared wheel or the child's kit.
    pr = STAGES[name].pr
    _, wheel = verify_bundle(root / "nano" / PINS[pr][0], pr)
    raw = (evidence / "results/summary.json").read_bytes()
    record = read(evidence / "receipt.json")
    require(record == receipt(name, raw, job, wheel), "Changed Nano prerequisite")
    return raw


def invoke(module, *args, capture=False):
    return subprocess.run(
        [sys.executable, "-u", "-m", module, *map(str, args)],
        stdout=subprocess.PIPE if capture else None,
        text=True,
        check=True,
    ).stdout


def execute(name, bundle, out, model, previous, job):
    import time

    stage = STAGES[name]
    seal = PINS[stage.pr][1]
    wheel, wheel_hash = verify_bundle(bundle, stage.pr)
    kit = bundle / "kit"
    report = bundle / "report.json"
    args = (model, kit, seal)
    dest = out / "results"
    module = stage.source.removesuffix(".py").replace("/", ".").removeprefix("src.")
    common = dict(manifest=seal, wheel=wheel_hash, rollback=True)
    if stage.source == GRAPH:
        invoke(module, *args, dest, *(["--writers", stage.option] if stage.option else []))
    elif stage.source == REFERENCE:
        invoke(module, *args, dest, "--graph-summary", previous[stage.needs[0]])
    elif stage.source == MODEL:
        flags = []
        if stage.needs:
            flags = ["--capacity", previous["nano-ref"], "--graph", previous["nano-ref-graph"]]
        invoke(module, stage.option, report, *flags, "run", *args, dest)
    elif stage.source == SCREEN:
        dest.mkdir()
        text = invoke(
            module,
            "--approved-synthetic",
            "--screen",
            report,
            "--wheel",
            kit / wheel,
            "--sha256",
            wheel_hash,
            "--stop-epoch",
            int(time.time()) + 570,
            capture=True,
        )
        (dest / "screen.log").write_text(text)
        last = parse(text.strip().splitlines()[-1])
        require(
            last["status"] == "complete" and last["rollback"] == "passed" and last["wheel"] == wheel_hash,
            "Writer screen failed",
        )
        (dest / "summary.json").write_text(json.dumps(dict(**common, status=last["status"])))
    elif stage.source == COMPARE:
        dest.mkdir()
        paths = []
        rows = 1 if stage.option == "b64w1" else 4
        for i, writer in enumerate(("off", stage.option, stage.option, "off")):
            paths.append(dest / f"arm-{i}.json")
            invoke(module, "run", *args, rows, writer, paths[-1])
        comparison = parse(invoke(module, "compare", *paths, capture=True).strip().splitlines()[-1])
        (dest / "summary.json").write_text(json.dumps(dict(**common, **comparison)))
    record = receipt(name, (dest / "summary.json").read_bytes(), job, wheel_hash)
    (out / "receipt.json").write_text(json.dumps(record))


def prepare(name, sha, partition, root, work):
    stage = STAGES[name]
    require(sha == PINS[stage.pr][0] and partition == stage.partition, "Wrong Nano revision or partition")
    bundle = root / "nano" / sha
    wheel, _ = verify_bundle(bundle, stage.pr)
    jobs = read(work / "needs.json")
    require(set(jobs) == set(stage.needs), "Missing Nano dependencies")
    require(len(set(jobs.values())) == len(jobs), "Repeated Nano dependency")
    inputs = work / "inputs"
    inputs.mkdir()
    for key, job in jobs.items():
        source = work.parent / key / "evidence"
        (inputs / key).write_bytes(check_receipt(key, source, job, root))
    (work / "evidence").mkdir()
    print(wheel)


if __name__ == "__main__":
    mode, name, sha, partition, job = sys.argv[1:]
    stage = STAGES[name]
    require(re.fullmatch("[1-9][0-9]*", job), "Missing Slurm allocation")
    if mode == "prepare":
        prepare(name, sha, partition, Path.home() / ".local/share/pr-night", Path.cwd())
    else:
        require(mode == "run" and partition == stage.partition and sha == PINS[stage.pr][0], "Wrong Nano job")
        execute(
            name,
            Path("/bundle"),
            Path("/evidence"),
            Path("/models"),
            {k: Path("/inputs") / k for k in stage.needs},
            job,
        )
