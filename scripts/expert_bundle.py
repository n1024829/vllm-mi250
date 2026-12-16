"""Package an independent component only after matching CPU compilation and replay."""
import argparse
from gzip import GzipFile
from io import BytesIO
from pathlib import Path
import subprocess
import sys
import tarfile

from cdna2.io import read, save, sha
from cdna2.models import ROOT
from scripts import expert_trial as trial
from scripts.expert_trial import require


def validate(plan, compiled, replay):
    def check(mode, report):
        require(report["device_execution"] is False and report["action"] == mode
                and report["triton"] == "3.9.0", "Wrong CPU evidence")
        for name in ("expert_tune.py", "expert_candidates.py"):
            require(report["scripts"][name] == sha(ROOT / "scripts" / name), "Stale CPU evidence")
        for fmt in trial.LAYERS:
            for arm in trial.modes(fmt, 64):
                require(report["sources"][f"{fmt}_{arm}"] == trial.PINS[arm], "Unreviewed loader")

    check("compile", compiled)
    check("interpret", replay)
    require(compiled["sources"] == replay["sources"] and replay["checkpoint_sha256"] == plan["checkpoint_sha256"],
            "Different builds or checkpoint")
    objects = {entry["tag"]: entry for entry in compiled["results"]}
    rows = replay["results"]
    require(len(rows) == 36, "Incomplete route replay")
    for fmt in trial.LAYERS:
        operands = {(p["case"], p["mode"]): p for p in replay["probes"] if p["format"] == fmt}
        require(sum(p["pairs"] for (case, m), p in operands.items() if m == "control") == 65536,
                "Incomplete byte-pair coverage")
        for mode in trial.modes(fmt, 64):
            require(operands["direct", mode]["sha256"] == operands["direct", "control"]["sha256"],
                    "Operand mismatch")
        for repeat, proj in ((8, "w13"), (1, "w2")):
            for r, column in ((8, 0), (64, 1152), (128, 2272)):
                cases = [item for item in rows if (item["format"], item["projection"], item["rows"]) == (fmt, proj, r)]
                require([x["step"] for x in cases] == [0, 1, 2] and cases[0]["sha256"] == cases[2]["sha256"]
                        and cases[0]["sha256"] != cases[1]["sha256"] and
                        all(x["words"] == r * 32 and x["column"] == column and
                            set(x["modes"]) == set(trial.modes(fmt, r)) for x in cases), "Bad CPU route replay")
                for mode in trial.modes(fmt, r):
                    # 64 and 128 both specialise R as aligned i32, with the same launch options.
                    obj = objects[f"{fmt}_{mode}_r{min(64, r)}_{proj}"]
                    trial.binary(obj["dispatch"], mode, True)
                    cfg, opts = trial.params(fmt, repeat, r, mode)
                    require(obj["constants"] == cfg and obj["options"] == opts and not obj["stats"]["spill"]
                            and obj["stats"]["dots"] == 1, "Unexpected CPU compilation")
    return dict(device_execution=False, qualifies=False, grouped_objects=len(objects), probes=len(compiled["probes"]),
                replay_steps=len(rows), replay_words=sum(item["words"] for item in rows),
                cases=len(plan["cases"]), pairs=sum(len(list(trial.pairs(case))) for case in plan["cases"]))


def files(build):
    for name in trial.FILES:
        yield "scripts/" + name, ROOT / "scripts" / name
    for path in sorted((ROOT / "cdna2").rglob("*")):
        if path.suffix in (".json", ".py") and path.is_file():
            yield path.relative_to(ROOT).as_posix(), path
    for file in ("build.json", read(build / "build.json")["wheel"]):
        yield "control/" + file, build / file
    for path in sorted((build / "site").rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            yield "control/" + path.relative_to(build).as_posix(), path


def package(build, compiled, replay, output):
    plan = trial.plan(build / "site")
    report = validate(plan, read(compiled), read(replay))
    output.mkdir(parents=True, exist_ok=False)
    save(output / "plan.json", plan)
    archive = output / "expert-loaders.tar.gz"
    with archive.open("xb") as file, GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as compressed:
        with tarfile.open(mode="w", fileobj=compressed) as tar:
            for name, src in [*files(build), ("plan.json", output / "plan.json")]:
                require(not src.is_symlink(), "Refuse linked inputs")
                data = src.read_bytes()
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tar.addfile(info, BytesIO(data))
    (output / "expert-loaders.tar.gz.sha256").write_bytes(f"{sha(archive)}  {archive.name}\n".encode())
    dest = output / "source"
    with tarfile.open(archive, "r:gz") as tar:
        tar.extractall(dest, filter="data")
    subprocess.run([sys.executable, "-B", "-E", "-m", "scripts.expert_trial", "plan",
                    "control/site", "../rehearsed.json"], cwd=dest, check=True)
    require(sha(output / "plan.json") == sha(output / "rehearsed.json"), "Extracted plan drift")
    save(output / "rehearsal.json", dict(**report, compiled=sha(compiled), replay=sha(replay),
                                         plan=sha(output / "plan.json"), archive=sha(archive)))
    print(sha(archive), archive)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("build", "compiled", "replay", "output"):
        cli.add_argument(key, type=Path)
    args = cli.parse_args()
    package(args.build, args.compiled, args.replay, args.output)
