"""Separate, dry-by-default MI210 diagnostics. Never starts a VM or changes the fixed job queue."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from cdna2 import fusion
from cdna2.io import digest, read, save, sha
from cdna2.models import ROOT
from scripts import dspark_pair as pair, verifier_select, verifier_stage, verifier_study
from scripts.dspark_pair import require


def launch(site, out, args, baseline):
    env = dict(os.environ, CDNA2_RESULTS=str(out.resolve()), CDNA2_PLUGIN_SITE=str(site.resolve()),
               CDNA2_VERIFIER_BASE=str(baseline.resolve()), ROCR_VISIBLE_DEVICES="0")
    for name in ("CDNA2_KERNEL_CACHE", "CDNA2_TEST_WHEELS", "CDNA2_DSPARK_FUSION", "CDNA2_MINI_RESPONSE_POLICY"):
        env.pop(name, None)
    subprocess.run(["bash", "scripts/rocm-python.sh", *args], cwd=ROOT, env=env, check=True)


def select(root, builds, baseline):
    captures = [verifier_study.verify(root / f"capture-{n}") for n in (1, 2)]
    require(captures[0]["controls"] == captures[1]["controls"] and captures[0]["start"] != captures[1]["start"]
            and all(r["job"]["capture"] and r["cases"] == pair.CASES_SHA for r in captures),
            "Inconsistent route captures")
    source = (builds / "control/site/cdna2_inkling/ops/cdna2.py").read_text(encoding="utf8")
    from cdna2.verifier import projection_sources
    require((root / "expert/verifier_projections.py").read_text(encoding="utf8") == projection_sources(source),
            "Changed component kernels")
    selection = verifier_select.select(root, baseline, captures)
    path = root / "selection.json"
    if path.exists():
        require(selection == read(path), "Changed measurement set. Use a fresh round.")
    else:
        save(path, selection)
    return selection


def run_engine(root, builds, baseline, selection, name, clients, index, repeats, capture=False):
    build = verifier_stage.prepare(builds, name, selection)
    table = None if name in ("control", "A") else verifier_stage.variants(selection["table"])[name][1]
    job = dict(variant=name, clients=clients, index=index, repeats=repeats, fusion=name.startswith("A"),
               build=build, baseline=baseline, table=table, capture=capture)
    if not root.exists():
        root.mkdir(parents=True)
        save(root / "job.json", job)
        launch(builds / name / "site", root, ["--verifier-study", "-m", "scripts.verifier_study", "--execute"],
               builds / "control")
    result = verifier_study.verify(root)
    require(result["source"] == "device" and result["build"] == build and result["job"] == job
            and result["clients"] == clients and result["repeats"] == repeats and result["cases"] == pair.CASES_SHA,
            "Changed or synthetic engine")
    return result


def run(args):
    builds, root = args.builds.resolve(), args.output.resolve()
    name, base = args.variant, args.against
    if args.step == "compare":
        require(name and name != base and (base == "control" or name.startswith("A-")),
                "Choose a distinct candidate and a matching baseline")
    if args.step != "select" and not args.execute:
        return dict(execute=False, step=args.step, variant=name, baseline=base, clients=args.clients,
                    repeats=args.repeats, starts={"routes": 2, "compare": 4 * (1 if args.clients else 2),
                                                 "components": 0}[args.step])
    control = builds / "control/site"
    baseline = fusion.verify(control, "control", control)
    if args.step in ("routes", "compare"):
        require(sha(Path(os.environ["CDNA2_NATIVE_INPUTS"])) == pair.INPUT_SHA,
                "Wrong native inputs")
        for k in ("INKLING2_MINI_CHECKPOINT", "INKLING2_DSPARK_CHECKPOINT", "CDNA2_VERIFIER_CONTROLS"):
            require(Path(os.environ[k]).is_dir(), "Missing " + k)
    if args.step == "routes":
        return {n: run_engine(root / f"capture-{n}", builds, baseline, None, "control", n, 0,
                              args.repeats, True)["routes"]["calls"] for n in (1, 2)}
    if args.step == "components":
        for n in (1, 2):
            capture = verifier_study.verify(root / f"capture-{n}")
            require(capture["source"] == "device" and capture["build"] == baseline and capture["job"]["capture"]
                    and capture["clients"] == n, "Complete live routes first")
        for tokens in (0, 8, 16):
            dest = root / (f"linear-{tokens}" if tokens else "expert")
            cmd = (["cdna2.linear_timing", "--tokens", str(tokens)] if tokens else
                   ["cdna2.verifier_device", "--checkpoint", "/model"])
            if not dest.exists():
                launch(control, dest, ["-u", "-m", *cmd, "--output", "/results"], builds / "control")
            require((dest / "complete.json").is_file(), "Incomplete screen. Preserve it and use a fresh directory.")
        return dict(measured=True, next_step="select")
    selection = None
    if args.step == "select" or name != "A":
        selection = select(root, builds, baseline)
        choices = verifier_stage.variants(selection["table"])
        if args.step == "select":
            identities = {v: verifier_stage.prepare(builds, v, selection, create=not (builds / v).exists())
                          for v in choices}
            return dict(selection=digest(selection), variants=identities, table=selection["table"])
        require(name in choices, "No matching winner in measured table")
    report = {}
    for clients in ([args.clients] if args.clients else [1, 2]):
        folder = root / f"{name}-vs-{base}-c{clients}-r{args.repeats}"
        legs = [run_engine(folder / f"{arm}-{i}", builds, baseline, selection, arm, clients, i, args.repeats)
                for arm, i in ((base, 0), (name, 0), (name, 1), (base, 1))]
        if selection:
            captured = verifier_study.verify(root / f"capture-{clients}")
            require(legs[0]["controls"] == captured["controls"], "Different fixed gates since route capture")
            if captured["repeats"] == args.repeats:
                require(captured["reference"] == legs[0]["reference"], "Capture changed outputs")
        comparison = verifier_study.compare(legs)
        save(folder / "comparison.json", comparison)
        report[clients] = comparison["candidate_over_control"]
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("step", choices=("routes", "components", "select", "compare"))
    p.add_argument("builds", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--variant", choices=("A", "expert", "linear", "both", "A-expert", "A-linear", "A-both"))
    p.add_argument("--against", choices=("control", "A"), default="control")
    p.add_argument("--clients", type=int, choices=(1, 2))
    p.add_argument("--repeats", type=int, choices=(3, 5), default=3)
    p.add_argument("--execute", action="store_true")
    options = p.parse_args()
    if options.step != "compare" and (options.clients or options.variant or options.against != "control"):
        p.error("Only comparisons select a variant or client count")
    print(json.dumps(run(options), indent=2))
