"""Opt-in MI210 comparisons. Default to validating the sites and printing a plan."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from cdna2 import linear_rotation as rotation, linear_timing as linear
from cdna2.io import read, rows, save, sha
from cdna2.models import ROOT
from scripts import conv_tail_stage, conv_tail_study as tail, dspark_pair, mini_width_study as width
from scripts.dspark_pair import require


def launch(builds, arm, dest, cmd, mounts):
    # Only forward the requested checkpoint mounts. In particular, do not
    # share a Triton cache or a response policy across experimental sites.
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CDNA2_", "INKLING2_"))}
    env.update(ROCR_VISIBLE_DEVICES="0", CDNA2_RESULTS=str(dest),
               CDNA2_PLUGIN_SITE=str(builds / arm / "site"), CDNA2_VERIFIER_BASE=str(builds / "control"))
    env.update(mounts)
    subprocess.run(["bash", "scripts/rocm-python.sh", *cmd], cwd=ROOT, env=env, check=True)


def inputs(step):
    paths = {}
    if step != "rotation":
        paths["INKLING2_MINI_CHECKPOINT"] = Path(os.environ["INKLING2_MINI_CHECKPOINT"]).resolve(strict=True)
    if step == "width":
        for k in ("INKLING2_DSPARK_CHECKPOINT", "CDNA2_VERIFIER_CONTROLS", "CDNA2_NATIVE_INPUTS"):
            paths[k] = Path(os.environ[k]).resolve(strict=True)
        require(sha(paths["CDNA2_NATIVE_INPUTS"]) == dspark_pair.INPUT_SHA
                and (paths["CDNA2_VERIFIER_CONTROLS"] / "status.json").is_file(), "Missing controls or inputs")
    return {k: str(p) for k, p in paths.items()}


def projections(dest, tokens, identity):
    complete = read(dest / "complete.json")
    cfg = read(dest / "config.json")
    data = rows(dest / "components.jsonl")
    require(cfg["tokens"] == tokens and cfg["build_sha256"] == identity
            and cfg["budget"] == max(64*rotation.MIB, 4*(cfg["l2_reported_bytes"] or 0))
            and len(data) == len(list(linear.shapes())) == complete["cases"]
            and complete["config"] == sha(dest / "config.json")
            and complete["measurements"] == sha(dest / "components.jsonl"), "Unmatched rotation results")
    result = []
    for (s, n, k, fp), row in zip(linear.shapes(), data, strict=True):
        hot = row["reuse"]
        expected = rotation.compare(hot, row["rotated"], cfg["budget"])
        require((hot["streams"], hot["n"], hot["k"], hot["tokens"]) == (s, n, k, tokens)
                and hot["dtype"] == ("torch.float32" if fp else "torch.bfloat16")
                and expected == row["comparison"], "Changed shape or projection comparison")
        result.append(dict(streams=s, n=n, k=k, **expected))
    return result


def run(args):
    builds, root = args.builds.resolve(), args.output.resolve()
    sites = conv_tail_stage.prepare(builds)
    step = args.step
    if step == "width":
        jobs = [dict(mode=args.mode, clients=args.clients, repeats=args.repeats, build=sites["control"])]
    elif step == "rotation":
        jobs = [dict(tokens=t) for t in ([args.tokens] if args.tokens else rotation.WIDTHS)]
    else:
        jobs = [dict(phase=args.phase, budget=args.budget if args.phase == "256k" else 512,
                     arm=name, build=sites[name]) for name in ("control", "tail")]
    plan = dict(step=step, sites=sites, jobs=jobs, engine_starts=7 if step == "width" else 2 if step == "tail" else 0)
    if not args.execute and not args.verify:
        return dict(plan, execute=False)
    if args.execute:
        mounts = inputs(step)
        root.mkdir(parents=True)
        save(root / "study.json", plan)
    require(plan == read(root / "study.json"), "Changed study plan")
    reports = {}
    for job in jobs:
        key = str(job.get("tokens", job.get("arm", "width")))
        dest = root / key
        if args.execute:
            dest.mkdir()
            if step == "rotation":
                cmd = ["-m", "cdna2.linear_rotation", "--tokens", key, "--output", "/results"]
            else:
                save(dest / "job.json", job)
                cmd = (["--mini-width-study", "-m", "scripts.mini_width_study", "--execute"] if step == "width"
                       else ["--conv-tail-study", "-m", "scripts.conv_tail_study", "--execute"])
            launch(builds, job.get("arm", "control"), dest, cmd, mounts)
        if step == "rotation":
            reports[key] = projections(dest, job["tokens"], sites["control"])
        elif step == "width":
            cfg = read(dest / "plan.json")
            require(read(dest / "job.json") == job and cfg["source"] == "device"
                    and cfg["build"] == job["build"] and cfg["mode"] == job["mode"]
                    and cfg["repeats"] == job["repeats"] and cfg["concurrency"] == job["clients"]
                    and cfg["cases_sha256"] == dspark_pair.CASES_SHA, "Wrong device comparison")
            reports[key] = width.run(dest, cfg)["summary"]
        else:
            reports[key] = tail.verify(dest, job)
            require(reports[key] == read(dest / "result.json"), "Changed cache evidence")
    if step == "tail":
        reports = tail.compare(**reports)
    if args.execute:
        save(root / "summary.json", reports)
    require(read(root / "summary.json") == reports, "Changed study summary")
    return reports


def parse(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--builds", type=Path, default=ROOT / "builds")
    cli.add_argument("--output", type=Path, required=True)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--execute", action="store_true")
    group.add_argument("--verify", action="store_true")
    steps = cli.add_subparsers(dest="step", required=True)
    w = steps.add_parser("width")
    w.add_argument("--mode", choices=dspark_pair.MODES, default="decode-graph")
    w.add_argument("--clients", type=int, choices=(1, 2), default=1)
    w.add_argument("--repeats", type=int, choices=(3, 5), default=3)
    t = steps.add_parser("tail")
    t.add_argument("--phase", choices=tail.PHASES, required=True)
    t.add_argument("--budget", type=int, choices=(1024, 2048, 4096, 8192), default=4096)
    r = steps.add_parser("rotation")
    r.add_argument("--tokens", type=int, choices=rotation.WIDTHS)
    return cli.parse_args(argv)


if __name__ == "__main__":
    print(json.dumps(run(parse()), indent=2))
