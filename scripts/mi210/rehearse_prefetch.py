"""Linux CPU rehearsal with synthetic engines and an argument recorder. No device or remote access."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import native
import reasoning as r
import prefetch_queue as q
from cdna2.io import digest, read, save
from cdna2 import serve
from scripts import dspark_fake as fake, verifier_rehearse, verifier_study
from scripts.dspark_pair import require
from scripts.mi210 import prefetch_jobs as jobs


class FixtureEngine(verifier_rehearse.FakeEngine):
    @contextmanager
    def engine(self, cfg, out, index):
        with super().engine(cfg, out, index) as dispatch:
            (worker,) = dispatch["workers"]
            worker["site_sha256"] = self.job["build"]
            save(out / "worker-0.json", worker)
            yield dispatch


def rejected(fn):
    try:
        fn()
    except (ValueError, KeyError, FileNotFoundError):
        return
    raise AssertionError("Expected rejection")


def check_repair(run, profile, plan):
    """A failed component can yield at a job boundary, without bypassing other controls."""
    cfg = dict(tag=run.name, native_plan=plan["native_plan"], work=20000)
    request = dict(tag=run.name, native_plan=plan["native_plan"], failed_job="prefetch-512",
                   required_seconds=10000, cpu_report_sha256=digest("cpu"), replacement_sha256=digest("new"))
    decisions = q.repair_boundary(r.c.disposition, run, cfg, profile)
    state = {}
    save(run / q.REQUEST, request)
    for name, job in profile.items():
        outcome = decisions(job, state, 0, cfg["work"], 90)
        if name == "prefetch-512":
            require(outcome == "ready", "Fixture cannot reach first component")
            state[name] = dict(state="failed", code=1)
        elif name in plan["queued"]:
            require(outcome == "blocked", "Repair must preserve failed dependencies")
            state[name] = dict(state=outcome)
        elif name in list(profile)[:19]:
            require(outcome == "ready", "Skipped a control")
            state[name] = dict(state="pass", code=0)
        else:
            require(outcome in ("refused", "blocked"), "Started repeat work after deferral")
            state[name] = dict(state=outcome)
    require(read(run / q.HANDOFF)["first_deferred"] == native.screen.SCREEN, "Wrong boundary")
    require(state["prefetch-512"]["state"] == "failed", "Erased original failure")
    rejected(lambda: native.check_completion(profile, state, True))


def check_short(run, profile):
    graph, eager = profile["model-decode-graph"], profile["model-eager"]
    require(all(profile[k]["argv"][-1] == "--decode-graph" for k in (r.NAME, native.ZERO)),
            "Both response probes must use graphs")
    require(graph["name"] in eager["needs"] and graph == r.profile(**r.PROOF)[graph["name"]],
            "Missing full graph prerequisite")
    require(eager["argv"][-3:] == [f"--deselect={r.g.MODEL_FILE}::{n}" for n in r.g.APPLICATION_NODES],
            "Unexpected eager deselections")
    cases = run / "selected.json"
    for job, nodes in ((graph, r.g.PARITY_NODES + r.g.APPLICATION_NODES), (eager, r.g.PARITY_NODES)):
        selected = [f"{r.g.MODEL_FILE}::{n}" for n in nodes]
        save(cases, selected)
        r.g.collected(cases, job["name"], short_eager=True)
        if job == eager:
            rejected(lambda: r.g.collected(cases, job["name"]))
        for bad in (selected[:-1], selected[:-1] + [selected[0]]):
            save(cases, bad)
            rejected(lambda: r.g.collected(cases, job["name"], short_eager=True))
    save(run / "status.json", {graph["name"]: dict(state="failed", code=1)})
    with patch.object(r.g, "junit", side_effect=AssertionError("Failed prerequisite bypassed")):
        rejected(lambda: r.g.check(eager["name"], run, set(), None, short_eager=True))


def rehearse(inputs, output, focused=False, short_eager=False):
    plan, original = q.selection(r, native, inputs, focused, short_eager)
    profile = q.install(r, native, plan, original)
    cases = native.inputs(inputs, r.g.S / "configs/dspark-workloads.json")
    names = list(jobs.COMPONENTS) + list(jobs.PREDICTION)
    require(
        plan["queued"] == names == list(profile)[19:23] and len(profile) == (23 if focused else 37)
        and list(profile)[3] == native.ZERO and list(profile)[16:19] == ["smoke", "eager", "graph"],
        "Changed order",
    )
    fixed = r.profile(**plan["fixed"])
    require(set(list(profile)[:19]) == set(fixed) | {native.ZERO}, "Changed admission")
    if not focused:
        require(all(profile[j["name"]] == j for j in original["jobs"]), "Original jobs changed")
        tail = [j["name"] for j in original["jobs"] if j["name"] not in list(profile)[:19]]
        require(list(profile)[23:] == tail and tail[0] == native.screen.SCREEN, "Changed comparison order")
    counts = {}
    with TemporaryDirectory() as tmp:
        run = Path(tmp)
        if short_eager:
            check_short(run, profile)
        if not focused:
            check_repair(run, profile, plan)
        for name in ("results", "prefetch", "home", "mini", "mtp", "bin"):
            (run / name).mkdir()
        save(run / "results/status.json", {})
        shutil.copyfile(inputs, run / "inputs.private.json")
        binary = run / "bin"
        for cmd in ("bash", "realpath", "dirname", "mkdir"):
            (binary / cmd).symlink_to("/usr/bin/" + cmd)
        (binary / "python3").symlink_to(sys.executable)
        recorder = binary / "docker"
        recorder.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
        recorder.chmod(0o700)
        states = {}
        for name, job in profile.items():
            require(r.c.disposition(job, states, 0, job["seconds"] + 91, 90) == "ready", "Unreachable job")
            require(r.c.disposition(job, states, 0, job["seconds"] + 90, 90) == "refused", "Late start")
            if name in names:
                require(
                    r.c.disposition(job, dict(states, **{native.ZERO: {"state": "failed"}}), 0, 50000, 90)
                    == "ready", "Zero probe must stay independent"
                )
                for dep in job["needs"]:
                    require(
                        r.c.disposition(job, dict(states, **{dep: {"state": "failed"}}), 0, 50000, 90)
                        == "blocked",
                        "Ignored failed prerequisite",
                    )
            states[name] = dict(state="pass", code=0)
        rejected(lambda: r.c.protect(run))
        for name in names:
            job = profile[name]
            with (
                patch.object(r.c, "protect", return_value={k: str(run / k) for k in ("home", "mini", "mtp")}),
                patch.object(r.c.dspark, "verify_draft", return_value=r.g.MTP),
            ):
                env = r.c.environment(run, job)
            env["PATH"] = str(binary)
            root = Path(env["PREFETCH_RESULTS"])
            root.mkdir()
            if name in jobs.COMPONENTS:
                require(
                    "INKLING2_MINI_CHECKPOINT" not in env and "INKLING2_DSPARK_CHECKPOINT" not in env,
                    "Component must have no model mounts",
                )
                env["CDNA2_RESULTS"] = str(root)
                for number in job["prefetch"]["ids"]:
                    cmd = ["bash", "scripts/mi210/prefetch_component.sh", str(number)]
                    args = subprocess.run(
                        cmd, env=env, cwd=r.g.S, check=True, capture_output=True, text=True
                    ).stdout.splitlines()
                    require(
                        args[0] == "run"
                        and "--pull never --network none" in " ".join(args)
                        and args[-6:]
                        == ["--execute", str(number), "--pairs", "12", "--output", f"/results/{number}.json"]
                        and any("dst=/bench,readonly" in k for k in args),
                        "Component isolation",
                    )
                counts[name] = len(job["prefetch"]["ids"])
                continue
            n = jobs.PREDICTION[name]
            legs = []
            for variant, index in jobs.ORDER:
                leg = root / f"{variant}-{index}"
                leg.mkdir()
                arm = jobs.arm(variant, index, n, plan["site"], plan["prediction_site"])
                save(leg / "job.json", arm)
                base = r.g.S / "staging/mini-parity"
                site = base / "site" if variant == "control" else r.g.S / "staging/predictive/site"
                recorded = dict(
                    env,
                    CDNA2_VERIFIER_BASE=str(base),
                    CDNA2_VERIFIER_CONTROLS=str(run / "results"),
                    CDNA2_PLUGIN_SITE=str(site),
                    CDNA2_RESULTS=str(leg),
                )
                cmd = [
                    "bash",
                    "scripts/rocm-python.sh",
                    "--verifier-study",
                    "-m",
                    "scripts.verifier_study",
                    "--execute",
                ]
                args = subprocess.run(
                    cmd, cwd=r.g.S, env=recorded, check=True, capture_output=True, text=True
                ).stdout.splitlines()
                require(
                    args[:2] == [arm["build"], "run"]
                    and "--pull never --network none" in " ".join(args)
                    and args[-3:] == cmd[-3:]
                    and all(
                        any("dst=" + t + ",readonly" in p for p in args)
                        for t in (
                            "/model",
                            "/mtp",
                            "/native-inputs.json",
                            "/controls",
                            "/control",
                            "/opt/cdna2",
                        )
                    ),
                    "Wrong DSpark mounts",
                )
                spec = fake.plan(leg, "decode-graph", cases, n, 3)
                spec.update(
                    job=arm,
                    graph_only=True,
                    build=arm["build"],
                    cases_sha256=digest(cases),
                    controls="synthetic",
                )
                with (
                    patch("socket.socket", side_effect=AssertionError("No network")),
                    patch("subprocess.Popen", side_effect=AssertionError("No subprocess")),
                    patch.object(serve, "serving", side_effect=AssertionError("No server")),
                ):
                    verifier_study.execute(leg, spec, FixtureEngine(arm))
                    legs.append(verifier_study.verify(leg))
            comparison = verifier_study.compare(legs)
            require(
                comparison["requests"] == 72
                and all(x["counters"][0] == x["counters"][1] for x in comparison["pairs"]),
                "Synthetic parity mismatch",
            )
            rejected(lambda: jobs.verify_job(name, root))
            rejected(lambda: verifier_study.compare(legs[::-1]))
            counts[name] = comparison["requests"]
            marker = root / "predictive-0/dspark-0/verifier-dispatch.json"
            save(marker, dict(read(marker), keys=[]))
            rejected(lambda: verifier_study.verify(root / "predictive-0"))
        for name in states:
            if name in names:
                states[name]["detail"] = dict(native_plan=plan["native_plan"], source="synthetic")
            elif name in ("model-decode-graph", "model-eager"):
                states[name]["detail"] = dict(count=11 if short_eager and name == "model-eager" else 14)
            elif name not in fixed:
                states[name] = {"state": "refused", "requires": profile[name]["needs"]}
        save(run / "results/status.json", states)
        archive = run / "receipt.zip"
        r.exporter.pack(run / "results", archive)
        r.exporter.verify(archive)
        with ZipFile(archive) as z:
            redacted = json.loads(z.read("status.json"))
            require(
                set(redacted) == set(profile) and all("private" not in member for member in z.namelist()),
                "Incomplete export",
            )
            report = q.backend_report(plan, redacted)
            require(report["short_eager"] is short_eager, "Wrong reported model profile")
            if short_eager:
                redacted["model-decode-graph"]["detail"]["count"] = 13
                rejected(lambda: q.backend_report(plan, redacted))
            require(list(report["prefetch"]) == names and "screen" not in report, "Wrong backend report")
    save(
        output,
        dict(
            execution_authorized=False,
            hardware_evidence=False,
            short_eager=short_eager,
            native_plan=plan["native_plan"],
            ordered=names,
            counts=counts,
            supervised_jobs=len(profile),
            repair_boundary="no repeat jobs" if focused else "passed",
            docker="recorder",
            rehearsal="passed",
        ),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--focused", action="store_true")
    cli.add_argument("--short-eager", action="store_true")
    cli.add_argument("--reserve64-zero", action="store_true", required=True)
    args = vars(cli.parse_args())
    args.pop("reserve64_zero")
    rehearse(**args)
