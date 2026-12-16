"""Linux-only offline rehearsal of the grouped decode plan, wheel builder and isolated commands."""

import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import native
import reasoning as r
from rehearse_prefetch import FixtureEngine, check_short, rejected
from cdna2 import fusion, serve
from cdna2.io import digest, read, rows, save, sha
from scripts import dspark_fake, verifier_rehearse, verifier_select, verifier_stage, verifier_study
from scripts.dspark_pair import require
from scripts.mi210 import decode_jobs as expert, decode_queue as queue


def admission(run, plan, jobs):
    states = {}
    for name, job in jobs.items():
        decide = r.c.disposition
        require(decide(job, states, 0, job["seconds"] + 91, 90) == "ready", "Unreachable job")
        require(decide(job, states, 0, job["seconds"] + 90, 90) == "refused", "Admitted late job")
        for dep in job["needs"]:
            require(decide(job, {**states, dep: {"state": "failed"}}, 0, 50000, 90) == "blocked",
                    "Bypassed prerequisite")
        states[name] = dict(state="pass", code=0)
    for failure in (native.ZERO, *expert.NAMES):
        trial = {}
        for name, job in jobs.items():
            outcome = decide(job, trial, 0, 50000, 90)
            if name in expert.NAMES and name != failure:
                depends = name in expert.TRIALS and (failure in expert.ROUTES or failure == expert.VERIFY)
                require(outcome == ("blocked" if depends else "ready"), "Wrong grouped decode dependency")
            failed = "timeout" if failure == expert.VERIFY else "failed"
            trial[name] = dict(state=failed if name == failure else "pass" if outcome == "ready" else outcome)
        if not plan["focused"]:
            require(trial["prefetch-512"]["state"] == "pass", "Lost independent work")
    if not plan["focused"]:
        seven_hour = "extras" in plan
        first, second = queue.prefetch.COMPONENTS if seven_hour else queue.prefetch.PREDICTION
        check = queue.pair_admission(decide, jobs)
        limit = jobs[first]["seconds"] + jobs[second]["seconds"] + 180
        require(check(jobs[first], states, 0, limit, 90) == "refused"
                and check(jobs[first], states, 0, limit+1, 90) == "ready", "Stranded optional pair")
        if seven_hour:
            budget = dict(work=queue.SEVEN_SECONDS-native.RESERVE_SECONDS, authorised_at=0)
            queue.check_window(native, budget, True)
            rejected(lambda: queue.check_window(native, dict(budget, work=budget["work"]+1), True))
            refused = {**states, **{k: dict(state="refused") for k in queue.EXTRAS}}
            refused[second] = dict(state="blocked")
            queue.check_completion(native, jobs, refused, True)
            for key, outcome in ((expert.loop.JOB, "refused"), (first, "failed"), (expert.SENSITIVITY, "timeout")):
                rejected(lambda: queue.check_completion(native, jobs, {**refused, key: dict(state=outcome)}, True))
        cfg = dict(tag=run.name, native_plan=plan["native_plan"], work=20000)
        failed = next(iter(expert.LOADERS))
        states[failed] = dict(state="failed", code=1)
        report, replacement = run / "repair-cpu.json", run / "replacement.json"
        save(replacement, dict(synthetic=True, build=digest("new"), execution_authorized=False))
        save(report, dict(synthetic=True, passed=True, replacement=sha(replacement)))
        require(read(report)["passed"] and read(report)["replacement"] == sha(replacement), "Bad repair fixture")
        request = dict(tag=run.name, native_plan=plan["native_plan"], failed_job=failed,
                       cpu_report_sha256=sha(report), replacement_sha256=sha(replacement), required_seconds=10000)
        save(run / queue.prefetch.REQUEST, dict(request, native_plan=digest("stale")))
        boundary = queue.later_work(decide, run, cfg, jobs)
        first_later = jobs[list(jobs)[27]]
        require(boundary(first_later, states, 0, cfg["work"], 90) == "ready", "Accepted stale repair")
        save(run / queue.prefetch.REQUEST, request)
        require(boundary(first_later, states, 10000, cfg["work"], 90) == "ready", "Accepted late repair")
        for name in expert.NAMES:
            require(boundary(jobs[name], states, 0, cfg["work"], 90) == "ready", "Early deferral")
        if seven_hour:
            require(boundary(jobs[second], states, 0, cfg["work"], 90) == "ready", "Interrupted prefill pair")
        require(boundary(first_later, states, 0, cfg["work"], 90) == "refused",
                "Failed to defer lower priority work")
        require(read(run / queue.prefetch.HANDOFF)["first_deferred"] == first_later["name"], "Wrong boundary")
        require(boundary(jobs[expert.SENSITIVITY], states, 0, cfg["work"], 90) == "refused", "Late repair leak")
        require(decide(jobs[failed], {}, 0, cfg["work"], 90) == "blocked", "Reused a pass after repair")
        rejected(lambda: native.check_completion(jobs, states, True))


def environment(run, job):
    with (patch.object(r.c, "protect", return_value={k: str(run / k) for k in ("home", "mini", "mtp")}),
          patch.object(r.c.dspark, "verify_draft", return_value=r.g.MTP)):
        env = r.c.environment(run, job)
    env["PATH"] = str(run / "bin")
    return env


def recorder(run):
    binary = run / "bin"
    for name in ("bash", "realpath", "dirname", "mkdir"):
        (binary / name).symlink_to("/usr/bin/" + name)
    (binary / "python3").symlink_to(sys.executable)
    docker = binary / "docker"
    docker.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "' + str(run / "args") + '"\n')
    docker.chmod(0o700)


def command(run, jobs, name):
    env = environment(run, jobs[name])
    with patch.dict(os.environ, env, clear=True):
        expert.execute(name)
    args = (run / "args").read_text().splitlines()
    require(args[0] == "run" and "--pull never --network none" in " ".join(args)
            and any("dst=/model,readonly" in t for t in args)
            and not any("dst=/mtp" in t for t in args), "Unexpected model mounts")
    mounts = [args[i+1] for i, a in enumerate(args) if a == "--mount"]
    require(len([s for s in mounts if not s.endswith(",readonly")]) == 1, "Extra writable mount")
    if name in expert.LOADERS:
        mode = expert.LOADERS[name]
        require(args[-4:] == ["--w13", mode, "--w2", mode], "Wrong loader")
    elif name == expert.loop.JOB:
        require(args[-8:] == ["-B", "-m", "scripts.loop_down_device", "--execute", "/control/site",
                              "/model", "/results/controller", "--admitted"]
                and all(any(f"dst=/{target},readonly" in t for t in mounts)
                        for target in ("workspace/cdna2", "workspace/scripts", "control")),
                "Wrong controller command or mounts")
    else:
        require(any("dst=/workspace/cdna2,readonly" in t for t in mounts), "Missing component fixtures")
        component = "scripts.mini_sensitivity_device" if name == expert.SENSITIVITY else "cdna2.verifier_device"
        require(component in args and any("dst=/workspace/scripts,readonly" in t for t in mounts)
                == (name == expert.SENSITIVITY), "Missing or mixed verifier component")
    rejected(lambda: environment(run, jobs[name]))


def engine(run, env, builds, cases, clients, index, variant, selected=None):
    capture = selected is None
    baseline = r.g.SITE
    table = selected["table"] if variant == "expert" else None
    site = verifier_stage.prepare(builds, variant, selected)
    root = Path(env["DECODE_RESULTS"]) / ("capture" if capture else f"{variant}-{index}")
    root.mkdir(parents=True)
    job = dict(variant=variant, index=index, clients=clients, repeats=3, capture=capture,
               fusion=False, baseline=baseline, build=site, table=table)
    save(root / "job.json", job)
    if index == 0:
        with patch.dict(os.environ, env, clear=True):
            expert.verifier_round.launch(builds / variant / "site", root,
                ["--verifier-study", "-m", "scripts.verifier_study", "--execute"], builds / "control")
        args = (run / "args").read_text().splitlines()
        require("--pull never --network none" in " ".join(args) and all(
            any(f"dst=/{target},readonly" in t for t in args)
            for target in ("model", "mtp", "control", "controls", "native-inputs.json", "opt/cdna2")
        ), "Changed application mounts")
    spec = dspark_fake.plan(root, "decode-graph", cases, clients, 3)
    spec.update(job=job, build=site, graph_only=True, cases_sha256=digest(cases), controls="synthetic")
    with (patch("socket.socket", side_effect=AssertionError("No network")),
          patch("subprocess.Popen", side_effect=AssertionError("No subprocess")),
          patch.object(serve, "serving", side_effect=AssertionError("No server"))):
        verifier_study.execute(root, spec, FixtureEngine(job))
        result = verifier_study.verify(root)
        rejected(lambda: expert.leg(root, site, clients, variant, index, table, capture))
    return result


def controller(run, jobs):
    loop = expert.loop
    site = expert.BASE / "site"
    require(fusion.verify(site, "control", site) == r.g.SITE, "Changed controller site")
    (run / "mini/config.json").touch()
    command(run, jobs, loop.JOB)
    cases = []
    for width, streams, rotate in loop.CASES:
        samples = {arm: [1.0, 2.0]*(loop.SAMPLES//2) for arm in loop.arms(width)}
        cases.append(dict(width=width, streams=streams, rotate=rotate, median_us=dict.fromkeys(samples, 1.5),
                          ratios=expert.loop_down_device.comparisons(samples)))
    receipt = dict(checks=len(cases), comparisons=cases, summary_sha256=digest(cases))
    require(r.exporter.scrub(receipt) == receipt, "Lost controller evidence")
    expert.check_loop_report(receipt)
    rejected(lambda: expert.check_loop_report(dict(receipt, comparisons=cases[:-1])))
    return len(cases)


def host_checks(run, jobs):
    """Exercise both supervised host commands on local, disposable data."""
    startup, pilot = expert.HOST
    state = {k: dict(state="pass", start=0, end=20, code=0, detail=dict(requests=72))
             for k in list(jobs)[:27]}
    save(run / "status.json", {**state, startup: dict(state="running")})
    results = run / "results"
    probe = "mini-tp1-cache0-reasoning"
    paths = [results / probe, results / native.ZERO / probe]
    paths.extend(results / job for job in ("trace-graph", "trace-eager", "trace-unsplit", "chunked"))
    for mode in ("eager", "decode-graph"):
        for i in (0, 1):
            path = results / f"mini-tp1-cache{i}-{mode}"
            save(path / "dispatch.json", dict(mode_requested=mode, prefix_cache=bool(i)))
            paths.append(path)
    for job in ("smoke", "eager", "graph"):
        for i in range(1 if job == "smoke" else 2):
            paths.extend(results / job / f"{arm}-{i}" for arm in ("none", "dspark"))
    paths.extend(run / "decode" / name / "capture/dspark-0" for name in expert.ROUTES)
    for name in expert.TRIALS:
        paths.extend(run / "decode" / name / f"{arm}-{i}/dspark-{i}" for arm, i in expert.ORDER)
    for path in paths:
        save(path / "startup.json", dict(seconds=2, private="discard"))
    env = environment(run, jobs[startup])
    require("INKLING2_MINI_CHECKPOINT" not in env, "Startup review received weights")
    with patch.dict(os.environ, env, clear=True):
        expert.execute(startup)
    detail = r.c.check(startup, results, set(), "")
    require(detail["starts"] == 30 and detail["startup_s"] == 60, "Lost server starts")
    save(paths[-1] / "startup.json", dict(seconds=3))
    rejected(lambda: r.c.check(startup, results, set(), ""))
    env = environment(run, jobs[pilot])
    weights = expert.weight_recheck
    path = Path(env["INKLING2_MINI_CHECKPOINT"]) / "fixture"
    path.write_bytes(b"synthetic" * 100)
    shard = dict(name=path.name, size=path.stat().st_size, sha256=sha(path))
    reference = weights.index(path, shard["size"], shard["sha256"])
    with (patch.dict(os.environ, env, clear=True), patch.object(weights, "locked_shard", return_value=shard),
          patch.object(weights, "INDEX_SHA", digest(vars(reference)))):
        expert.execute(pilot)
        detail = r.c.check(pilot, results, set(), "")
        require(len(detail["abba_s"]) == 4 and detail["index_sha256"] == weights.INDEX_SHA,
                "Lost host comparison")
    rejected(lambda: r.c.check(pilot, results, set(), ""))


def rehearse(inputs, output, focused, short_eager, seven_hour=False):
    plan, parents = queue.selection(r, native, inputs, focused, short_eager, seven_hour)
    jobs = queue.install(r, native, plan, parents)
    require(list(jobs)[19:27] == list(expert.NAMES) and len(jobs) == (35 if seven_hour else 27 if focused else 37)
            and plan["execution_authorized"] is False and "fast_screen" not in plan
            and not set(jobs).intersection(native.screen.JOBS), "Wrong experiment")
    cases = native.inputs(inputs, r.g.S / "configs/dspark-workloads.json")
    with TemporaryDirectory() as tmp:
        run = Path(tmp)
        rejected(lambda: r.c.protect(run))
        for name in ("results", "decode", "prefetch", "home", "mini", "mtp", "bin"):
            (run / name).mkdir()
        save(run / "results/status.json", {})
        shutil.copyfile(inputs, run / "inputs.private.json")
        if short_eager:
            check_short(run, jobs)
        admission(run, plan, jobs)
        recorder(run)
        if not focused:
            command(run, jobs, expert.SENSITIVITY)
            fixtures = []
            for width in (8, 16):
                for fmt in expert.FORMATS:
                    arms = expert.verifier.expert_arms(fmt == "nvfp4")
                    for key, ids in expert.mini_sensitivity.representative(width, fmt):
                        fixtures.append(dict(**expert.verifier.histogram(ids), format=fmt, pattern=key,
                                             samples_ms={k: [1.0]*15 for k in arms}, median_ms=dict.fromkeys(arms, 1.0)))
            matrix = expert.mini_sensitivity.sensitivity(fixtures)
            require(len(matrix) == 6 and r.exporter.scrub(matrix) == matrix, "Lost sensitivity data")
            receipt = dict(shape_wins=[[0, 32, 2304, 16, 1, True, 10, 15, True]])
            require(r.exporter.scrub(receipt) == receipt, "Lost projection counts")
            rejected(lambda: expert.mini_sensitivity.sensitivity(fixtures[:-1]))
        for mode in ("control", *expert.LOADERS.values()):
            expert.loader.source(expert.BASE / "site", mode)
        for name in (*expert.LOADERS, expert.VERIFY):
            command(run, jobs, name)
        loop_cases = controller(run, jobs)
        builds = run / "builds"
        shutil.copytree(expert.BASE, builds / "control")
        captures = [engine(run, environment(run, jobs[name]), builds, cases, n, 0, "control")
                    for name, n in expert.ROUTES.items()]
        for result in captures:
            summary = expert.capture_summary(result)
            require(r.exporter.scrub(summary) == summary, "Route export loss")
        verifier_rehearse.component_fixtures(run)
        matrix = rows(run / "expert/components.jsonl")
        winners, _ = verifier_select.experts(matrix, [c["routes"] for c in captures])
        require(len(winners) == 4, "Incomplete synthetic selection")
        # A losing matrix must never create an engine or report a rate.
        for name, n in expert.TRIALS.items():
            dest = run / ("loser-" + name)
            dest.mkdir()
            with patch.object(expert, "choose", return_value=({"table": {"expert": {}, "linear": {}}}, {})):
                empty = expert.application(dest, r.g.SITE, n, run=True)
                require(empty["requests"] == 0 and "decode_tps" not in empty
                        and empty == expert.application(dest, r.g.SITE, n), "Unexpected unselected timing")
        counts = {}
        for name, n in expert.TRIALS.items():
            enabled = {k: v for k, v in winners.items() if n == 2 or k.startswith("8/")}
            selected = dict(source="synthetic", build="synthetic", table=dict(expert=enabled, linear={}))
            parent = run / f"builds-{n}"
            shutil.copytree(expert.BASE, parent / "control")
            verifier_stage.prepare(parent, "expert", selected, create=True)
            env = environment(run, jobs[name])
            legs = [engine(run, env, parent, cases, n, i, label, selected) for label, i in expert.ORDER]
            comparison = verifier_study.compare(legs)
            require(comparison["requests"] == 72 and comparison["reference"] == captures[n-1]["reference"]
                    and all(a == b for a, b in (p["counters"] for p in comparison["pairs"])),
                    "Synthetic reference, counts or parity mismatch")
            counts[name] = comparison["requests"]
            rejected(lambda: verifier_study.compare(legs[::-1]))
            marker = Path(env["DECODE_RESULTS"]) / "expert-0/dspark-0/verifier-dispatch.json"
            save(marker, dict(read(marker), keys=[]))
            rejected(lambda: verifier_study.verify(marker.parents[1]))
        if not focused:
            for name in queue.prefetch.COMPONENTS if seven_hour else queue.prefetch.PREFETCH:
                require("PREFETCH_RESULTS" in environment(run, jobs[name]), "Lost prefetch wrapper")
            for name in queue.ROTATIONS:
                require("INKLING2_MINI_CHECKPOINT" not in environment(run, jobs[name]), "Unexpected model")
        if seven_hour:
            host_checks(run, jobs)
        states = {name: dict(state="refused", requires=job["needs"]) for name, job in jobs.items()}
        save(run / "results/status.json", states)
        archive = run / "receipt.zip"
        r.exporter.pack(run / "results", archive)
        r.exporter.verify(archive)
        with ZipFile(archive) as z:
            result = queue.report(plan, json.loads(z.read("status.json")))
            require(set(result["job_states"]) == set(jobs) and not result["measurements"], "Export mismatch")
    save(output, dict(execution_authorized=False, hardware_evidence=False, rehearsal="passed",
                      native_plan=plan["native_plan"], supervised_jobs=len(jobs), synthetic_pairs=counts, no_survivor_requests=0,
                      synthetic=True, repair_boundary=expert.NAMES[-1] if not focused else None,
                      docker="recorder", focused=focused, short_eager=short_eager, controller_cases=loop_cases,
                      host_checks=seven_hour))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--focused", action="store_true")
    cli.add_argument("--seven-hour", action="store_true")
    cli.add_argument("--short-eager", action="store_true")
    cli.add_argument("--reserve64-zero", action="store_true", required=True)
    args = cli.parse_args()
    rehearse(args.inputs, args.output, args.focused, args.short_eager, args.seven_hour)
