"""Rehearse a verified native inventory on Linux. Never call the live queue or Docker."""

import argparse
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
from cdna2 import serve
from cdna2.io import digest, read, rows, save, sha
from cdna2.runtime import runtime
from scripts import dspark_fake as fake, dspark_pair as pair, intuit_study, mini_screen as screen
from scripts.dspark_pair import require
from scripts.mi210 import decode_profile, fake_decode


def refused(fn):
    try:
        fn()
    except (FileNotFoundError, KeyError, ValueError):
        return
    raise AssertionError("Unexpected acceptance")


def launcher(run, job):
    # Supply only the tools the launcher needs, with a recorder in place
    # of Docker. No real container runtime is reachable through this PATH.
    binary = run / "bin"
    profiling = "decode_profile" in job
    screening = "screen" in job or "routes" in job
    intuit = "intuit" in job
    rotation = "rotation" in job
    paths = {key: str(run / key) for key in ("home", "mini", "mtp")}
    if intuit:
        paths["intuit_mtp"] = str(run / "intuit")
    paths["evidence_cap"] = 8 * 2**30
    with (patch.object(r.c, "protect", return_value=paths),
          patch.object(r.c.dspark, "verify_draft", side_effect=lambda path, variant="original":
                       intuit_study.locks()[variant])):
        env = r.c.environment(run, job)
    env["PATH"] = str(binary)
    cmd = job["argv"]
    if job["name"] == native.ZERO:
        require(native.ZERO not in r.c.DRAFT and "INKLING2_DSPARK_CHECKPOINT" not in env,
                "Unexpected draft for zero comparison")
        args = subprocess.run(cmd, cwd=r.g.S, env=env, check=True, capture_output=True, text=True).stdout.splitlines()
        results = run / "results" / native.ZERO
        mounts = {args[i+1] for i, arg in enumerate(args) if arg == "--mount"}
        require(args[:2] == [r.g.SITE, "run"] and "--pull never --network none" in " ".join(args)
                and args[-3:] == [runtime()["stock_image"], "tests/inkling_helpers/mini_probe.py", "--thinking-budgets"]
                and "CDNA2_MINI_RESPONSE_POLICY=reserve64-zero" in args
                and f"type=bind,src={results},dst=/results" in mounts
                and f"type=bind,src={run}/mini,dst=/model,readonly" in mounts
                and not any("dst=/mtp" in m or f"src={run}/results," in m for m in mounts),
                "Zero comparison launch drift")
        with patch.object(r.c, "protect", return_value=paths):
            refused(lambda: r.c.environment(run, job))  # Do not reuse a result directory.
        return
    flag = ("-m" if rotation else "--mini-screen" if screening else "--intuit-study" if intuit
            else "--decode-profile" if profiling else "--native-study")
    require(cmd[:3] == ["bash", "scripts/rocm-python.sh", flag], "unexpected launcher")
    if screening:
        rejected = subprocess.run(cmd, cwd=r.g.S, env=dict(env, INKLING2_INTUIT_CHECKPOINT=str(run / "mtp")),
                                  capture_output=True, text=True)
        require(rejected.returncode != 0 and rejected.stdout.splitlines() == [r.g.SITE],
                "Unexpected second draft accepted")
    if intuit or screening:
        for bad in (cmd + ["--extra"], cmd[:-2] + ["intuit-r0-c0", "--execute"]):
            rejected = subprocess.run(bad, cwd=r.g.S, env=env, capture_output=True, text=True)
            require(rejected.returncode != 0 and rejected.stdout.splitlines() == [r.g.SITE],
                    "Unsafe comparison invocation accepted")
    elif not profiling and not rotation:
        spec = job["native"]
        graph_only = spec.get("graph_only", False)
        require(("--graph-only" in cmd) is graph_only and (not graph_only or spec["mode"] == "decode-graph"),
                "wrong native launcher mode")
        if spec["repeats"] == 3 and spec["concurrency"] == 1:
            # A wrong output or mixing the two plans must fail before Docker.
            toggle = [arg for arg in cmd if arg != "--graph-only"] if graph_only else [
                *cmd[:-2], "--graph-only", *cmd[-2:]]
            for bad in ([*cmd[:-1], "/native/wrong"], toggle):
                rejected = subprocess.run(bad, cwd=r.g.S, env=env, capture_output=True, text=True)
                require(rejected.returncode != 0 and rejected.stdout.splitlines() == [r.g.SITE],
                        "unsafe native invocation accepted")
    command = subprocess.run(cmd, cwd=r.g.S, env=env, check=True, capture_output=True, text=True)
    args = command.stdout.splitlines()
    tail = cmd[2:] if rotation else cmd[3:]
    pythonpath = "/workspace:/opt/cdna2" if rotation else "/workspace:/workspace/tests:/opt/cdna2"
    require(args[:2] == [r.g.SITE, "run"] and args[-len(tail)-1:] == [runtime()["stock_image"], *tail]
            and "--pull never --network none" in " ".join(args)
            and "PYTHONPATH=" + pythonpath in args
            and "ROCR_VISIBLE_DEVICES=0" in args and "VLLM_PLUGINS=cdna2" in args, "launcher drift")
    results = run / "results"
    mounts = {args[i+1] for i, arg in enumerate(args) if arg == "--mount"}
    if rotation:
        require([m for m in mounts if not m.endswith(",readonly")] ==
                [f"type=bind,src={results / job['name']},dst=/results"] and
                not any("dst=" + d in m for m in mounts for d in ("/model", "/mtp", "/intuit", "/native")),
                "Rotation isolation")
        return
    if screening:
        manifest = "configs/dspark-workloads.json"
        require(f"type=bind,src={r.g.S / manifest},dst=/workspace/{manifest},readonly" in mounts,
                "Missing screen manifest")
    if profiling:
        draft = job["decode_profile"]["method"] == "dspark"
        require(f"type=bind,src={results / job['name']},dst=/capture" in mounts
                and f"type=bind,src={run}/mini,dst=/model,readonly" in mounts
                and (f"type=bind,src={run}/mtp,dst=/mtp,readonly" in mounts) is draft
                and not any("dst=" + d in m for m in mounts for d in ("/results", "/native", "/kernel-cache")),
                "profile isolation")
        return
    folder = results / (job["name"] if intuit or screening else spec["folder"])
    for path, dest in ((run / "inputs.private.json", "/native-inputs.json"), (results, "/results"),
                       (run / "mini", "/model"), (run / "mtp", "/mtp"), (r.g.S / "scripts", "/workspace/scripts")):
        require(f"type=bind,src={path},dst={dest},readonly" in mounts, "missing read-only mount")
    require(f"type=bind,src={folder},dst=/native" in mounts, "wrong output")
    if intuit or screening:
        require((f"type=bind,src={run}/intuit,dst=/intuit,readonly" in mounts) is intuit
                and (intuit or not any("dst=/intuit" in m for m in mounts))
                and [m for m in mounts if not m.endswith(",readonly")] == [f"type=bind,src={folder},dst=/native"],
                "Wrong draft or writable mount")
        return
    siblings = {m for m in mounts if "dst=/native/eager" in m}
    if spec["mode"] == "decode-graph" and not graph_only:
        require(siblings == {f"type=bind,src={folder}/eager,dst=/native/eager,readonly"}, "unprotected eager")
    else:
        require(not siblings and not any(folder.iterdir()), "unexpected native sibling or stale result")


def profile_capture(base, name, method, state, plan, output):
    root = base / name
    trial = fake_decode.simulate(root, method)
    engine = root / "engine"
    reference = rows(engine / "requests.jsonl")[0]
    report = decode_profile.analyse(engine, trial, reference)
    refused(lambda: r.c.check(name, base, set(), ""))
    result = root / "result.json"
    save(result, dict(report, source="synthetic"))
    detail = dict(method=method, report_sha256=sha(result), native_plan=plan["native_plan"])
    state[name] = dict(state="pass", code=0, detail=detail)
    save(base / "status.json", {k: v for k, v in state.items() if k in r.exporter.NATIVE or k in native.PROFILES})
    dest = output / (name + ".zip")
    receipt = r.exporter.pack(base, dest)
    require(receipt == r.exporter.verify(dest), "profile export verification")
    with ZipFile(dest) as z:
        require(json.loads(z.read(name + "/result.json")) == read(result)
                and not any("engine/" in n or ".pt.trace" in n for n in z.namelist()), "profile redaction")
    print(name, report["target_replays"], "synthetic target replays", flush=True)
    return receipt


class FasterWidth(fake.Fake):
    """Exercise promotion deterministically with synthetic timing only."""
    def batch(self, items):
        batch = super().batch(items)
        if self.out.parent.name == "trim4":
            for row in batch:
                for field in ("first", "last", "end"):
                    row[field] *= 0.9
        return batch


def simulate_screen(plan, base, name, cases, reports, state):
    root = base / name / "comparison"
    winner = None if name == screen.SCREEN else reports[screen.SCREEN]["selected"]
    with (patch("subprocess.Popen", side_effect=AssertionError("No subprocess")),
          patch("socket.socket", side_effect=AssertionError("No network")),
          patch.object(serve, "serving", side_effect=AssertionError("No server"))):
        report = screen.simulate(root, cases, name, winner, FasterWidth())
        require(report == screen.measure(root, read(root / "plan.json")), "Screen replay changed")
        refused(lambda: r.c.check(name, base, set(), ""))
    reports[name] = screen.public(report)
    require(report["selected"] == "trim4", "Did not advance the fastest synthetic arm")
    detail = dict(report_sha256=sha(root / "result.json"), summary_sha256=digest(reports[name]),
                  starts=report["starts"], answers_sha256=report["answers_sha256"], native_plan=plan["native_plan"])
    state[name] = dict(state="pass", code=0, detail=detail)
    print(name, len(report["starts"]), "synthetic starts", flush=True)


def finish_screen(plan, base, output, state, reports):
    full = plan["fast_screen"]["validate_best"]
    # Exercise the export path without creating fixed control receipts.
    save(base / "status.json", {k: v for k, v in state.items()
                                if k in reports or k in native.PROFILES or k in screen.ROUTES})
    dest = output / "synthetic.zip"
    receipt = r.exporter.pack(base, dest)
    require(receipt == r.exporter.verify(dest), "Screen export changed")
    with ZipFile(dest) as archive:
        data = {name: json.loads(archive.read(name + "/result.json")) for name in reports}
        status = json.loads(archive.read("status.json"))
        for name in screen.ROUTES if full else ():
            require(status[name] == state[name], "Missing route counters")
        require(data == reports and not any("comparison/" in p for p in archive.namelist())
                and not any(key in json.dumps(data) for key in ("token_ids", "input_ids", "private", "legs")),
                "Screen export exposed private data")
    refused(lambda: screen.combine(data, status, full))
    combined = screen.combine(data, status, full, source="synthetic")
    with (base / screen.SCREEN / "comparison/result.json").open("ab") as f:
        f.write(b" ")
    refused(lambda: r.exporter.pack(base, output / "tampered.zip"))
    save(output / "simulation.json", dict(hardware_evidence=False, execution_authorized=False,
         native_plan=plan["native_plan"], jobs=len(state), starts=combined["starts"], selected=combined["selected"],
         route_captures=sum(k in state for k in screen.ROUTES),
         paired_requests=sum(row.get("paired_requests", 0) for row in reports.values()), export=receipt))


def simulate(plan, path, run, output):
    cases = native.inputs(path, r.g.S / "configs/dspark-workloads.json")
    shutil.copyfile(path, run / "inputs.private.json")
    for key in ("bin", "results", "cache", "mini", "mtp", "home", "intuit"):
        (run / key).mkdir()
    binary = run / "bin"
    for tool in ("bash", "realpath", "dirname", "mkdir"):
        (binary / tool).symlink_to("/usr/bin/" + tool)
    (binary / "python3").symlink_to(sys.executable)
    recorder = binary / "docker"
    recorder.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    recorder.chmod(0o700)
    refused(lambda: r.c.protect(run))
    jobs = native.install(r, plan)
    fixed = r.profile(**r.PROOF)
    graph_only = plan.get("graph_only", False)
    intuit = "intuit" in plan
    total = 4 if graph_only else 8
    fast = plan.get("fast_screen")
    screening = {}
    require(not plan["execution_authorized"], "Unexpected execution permission")
    ordinary = {k: v for k, v in jobs.items() if k != native.ZERO}
    if plan.get("reserve64_zero"):
        require(list(native.with_zero(ordinary).values()) == list(jobs.values())
                and not any(native.ZERO in j["needs"] for j in ordinary.values()), "Zero job changed gates")
    if fast:
        full = fast["validate_best"]
        require(len(ordinary) == (32 if full else 10) and "intuit" not in json.dumps(plan).lower()
                and all(jobs[k] == fixed[k] for k in (fixed if full else screen.EARLY)), "Changed screen gates")
    else:
        require(len(ordinary) == 18 + total + (0 if intuit else 2)
                and list(ordinary.values())[:18] == list(fixed.values()), "fixed controls changed")
    state, details, receipts, profiles = {}, [], {}, {}
    requests = 0
    base = run / "results"
    for name, job in jobs.items():
        require(r.c.disposition(job, state, 0, job["seconds"] + 91, 90) == "ready"
                and r.c.disposition(job, state, 0, job["seconds"] + 90, 90) == "refused", "deadline")
        for dep in job["needs"]:
            require(r.c.disposition(job, dict(state, **{dep: {"state": "failed"}}), 0, 99000, 90) == "blocked",
                    "dependency bypass")
        # Fixed gates are tested separately by rehearse.py. These placeholders
        # are only for disposition. Do not construct device admission receipts.
        if name in fixed:
            state[name] = dict(state="pass")
            continue
        launcher(run, job)
        if name == native.ZERO:
            refused(lambda: r.c.check(name, base, set(), ""))
            state[name] = dict(state="failed")  # Missing evidence cannot block independent benchmarks.
            continue
        if name in screen.JOBS:
            simulate_screen(plan, base, name, cases, screening, state)
            continue
        if name in screen.ROUTES:
            from scripts.verifier_rehearse import leg
            n = screen.ROUTES[name]
            root = base / name / "comparison"
            reference = read(base / f"mini-final-r3-c{n}/comparison/result.json")["reference_sha256"]
            with (patch("subprocess.Popen", side_effect=AssertionError("No subprocess")),
                  patch("socket.socket", side_effect=AssertionError("No network")),
                  patch.object(serve, "serving", side_effect=AssertionError("No server"))):
                local = leg(root, cases, n, "control", 0, capture=True, repeats=3)
                refused(lambda: r.c.check(name, base, set(), ""))
                refused(lambda: screen.route_summary(local, n, "wrong"))
            detail = screen.route_summary(local, n, reference)
            state[name] = dict(state="pass", code=0, detail=detail)
            print(name, "synthetic live calls", detail["route_calls"], flush=True)
            continue
        if name in native.ROTATIONS:
            refused(lambda: r.c.check(name, base, set(), ""))
            state[name] = dict(state="refused")
            continue
        if intuit:
            repeats, clients = intuit_study.JOBS[name]
            root = base / name / "comparison"
            with (patch("subprocess.Popen", side_effect=AssertionError("No subprocess")),
                  patch("socket.socket", side_effect=AssertionError("No network")),
                  patch.object(serve, "serving", side_effect=AssertionError("No server"))):
                local = intuit_study.rehearse(root, cases, clients, repeats)
                refused(lambda: r.c.check(name, base, set(), ""))
            summary = intuit_study.public(name, local)
            detail = dict(report_sha256=sha(root / "result.json"), summary_sha256=digest(summary),
                          starts=local["starts"], pairs=len(local["pairs"]), native_plan=plan["native_plan"])
            details.append(detail)
            state[name] = dict(state="pass", code=0, detail=detail)
            save(base / "status.json", {k: v for k, v in state.items() if k not in fixed})
            dest = output / (name + ".zip")
            receipts[name] = r.exporter.pack(base, dest)
            with ZipFile(dest) as z:
                data = z.read(name + "/result.json")
                require(json.loads(data) == summary and not any(k in data for k in
                        (b"token_ids", b"input_ids", b"evidence", b"private", b"draft_proofs"))
                        and not any("comparison/" in p for p in z.namelist()), "Intuit export drift")
            requests += summary["summary"]["requests"]
            print(name, detail["pairs"], "synthetic paired batches", flush=True)
            continue
        if name in native.PROFILES:
            require(job["needs"] == list(fixed), "profile must be independent of other diagnostics")
            profiles[name] = profile_capture(base, name, native.PROFILES[name], state, plan, output)
            continue
        spec = job["native"]
        require(spec.get("graph_only", False) is graph_only, "native plan mode mismatch")
        folder = base / spec["folder"]
        root = folder / spec["mode"]
        trial = fake.plan(folder, spec["mode"], cases, spec["concurrency"], spec["repeats"])
        if graph_only:
            trial["graph_only"] = True
        with (patch("subprocess.Popen", side_effect=AssertionError("No subprocess")),
              patch("socket.socket", side_effect=AssertionError("No network")),
              patch.object(serve, "serving", side_effect=AssertionError("No server"))):
            local = pair.run(root, trial, fake.Fake())
            expected_eager = (digest(read(folder / "eager/result.json"))
                              if spec["mode"] == "decode-graph" and not graph_only else None)
            require(local.get("graph_only", False) is graph_only and local["eager_sha256"] == expected_eager,
                    "wrong native report binding")
            refused(lambda: pair.verify(root, graph_only=not graph_only))
            refused(lambda: r.c.check(name, base, set(), ""))
            detail = native.check_study(root, spec, details)
        details.append(detail)
        state[name] = dict(state="pass", code=0, detail=dict(detail, native_plan=plan["native_plan"]))
        save(base / "status.json", {k: v for k, v in state.items() if k not in fixed})
        dest = output / (name + ".zip")
        receipts[name] = r.exporter.pack(base, dest)
        require(r.exporter.verify(dest) == receipts[name], "export verification")
        with ZipFile(dest) as z:
            reports = {n for n in z.namelist() if n.endswith("/result.json")}
            require(json.loads(z.read("status.json"))[name]["detail"]["native_plan"] == plan["native_plan"]
                    and reports == {k + "/result.json" for k in receipts}
                    and not json.loads(z.read("index.json"))["malformed_or_large"], "export coverage")
            data = z.read(name + "/result.json")
            report = json.loads(data)
            require(report["source"] == "synthetic" and len(report["pairs"]) == detail["pairs"]
                    and report.get("graph_only", False) is graph_only and report["eager_sha256"] == expected_eager
                    and not any(k in data for k in (b"token_ids", b"input_ids", b"emitted_sha256", b'"evidence"')),
                    "redaction")
            requests += sum(len(row["lengths"]) for row in report["pairs"])
        print(name, detail["pairs"], "synthetic paired batches", flush=True)
    if fast:
        return finish_screen(plan, base, output, state, screening)
    batches = sum(v["pairs"] for v in details)
    starts = len({s for v in details for s in v["starts"]})
    require(len(receipts) == total and len(profiles) == (0 if intuit else 2) and starts == (5 if intuit else 4)*total
            and batches == (288 if graph_only else 576) and requests == (384 if graph_only else 768),
            "incomplete matrix")
    if intuit:
        with ZipFile(dest) as z:
            reports = {k: json.loads(z.read(k + "/result.json")) for k in intuit_study.JOBS}
        refused(lambda: intuit_study.combined(reports))
        pooled = intuit_study.combined(reports, source="synthetic")
        require([x["requests"] for x in pooled["by_clients"].values()] == [192, 192], "Incomplete pooling")
    with (root / "result.json").open("ab") as stream:
        stream.write(b" ")
    refused(lambda: r.exporter.pack(base, output / "tampered.zip"))
    save(output / "simulation.json", dict(hardware_evidence=False, execution_authorized=False,
                                         native_plan=plan["native_plan"], inputs_sha256=sha(path),
                                         fixed_jobs=len(fixed), native_jobs=len(details), paired_batches=batches,
                                         paired_requests=requests, native_starts=starts, graph_only=graph_only,
                                         exports=receipts, profile_exports=profiles))


def main(path, output, *, graph_only=False, intuit=False, **options):
    require(not output.resolve().is_relative_to(r.g.S), "write outside the extraction")
    plan = native.selection(r, path, graph_only=graph_only, intuit=intuit, **options)
    require(plan.get("graph_only", False) is graph_only, "wrong rehearsal plan")
    require(plan["native_plan"] == digest({k: v for k, v in plan.items() if k != "native_plan"}), "plan digest")
    output.mkdir()
    with TemporaryDirectory() as tmp:
        simulate(plan, path, Path(tmp).resolve(), output)
    print("Offline native rehearsal passed. No hardware evidence or execution authority.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("inputs", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--graph-only", action="store_true", help="Skip eager only for the native workload jobs")
    cli.add_argument("--intuit", action="store_true")
    native.screen_flags(cli)
    args = cli.parse_args()
    main(args.inputs, args.output, graph_only=args.graph_only, intuit=args.intuit, **native.screen_options(cli, args))
