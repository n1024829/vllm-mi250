"""Bounded MI210 follow-up. Plan offline from the verified extraction.

The supervisor retains its original protection, watchdog, time and byte
limits. The plan identifies the private inputs by hash and grants no execution authority.
"""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path
import runpy
import sys
from zipfile import ZipFile

from cdna2.io import digest, read, rows, sha
from scripts import dspark_device as device, dspark_pair as pair, intuit_study, mini_screen as screen
from scripts.dspark_pair import require

PROFILES = {"profile-ordinary": "none", "profile-dspark": "dspark"}
ROTATIONS = {f"rotate-{n}": n for n in (8, 5, 16, 10, 1)}
OPTIONAL = {*PROFILES, *screen.ROUTES, *ROTATIONS}
SESSION_SECONDS = 8 * 3600
RESERVE_SECONDS = 75 * 60
ZERO = "reasoning-zero"


def inputs(path, manifest):
    require(path.is_file() and not path.is_symlink() and sha(path) == pair.INPUT_SHA,
            "Expected the locked private DSpark inputs")
    cases = read(path)
    require(digest(cases) == pair.CASES_SHA and len(cases) == 12
            and {v["manifest_sha256"] for v in cases.values()} == {sha(manifest)}
            and sum(v["held_out"] for v in cases.values()) == 2, "Changed native workload manifest")
    return cases


def screen_profile(fixed, validate_best):
    # Use exactly the full plan's jobs, including their original dependencies.
    early = {k: fixed[k] for k in screen.EARLY}
    jobs = {}
    for k, job in early.items():
        require(set(job["needs"]) <= jobs.keys(), "Missing early prerequisite")
        jobs[k] = job

    def add(name):
        repeats, clients = screen.JOBS[name]
        # The last C2 job previously took 33 minutes for four starts. Allow
        # 60 for five so a modest earlier delay does not lose confirmation.
        limit = {screen.SCREEN: 65, "mini-final-r5-c2": 60}.get(name, 65 if repeats == 3 else 75)
        jobs[name] = dict(name=name, profile="mini-parity", needs=list(jobs), seconds=limit*60,
                          argv=["bash", "scripts/rocm-python.sh", "--mini-screen", "-m",
                                "scripts.mini_screen", "--job", name, "--execute"],
                          screen=dict(repeats=repeats, concurrency=clients))

    add(screen.SCREEN)
    if validate_best:
        jobs.update(fixed)  # Existing keys retain their order. No gate is skipped or rerun.
        for name in screen.FINALS:
            add(name)
        full = profile(fixed, graph_only=True)
        # Prioritise shared backend measurements. Each capture is independent.
        jobs["profile-dspark"] = dict(full["profile-dspark"], seconds=20*60)
        for name, n in screen.ROUTES.items():
            jobs[name] = dict(name=name, profile="mini-parity", seconds=20*60,
                              needs=[*fixed, screen.SCREEN, f"mini-final-r3-c{n}"],
                              argv=["bash", "scripts/rocm-python.sh", "--mini-screen", "-m",
                                    "scripts.mini_screen", "--job", name, "--execute"], routes=n)
        jobs["profile-ordinary"] = dict(full["profile-ordinary"], seconds=20*60)
        for name, tokens in ROTATIONS.items():
            jobs[name] = dict(name=name, profile="mini-parity", needs=list(early), seconds=15*60,
                              argv=["bash", "scripts/rocm-python.sh", "-m", "cdna2.linear_rotation",
                                    "--tokens", str(tokens), "--output", "/results"], rotation=tokens)
    return jobs


def profile(fixed, *, graph_only=False, intuit=False, fast_screen=False, validate_best=False):
    require(type(graph_only) is bool, "Invalid workload selection")
    require(len(fixed) == len(device.PREREQUISITES) and set(fixed) == set(device.PREREQUISITES)
            and list(fixed)[-3:] == ["smoke", "eager", "graph"]
            and all(fixed[k]["argv"][-1] == "--proof-v2" for k in ("smoke", "eager", "graph")),
            "Expected the complete fixed proof-v2 plan")
    require(not validate_best or fast_screen, "Finalist validation requires --fast-screen")
    if fast_screen:
        require(graph_only and not intuit, "Fast screening is a separate graph-only plan")
        return screen_profile(fixed, validate_best)
    jobs = dict(fixed)
    if intuit:
        require(graph_only, "Intuit comparisons require --graph-only")
        for name, (repeats, n) in intuit_study.JOBS.items():
            jobs[name] = dict(name=name, profile="mini-parity", needs=list(jobs),
                              seconds=3900 if repeats == 3 else 4500,
                              argv=["bash", "scripts/rocm-python.sh", "--intuit-study", "-m",
                                    "scripts.intuit_study", "--job", name, "--execute"],
                              intuit=dict(repeats=repeats, concurrency=n, starts=list(map(list, intuit_study.ORDER))))
        return jobs
    for repeats in (3, 5):
        for n in (1, 2):
            folder = f"native-r{repeats}-c{n}"
            for mode in (("decode-graph",) if graph_only else pair.MODES):
                eager = mode == "eager"
                name = folder + ("-eager" if eager else "-graph")
                args = ["bash", "scripts/rocm-python.sh", "--native-study",
                        "-m", "scripts.dspark_device", "--execute", "--inputs", "/native-inputs.json",
                        "--controls", "/results", "--repeats", str(repeats), "--concurrency", str(n),
                        "--mode", mode]
                spec = dict(folder=folder, mode=mode, concurrency=n, repeats=repeats,
                            measured_batches=12 * repeats // n)
                if graph_only:
                    args.append("--graph-only")
                    spec["graph_only"] = True
                args.extend(["--output", "/native/" + mode])
                # The first native job requires every fixed gate. Each
                # subsequent job also requires every preceding native result.
                jobs[name] = dict(name=name, profile="mini-parity", argv=args, needs=list(jobs),
                                  seconds=({3: 5400, 5: 7200} if eager else {3: 3000, 5: 3600})[repeats],
                                  native=spec)
    # Keep instrumentation out of the timed matrix. A failed diagnostic
    # cannot veto the other arm. Both require the complete fixed comparison.
    for name, method in PROFILES.items():
        jobs[name] = dict(name=name, profile="mini-parity", needs=list(fixed), seconds=1800,
                          argv=["bash", "scripts/rocm-python.sh", "--decode-profile",
                                "-m", "scripts.mi210.decode_profile", "--execute", "--method", method],
                          decode_profile=dict(method=method, mode="decode-graph", concurrency=1,
                                              input_tokens=1024, output_tokens=128, block=4))
    return jobs


def with_zero(jobs):
    """Insert a serial comparison without making it a dependency of any fixed or timed job."""
    baseline = jobs["reasoning"]
    argv = ["bash", "scripts/rocm-python.sh", "--mini-response-policy", "reserve64",
            "tests/inkling_helpers/mini_probe.py", "--thinking-budgets"]
    if baseline["argv"] == [*argv, "--decode-graph"]:
        argv.append("--decode-graph")
    require(ZERO not in jobs and baseline["argv"] == argv and baseline["profile"] == "mini-parity",
            "Zero comparison requires the unchanged reserve64 baseline")
    argv[3] = "reserve64-zero"
    result = {}
    for name, job in jobs.items():
        result[name] = job
        if name == "reasoning":
            result[ZERO] = dict(name=ZERO, profile="mini-parity", needs=[name], argv=argv,
                                seconds=baseline["seconds"])
    return result


def selection(r, path, *, graph_only=False, intuit=False, fast_screen=False, validate_best=False,
              reserve64_zero=False, short_eager=False):
    root = r.g.S
    with redirect_stdout(sys.stderr):
        runpy.run_path(str(root / "scripts/parity-handoff.py"))["verify"](root)
    manifest = root / "configs/dspark-workloads.json"
    inputs(path, manifest)
    require(type(short_eager) is bool and (not short_eager or (graph_only and reserve64_zero and not intuit)),
            "Short eager requires the bundled graph and zero-budget profile")
    settings = dict(r.PROOF, short_eager=True) if short_eager else r.PROOF
    fixed = r.profile(**settings)
    jobs = profile(fixed, graph_only=graph_only, intuit=intuit, fast_screen=fast_screen, validate_best=validate_best)
    if reserve64_zero:
        require(not intuit, "Zero comparison requires the bundled plan")
        jobs = with_zero(jobs)
    plan = dict(execution_authorized=False, fixed=settings, native_proof=3,
                site=r.g.SITE, base_plan=r.g.PLAN_SHA, reasoning_plan=digest(list(fixed.values())),
                inventory=sha(root / "SHA256SUMS"),
                manifest=sha(manifest), inputs_sha256=pair.INPUT_SHA, cases_sha256=pair.CASES_SHA,
                workloads=12, held_out=2, jobs=list(jobs.values()))
    if reserve64_zero:
        plan["reserve64_zero"] = True
    if graph_only:
        plan["graph_only"] = True
    if intuit:
        plan["intuit"] = intuit_study.locks()
    if fast_screen:
        plan["fast_screen"] = dict(locks=screen.locks(), validate_best=validate_best,
                                   session_seconds=SESSION_SECONDS, reserve_seconds=RESERVE_SECONDS,
                                   order=list(map(list, screen.SCREEN_ORDER)), rank_prompts=10,
                                   finalists={arm: list(map(list, screen.order(next(iter(screen.FINALS)), arm)))
                                              for arm in screen.ARMS})
    return dict(plan, native_plan=digest(plan))


def check_study(root, spec, previous):
    """Reconstruct raw pairs and compare each prompt across cohorts and repeat counts."""
    plan = read(root / "plan.json")
    require(all(plan[k] == spec[k] for k in ("mode", "concurrency", "repeats"))
            and root.name == spec["mode"] and root.parent.name == spec["folder"]
            and len(plan["cases"]) == 12, "Wrong native job")
    graph_only = spec.get("graph_only", False)
    require(plan.get("graph_only", False) is graph_only, "Wrong native comparison")
    report = pair.verify(root, graph_only=graph_only)
    require(len(report["pairs"]) == 2 * spec["measured_batches"]
            and len(report["draft_proofs"]) == 2
            and all(p["version"] == 3 and p["requests"] == 11 + 12 * spec["repeats"]
                    for p in report["draft_proofs"]), "Incomplete native study")
    # pair.verify has checked every engine, warmup, repeat and stop.
    answers = {}
    for batch in rows(root / "none-0/batches.jsonl"):
        for case, stream in zip(batch["cases"], batch["streams"], strict=True):
            answers[case] = digest([stream["output_token_ids"], stream["finish"]])
    require(answers.keys() == plan["cases"].keys(), "Missing workload")
    fingerprint = digest(answers)
    starts = {digest(s["start"]) for s in rows(root / "order.jsonl")}
    for detail in previous:
        require(detail.get("graph_only", False) is graph_only, "Changed native comparison")
        require(detail["answers_sha256"] == fingerprint, "Greedy output or finish changed across jobs")
        require(starts.isdisjoint(detail["starts"]), "Reused native engine")
    result = dict(answers_sha256=fingerprint, starts=sorted(starts), report_sha256=sha(root / "result.json"),
                  measured_batches=spec["measured_batches"], pairs=len(report["pairs"]),
                  concurrency=spec["concurrency"], mode=spec["mode"], repeats=spec["repeats"])
    if graph_only:
        result["graph_only"] = True
    return result


def check_device(job, base, site, mtp):
    spec = job["native"]
    root = base / spec["folder"] / spec["mode"]
    plan = read(root / "plan.json")
    require(plan["source"] == "device" and plan["build"] == site
            and (plan["checkpoint"], plan["mtp"]) == ("/model", "/mtp")
            and plan["controls"] == device.admission(base, site, mtp, require_v2=True),
            "Wrong native build, source or fixed receipts")
    status = read(base / "status.json")
    previous = []
    for name in job["needs"]:
        if name.startswith("native-"):
            folder, kind = name.rsplit("-", 1)
            prior = base / folder / ("eager" if kind == "eager" else "decode-graph")
            record = status[name]
            require(record["state"] == "pass" and record["code"] == 0
                    and sha(prior / "result.json") == record["detail"]["report_sha256"],
                    "Changed earlier native result")
            previous.append(record["detail"])
    return check_study(root, spec, previous)


def check_intuit(job, base, site, mtp):
    name = job["name"]
    root = base / name / "comparison"
    plan = read(root / "plan.json")
    require(plan["source"] == "device" and plan["build"] == site
            and plan["locks"]["original"] == mtp
            and (plan["repeats"], plan["concurrency"]) == intuit_study.JOBS[name]
            and plan["controls"] == device.admission(base, site, mtp, require_v2=True),
            "Wrong Intuit job, site or controls")
    report = intuit_study.verify(root)
    state = read(base / "status.json")
    for previous in job["needs"]:
        if previous in intuit_study.JOBS:
            earlier = state[previous]
            detail = earlier["detail"]
            require(earlier["state"] == "pass" and earlier["code"] == 0
                    and sha(base / previous / "comparison/result.json") == detail["report_sha256"]
                    and report["answers_sha256"] == detail["answers_sha256"]
                    and set(report["starts"]).isdisjoint(detail["starts"]), "Changed earlier Intuit comparison")
    return dict(report_sha256=sha(root / "result.json"), answers_sha256=report["answers_sha256"],
                starts=report["starts"], summary_sha256=digest(intuit_study.public(name, report)))


def check_screen(name, base, site, inputs):
    root = base / name / "comparison"
    plan = read(root / "plan.json")
    require(plan["source"] == "device" and plan["build"] == site and site != "synthetic",
            "Wrong screen site or origin")
    require(plan == screen.device_plan(base, name, site, inputs, plan["vllm"]), "Wrong screen plan or gates")
    if name in screen.ROUTES:
        report = screen.verifier_study.verify(root)
        detail = screen.route_summary(report, screen.ROUTES[name], plan["reference_sha256"])
        for earlier, row in read(base / "status.json").items():
            if earlier != name and row.get("state") == "pass":
                require(set(detail["starts"]).isdisjoint(row.get("detail", {}).get("starts", [])),
                        "Reused instrumented engine")
        return dict(detail, report_sha256=sha(root / "result.json"))
    report = screen.measure(root, plan)
    state = read(base / "status.json")
    for earlier in screen.JOBS:
        if earlier == name:
            break
        prior = screen.previous(base, earlier, state)
        require(prior["build"] == site and prior["selected"] == report["selected"]
                and prior["answers_sha256"] == report["answers_sha256"]
                and set(prior["starts"]).isdisjoint(report["starts"]), "Mixed screen results")
    return dict(report_sha256=sha(root / "result.json"), summary_sha256=digest(screen.public(report)),
                answers_sha256=report["answers_sha256"], starts=report["starts"])


def install(r, plan):
    c, g = r.c, r.g
    settings = r.PROOF
    if plan.get("fixed", {}).get("short_eager") is True:
        require(plan.get("graph_only") is True and plan.get("reserve64_zero") is True and "intuit" not in plan,
                "Unexpected short eager profile")
        settings = dict(r.PROOF, short_eager=True)
    require(plan.get("fixed", settings) == settings, "Wrong fixed profile")
    fixed = r.install(**settings)
    fast = plan.get("fast_screen")
    jobs = profile(fixed, graph_only=plan.get("graph_only", False), intuit="intuit" in plan,
                   fast_screen=fast is not None, validate_best=fast["validate_best"] if fast else False)
    if "reserve64_zero" in plan:
        require(plan["reserve64_zero"] is True and "intuit" not in plan, "Invalid zero comparison")
        jobs = with_zero(jobs)
    if fast:
        require(fast["locks"] == screen.locks() and fast["order"] == list(map(list, screen.SCREEN_ORDER)),
                "Changed screen locks or order")
    if "intuit" in plan:
        require(plan["intuit"] == intuit_study.locks(), "Changed Intuit lock")
    require(list(jobs.values()) == plan["jobs"], "Native jobs changed")
    names = tuple(k for k in jobs if k not in fixed)
    environment, check = c.environment, c.check

    def prepare(run, job):
        env = environment(run, job)
        if job["name"] == ZERO:
            # The existing guest probe uses a fixed path relative to /results.
            # Only mount a fresh output tree, never the baseline or a draft.
            output = run / "results" / ZERO
            require(not output.exists() and not output.is_symlink()
                    and "INKLING2_DSPARK_CHECKPOINT" not in env, "Unexpected zero comparison state")
            env["CDNA2_RESULTS"] = str(output)
        if "decode_profile" in job:
            # Reserve room for one raw trace plus the usual evidence margin.
            require(c.evidence_bytes(run) + 768 * 2**20 < c.protect(run)["evidence_cap"],
                    "Insufficient profiling headroom")
        if "rotation" in job:
            output = run / "results" / job["name"]
            require(not output.exists() and not output.is_symlink(), "Stale rotation directory")
            env.pop("INKLING2_MINI_CHECKPOINT", None)
            env.pop("CDNA2_KERNEL_CACHE", None)
            env["CDNA2_RESULTS"] = str(output)
        if "native" in job or "intuit" in job or "screen" in job or "routes" in job:
            path = run / "inputs.private.json"
            inputs(path, g.S / "configs/dspark-workloads.json")
            env["CDNA2_NATIVE_INPUTS"] = str(path)
        if "intuit" in job:
            from cdna2 import dspark
            folder = Path(c.protect(run)["intuit_mtp"]).resolve(strict=True)
            require(folder != Path(env["INKLING2_DSPARK_CHECKPOINT"])
                    and not folder.is_relative_to(Path(env["INKLING2_MINI_CHECKPOINT"]))
                    and dspark.verify_draft(folder, "intuit") == intuit_study.locks()["intuit"],
                    "Wrong Intuit checkpoint")
            env["INKLING2_INTUIT_CHECKPOINT"] = str(folder)
        return env

    def checked(name, base, newdirs, log):
        if name not in names:
            return check(name, base, newdirs, log)
        if name == ZERO:
            return dict(check(name, base, newdirs, log), native_plan=plan["native_plan"])
        require(not newdirs, "Unexpected native server directory")
        if name in screen.JOBS or name in screen.ROUTES:
            cases = inputs(base.parent / "inputs.private.json", g.S / "configs/dspark-workloads.json")
            detail = check_screen(name, base, g.SITE, cases)
        elif name in ROTATIONS:
            from scripts.mini_extensions import projections
            data = projections(base / name, ROTATIONS[name], g.SITE)
            detail = dict(count=len(data), changed=sum(row["changed"] for row in data),
                          rotated_ratio=[row["rotated_ratio"] for row in data],
                          report_sha256=sha(base / name / "complete.json"))
        elif name in intuit_study.JOBS:
            detail = check_intuit(jobs[name], base, g.SITE, g.MTP)
        elif name in PROFILES:
            from scripts.mi210.decode_profile import check_profile
            detail = check_profile(base, name, PROFILES[name], g.SITE, g.MTP)
        else:
            detail = check_device(jobs[name], base, g.SITE, g.MTP)
        return dict(detail, native_plan=plan["native_plan"])

    # The ordinary profiler must never receive an MTP mount.
    c.JOBS, c.DRAFT = jobs, (*c.DRAFT, *(n for n in names if n not in ("profile-ordinary", ZERO)
                                       and n not in ROTATIONS))
    c.environment, c.check = prepare, checked
    return jobs


def report_intuit(r, path):
    """Run inside the corresponding extraction after the supervised queue has finished."""
    receipt = r.exporter.verify(path)
    with ZipFile(path) as archive:
        state = json.loads(archive.read("status.json"))
        expected = profile(r.profile(**r.PROOF), graph_only=True, intuit=True)
        require(set(state) == set(expected) and all(s["state"] == "pass" and s["code"] == 0
                for s in state.values()), "Missing or failed comparison job")
        details = [state[name]["detail"] for name in intuit_study.JOBS]
        require(len({d["native_plan"] for d in details}) == len({d["answers_sha256"] for d in details}) == 1
                and len({s for d in details for s in d["starts"]}) == 20, "Mixed plans, starts or answers")
        reports = {name: json.loads(archive.read(name + "/result.json")) for name in intuit_study.JOBS}
    return dict(intuit_study.combined(reports), archive=receipt, native_plan=details[0]["native_plan"])


def check_window(cfg):
    require(0 < cfg["work"] - cfg["authorised_at"] <= SESSION_SECONDS - RESERVE_SECONDS,
            "Fast screening requires a maximum eight-hour window including shutdown")


def check_completion(jobs, state, fast):
    require(set(state) == set(jobs), "Incomplete queue")
    for name, record in state.items():
        if fast and name in OPTIONAL and record["state"] == "refused":
            continue
        require(record["state"] == "pass" and type(record.get("code")) is int and record["code"] == 0,
                "Failed, blocked or incomplete job " + name)


def report_screen(r, path, plan):
    """Match a redacted device export to this exact extraction and private input digest."""
    receipt = r.exporter.verify(path)
    jobs = [job["name"] for job in plan["jobs"]]
    with ZipFile(path) as archive:
        state = json.loads(archive.read("status.json"))
        require(set(jobs) == set(state), "Incomplete queue")
        for name in jobs:
            if name in OPTIONAL:
                require(state[name]["state"] in ("pass", "refused", "failed", "timeout", "blocked"),
                        "Unfinished optional job")
        required = [k for k in jobs if k not in OPTIONAL and k != ZERO]
        check_completion(required, {k: state[k] for k in required}, True)
        reports = {name: json.loads(archive.read(name + "/result.json"))
                   for name in jobs if name in screen.JOBS}
        for name in jobs:
            if name in device.PREREQUISITES or state[name]["state"] != "pass":
                continue
            require(state[name]["code"] == 0 and state[name]["detail"]["native_plan"] == plan["native_plan"],
                    "Mixed native plans")
            if name in PROFILES:
                data = json.loads(archive.read(name + "/result.json"))
                require(data["source"] == "device" and data["method"] == PROFILES[name]
                        and data["trace"]["synthetic"] is False, "Wrong profiling evidence")
    result = screen.combine(reports, state, plan["fast_screen"]["validate_best"])
    optional = {name: state[name]["state"] for name in jobs if name in OPTIONAL}
    routes = {k: state[k]["detail"] for k in screen.ROUTES if optional.get(k) == "pass"}
    if ZERO in jobs:
        require(state[ZERO]["state"] in ("pass", "failed", "timeout", "blocked", "refused"),
                "Unfinished zero comparison")
        result["reserve64_zero"] = state[ZERO]
    return dict(result, archive=receipt, native_plan=plan["native_plan"], optional=optional, routes=routes)


def screen_flags(parser):
    parser.add_argument("--reserve64-zero", action="store_true",
                        help="Compare a separate zero-budget server after the fixed reserve64 probe")
    parser.add_argument("--fast-screen", action="store_true",
                        help="Screen bundled DSpark with seven, trimmed four and direct four proposals")
    parser.add_argument("--validate-best", action="store_true",
                        help="Finish all fixed gates and freshly validate the winner at C1/C2, R3/R5")


def screen_options(parser, args):
    options = {}
    if getattr(args, "reserve64_zero", False):
        if args.intuit:
            parser.error("--reserve64-zero requires the bundled plan")
        options["reserve64_zero"] = True
    if args.validate_best and not args.fast_screen:
        parser.error("--validate-best requires --fast-screen")
    if args.fast_screen:
        if not args.graph_only or args.intuit:
            parser.error("--fast-screen requires --graph-only and excludes --intuit")
        options.update(fast_screen=True, validate_best=args.validate_best)
    return options


def main():
    import reasoning as r

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("plan", "watch", "queue", "intuit-report", "screen-report"))
    parser.add_argument("path", type=Path, help="Input file for plan, final.zip for reports, run directory otherwise")
    parser.add_argument("--inputs", type=Path, help="Locked inputs for screen-report only")
    screen_flags(parser)
    parser.add_argument("--graph-only", action="store_true",
                        help="Run only graph mode on the 12 workloads, retaining all fixed eager controls")
    parser.add_argument("--intuit", action="store_true",
                        help="Use graph-only paired original / Intuit jobs after the original fixed gates")
    args = parser.parse_args()
    extra = screen_options(parser, args)
    if args.action == "screen-report":
        if not args.inputs or not args.fast_screen:
            parser.error("screen-report requires --inputs and --fast-screen")
        plan = selection(r, args.inputs, graph_only=True, **extra)
        print(json.dumps(report_screen(r, args.path, plan), indent=2))
        return
    if args.inputs or (args.action == "intuit-report" and extra):
        parser.error("Wrong report options")
    if args.action == "intuit-report":
        print(json.dumps(report_intuit(r, args.path), indent=2))
        return
    if args.action == "plan":
        print(json.dumps(selection(r, args.path, graph_only=args.graph_only, intuit=args.intuit, **extra), indent=2))
        return
    run = args.path.resolve(strict=True)
    cfg = r.c.protect(run)
    if args.fast_screen:
        check_window(cfg)
    plan = selection(r, run / "inputs.private.json", graph_only=args.graph_only, intuit=args.intuit, **extra)
    require(cfg["native_plan"] == plan["native_plan"] and cfg["reasoning"] == plan["fixed"]
            and cfg["reasoning_plan"] == plan["reasoning_plan"], "Native plan drift")
    jobs = install(r, plan)
    if args.action == "watch":
        r.c.watch(run, cfg["work"], False)
    else:
        state = r.c.queue(run, cfg["work"])
        check_completion(jobs, state, args.fast_screen)


if __name__ == "__main__":
    main()
