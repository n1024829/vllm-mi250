"""Plan a separate bounded Mini run. The existing watchdog and supervisor own execution."""

import argparse
import json
from pathlib import Path
import re

from cdna2.io import digest, read, save, sha
from cdna2.runtime import verified_site
from scripts.dspark_pair import require
from scripts.mi210.prefetch_jobs import COMPONENTS, PREDICTION, ORDER, PAIRS, PAYLOAD, comparisons, verify_job

PREFETCH = (*COMPONENTS, *PREDICTION)
REQUEST = "repair-ready.json"
HANDOFF = "repair-deferred.json"


def repair_boundary(disposition, run, cfg, jobs, *, last_priority=PREFETCH[-1]):
    """Only decline unstarted repeat work. A repair needs a separate, freshly protected queue."""
    names = list(jobs)
    boundary = names.index(last_priority) + 1
    priority = set(names[:boundary])
    deferred = False

    def decide(job, state, now, deadline, margin):
        nonlocal deferred
        action = disposition(job, state, now, deadline, margin)
        name = job["name"]
        if action != "ready" or name in priority:
            return action
        if deferred:
            return "refused"
        # Finish a finalist matrix once it starts. Check again before the later diagnostics.
        if name.startswith("mini-final-") and name != "mini-final-r3-c1":
            return action
        path = run / REQUEST
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 4096:
                return action
            request = read(path)
            target = request["failed_job"]
            seconds = request["required_seconds"]
            if not (
                set(request) == {"tag", "native_plan", "failed_job", "required_seconds",
                                 "cpu_report_sha256", "replacement_sha256"}
                and request["tag"] == run.name == cfg["tag"]
                and request["native_plan"] == cfg["native_plan"]
                and deadline == cfg["work"]
                and target in priority
                and state.get(target, {}).get("state") in ("failed", "timeout")
                and re.fullmatch("[0-9a-f]{64}", request["cpu_report_sha256"])
                and re.fullmatch("[0-9a-f]{64}", request["replacement_sha256"])
                and type(seconds) is int
                and seconds > jobs[target]["seconds"] + margin
                and now + seconds < deadline
            ):
                return action
        except (KeyError, ValueError, TypeError, OSError, RecursionError):
            return action
        save(run / HANDOFF, dict(first_deferred=name, failed_job=target, time=now,
                                 request_sha256=digest(request)))
        deferred = True
        return "refused"

    return decide


def focused_prefix(native, fixed):
    """Use the same graph-first controls in both plans, with the zero probe beside its baseline."""
    early = {name: fixed[name] for name in native.screen.EARLY}
    return native.with_zero(early) | fixed


def schedule(fixed, jobs, prefix=None):
    """Run new shared backend work before repeating width selection and profiling."""
    original = fixed if prefix is None else prefix
    require(all(original.get(k) == v for k, v in fixed.items()), "Changed prerequisite")
    require(not set(PREFETCH).intersection(original), "Duplicate prefetch job")
    result = {k: v for k, v in original.items() if k in fixed}
    needs = [k for k in fixed if k != "reasoning-zero"]
    for name in PREFETCH:
        if name in COMPONENTS:
            width = COMPONENTS[name]
            spec = dict(tokens=width, ids=[j["id"] for j in comparisons(jobs, width)], pairs=PAIRS)
            seconds = 15 * 60
        else:
            spec = dict(clients=PREDICTION[name], repeats=3, proposals=7, order=[list(row) for row in ORDER])
            seconds = 55 * 60
        result[name] = dict(
            name=name,
            profile="mini-parity",
            seconds=seconds,
            needs=needs.copy(),
            argv=["python3", "-B", "-m", "scripts.mi210.prefetch_jobs", "--execute", name],
            prefetch=spec,
        )
        needs.append(name)
    # Keep the original screen, all four finals and the independent diagnostics intact.
    result.update((k, v) for k, v in original.items() if k not in fixed)
    seen = set()
    for name, job in result.items():
        require(set(job.get("needs", ())) <= seen, "Unscheduled prerequisite for " + name)
        seen.add(name)
    return result


def selection(r, native, path, focused=False, short_eager=False):
    from scripts.prefetch_payload.prefetch_bench import verify

    # Bind both the selected checks and their mode to this plan.
    original = native.selection(
        r, path, graph_only=True, reserve64_zero=True, fast_screen=not focused, validate_best=not focused,
        short_eager=short_eager,
    )
    fixed = native.with_zero(r.profile(**original["fixed"]))
    prefix = focused_prefix(native, fixed) if focused else {j["name"]: j for j in original["jobs"]}
    require(
        len(fixed) == 19 and len(prefix) == (19 if focused else 33) and list(prefix)[3] == native.ZERO,
        "Unexpected original plan",
    )
    jobs = schedule(fixed, verify(PAYLOAD)[0], prefix)
    candidate = r.g.S / "staging/predictive"
    require(read(candidate / "build.json")["predictive"]["parent"] == r.g.SITE, "Different predictive parent")
    plan = {k: v for k, v in original.items() if k not in ("jobs", "native_plan")}
    plan.update(
        jobs=list(jobs.values()),
        prediction_site=verified_site(candidate / "site"),
        component_plan=sha(PAYLOAD / "plan.json"),
        session="separate-prefetch" if focused else "next-with-prefetch",
        queued=list(PREFETCH),
    )
    return dict(plan, native_plan=digest(plan)), original


def install(r, native, plan, original):
    # The native adapter installs all the fixed receipt checks, including the zero probe.
    from scripts.prefetch_payload.prefetch_bench import verify

    installed = native.install(r, dict(original, native_plan=plan["native_plan"]))
    require(plan["fixed"] == original["fixed"], "Mismatched fixed checks")
    fixed = native.with_zero(r.profile(**original["fixed"]))
    require(all(installed[k] == j for k, j in fixed.items()), "Changed fixed profile")
    prefix = focused_prefix(native, fixed) if plan["session"] == "separate-prefetch" else installed
    jobs = schedule(fixed, verify(PAYLOAD)[0], prefix)
    require(list(jobs.values()) == plan["jobs"], "Prefetch plan drift")
    return attach(r, native, plan, jobs)


def attach(r, native, plan, jobs):
    """Add prefetch handling without intercepting the other supervised jobs."""
    c = r.c
    prior_env, prior_check = c.environment, c.check

    def prepare(run, job):
        env = prior_env(run, job)
        name = job["name"]
        if name not in PREFETCH:
            return env
        dest = run / "prefetch" / name
        require(not dest.exists() and not dest.is_symlink(), "Used diagnostic directory")
        env["PREFETCH_RESULTS"] = str(dest)
        env.pop("CDNA2_KERNEL_CACHE", None)
        if name in COMPONENTS:
            env.pop("INKLING2_MINI_CHECKPOINT", None)
            require("INKLING2_DSPARK_CHECKPOINT" not in env, "Unexpected draft mount")
        else:
            path = run / "inputs.private.json"
            native.inputs(path, r.g.S / "configs/dspark-workloads.json")
            require(name in PREDICTION and "INKLING2_DSPARK_CHECKPOINT" in env, "Missing draft")
            env["CDNA2_NATIVE_INPUTS"] = str(path)
        return env

    def checked(name, base, newdirs, log):
        if name not in PREFETCH:
            return prior_check(name, base, newdirs, log)
        require(not newdirs, "Unexpected server in fixed results")
        root = base.parent / "prefetch" / name
        summary = verify_job(name, root)
        require(summary == read(root / "verified.json"), "Changed diagnostic evidence")
        return dict(summary, native_plan=plan["native_plan"], report_sha256=sha(root / "verified.json"))

    r.exporter.FIELDS.update(
        [
            *COMPONENTS,
            *PREDICTION,
            "tokens",
            "comparisons",
            "id",
            "control_ms",
            "candidate_ms",
            "paired_ratio",
            "reference",
            "clients",
            "starts",
            "requests",
            "candidate_over_control",
            "ttft_s",
            "total_s",
            "decode_tps",
            "throughput_tps",
            "peak_hbm_bytes",
            "native_plan",
            "report_sha256",
        ]
    )
    c.JOBS = jobs
    c.DRAFT = tuple(k for k in jobs if k in c.DRAFT or k in PREDICTION)
    c.environment, c.check = prepare, checked
    return jobs


def backend_report(plan, state):
    """Report the new jobs even if a later comparison did not fit. Never certify the screen here."""
    jobs = {job["name"]: job for job in plan["jobs"]}
    short_eager = plan.get("fixed", {}).get("short_eager", False)
    model_sizes = {"model-decode-graph": 14, "model-eager": 11}
    require(set(state) == set(jobs) and plan["queued"] == list(PREFETCH), "Incomplete status")
    for name, row in state.items():
        require(row["state"] in ("pass", "refused", "failed", "timeout", "blocked"), "Unfinished job")
        if row["state"] != "pass":
            continue
        require(type(row.get("code")) is int and row["code"] == 0, "Invalid pass")
        require(all(state[k]["state"] == "pass" for k in jobs[name]["needs"]), "Missing prerequisite")
        if short_eager and name in model_sizes:
            require(row["detail"]["count"] == model_sizes[name], "Wrong model coverage")
        if name in PREFETCH or name == "reasoning-zero":
            require(row["detail"]["native_plan"] == plan["native_plan"], "Wrong receipt")
    return dict(
        native_plan=plan["native_plan"],
        short_eager=short_eager,
        prefetch={k: state[k] for k in PREFETCH},
        zero=state["reasoning-zero"],
        job_states={k: state[k]["state"] for k in jobs},
    )


def main():
    import native
    import reasoning as r

    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("action", choices=("plan", "watch", "queue", "report", "report-prefetch"))
    cli.add_argument("path", type=Path)
    cli.add_argument("--reserve64-zero", action="store_true", required=True)
    cli.add_argument("--focused", action="store_true", help="New session with fixed gates and prefetch only")
    cli.add_argument("--short-eager", action="store_true", help="Graph response probes and 11 eager parity tests")
    cli.add_argument("--inputs", type=Path, help="Locked inputs for export verification")
    args = cli.parse_args()
    if args.action in ("report", "report-prefetch"):
        if not args.inputs:
            cli.error("Report requires --inputs")
        from zipfile import ZipFile

        plan, original = selection(r, native, args.inputs, args.focused, args.short_eager)
        install(r, native, plan, original)
        r.exporter.verify(args.path)
        with ZipFile(args.path) as z:
            state = json.loads(z.read("status.json"))
        result = backend_report(plan, state)
        if not args.focused and args.action == "report":
            native.OPTIONAL.update(plan["queued"])
            result["screen"] = native.report_screen(r, args.path, plan)
        print(json.dumps(result, indent=2))
        return
    if args.action == "plan":
        print(json.dumps(selection(r, native, args.path, args.focused, args.short_eager)[0], indent=2))
        return
    run = args.path.resolve(strict=True)
    cfg = r.c.protect(run)
    native.check_window(cfg)
    plan, original = selection(r, native, run / "inputs.private.json", args.focused, args.short_eager)
    require(
        cfg["native_plan"] == plan["native_plan"]
        and cfg["reasoning"] == plan["fixed"]
        and cfg["reasoning_plan"] == plan["reasoning_plan"],
        "Wrong protected session",
    )
    jobs = install(r, native, plan, original)
    if args.action == "watch":
        r.c.watch(run, cfg["work"], False)
        return
    # New sessions only. Never create anything inside an active or prior attempt.
    require(
        not any((run / k).exists() for k in (
            "status.json", "results", "complete", "prefetch", "queue.lock", REQUEST, HANDOFF
        )),
        "Use a new protected prefetch run",
    )
    (run / "prefetch").mkdir(mode=0o700)
    if not args.focused:
        r.c.disposition = repair_boundary(r.c.disposition, run, cfg, jobs)
    status = r.c.queue(run, cfg["work"])
    native.check_completion(jobs, status, not args.focused)


if __name__ == "__main__":
    main()
