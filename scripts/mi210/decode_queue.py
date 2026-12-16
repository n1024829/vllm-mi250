"""Next supervised Mini experiment. Only bundled seven-proposal decode is scheduled."""

import argparse
import json
from pathlib import Path
from zipfile import ZipFile

from cdna2.io import digest, read, rows, sha
from cdna2.linear_timing import launches, shapes
from scripts.dspark_pair import require
from scripts.mi210 import decode_jobs as expert, prefetch_queue as prefetch

ROTATIONS = {f"rotate-{n}": n for n in (8, 16, 1)}
PROFILES = ("profile-dspark", "profile-ordinary")
SESSION = "grouped-expert-decode"
SEVEN_SECONDS = 7 * 3600
EXTRAS = (expert.startup_audit.JOB, expert.SENSITIVITY, *ROTATIONS, *prefetch.COMPONENTS, expert.weight_recheck.JOB)


def schedule(base, native_jobs, focused, seven_hour=False):
    """Only paired application timing depends on both captures and the verifier matrix."""
    require(base["session"] == "separate-prefetch" and "fast_screen" not in base
            and base["graph_only"] and base["reserve64_zero"] and not base["execution_authorized"],
            "Expected the fixed graph profile without width selection")
    require(not (focused and seven_hour), "Choose one queue")
    original = {j["name"]: j for j in base["jobs"]}
    jobs = {k: v for k, v in original.items() if k not in prefetch.PREFETCH}
    needs = [k for k in jobs if k != "reasoning-zero"]
    require(len(needs) == 18 and list(jobs)[3] == "reasoning-zero" and needs[-3:] == ["smoke", "eager", "graph"],
            "Changed fixed gates")
    for name, minutes, spec in expert.specs():
        if name == expert.SENSITIVITY and focused:
            continue
        deps = [*expert.ROUTES, expert.VERIFY] if name in expert.TRIALS else []
        jobs[name] = dict(name=name, profile="mini-parity", seconds=minutes * 60, needs=needs + deps,
                          argv=["python3", "-B", "-m", "scripts.mi210.decode_jobs", "--execute", name],
                          expert_decode=spec)
    if not focused:
        sensitivity = jobs.pop(expert.SENSITIVITY)
        if not seven_hour:
            jobs.update((name, original[name]) for name in prefetch.PREFETCH)
            for name in PROFILES:
                jobs[name] = dict(native_jobs[name], seconds=1200)
        # Admit the long timeout before the short, independently useful rotations.
        jobs[expert.SENSITIVITY] = sensitivity
        for name, width in ROTATIONS.items():
            jobs[name] = dict(name=name, profile="mini-parity", needs=needs.copy(), seconds=900,
                              argv=["bash", "scripts/rocm-python.sh", "-m", "cdna2.linear_rotation",
                                    "--tokens", str(width), "--output", "/results"], rotation=width)
        if seven_hour:
            jobs.update((name, original[name]) for name in prefetch.COMPONENTS)
            for name, seconds, spec in (
                (expert.startup_audit.JOB, 60, dict(prefix=27)),
                (expert.weight_recheck.JOB, 300, dict(index_sha256=expert.weight_recheck.INDEX_SHA,
                                                      readers=[1, 8, 8, 1], block=expert.weight_recheck.BLOCK)),
            ):
                jobs[name] = dict(name=name, profile="mini-parity", needs=needs.copy(), seconds=seconds,
                                  argv=["python3", "-B", "-m", "scripts.mi210.decode_jobs", "--execute", name],
                                  expert_decode=dict(host_only=True, **spec))
            jobs = {name: jobs[name] for name in (*list(jobs)[:19], *expert.NAMES, *EXTRAS)}
    seen = set()
    for name, job in jobs.items():
        require(set(job["needs"]) <= seen and "screen" not in job and job["name"] == name,
                "Unsatisfied dependency or unexpected width screen")
        seen.add(name)
    return jobs


def selection(r, native, path, focused=False, short_eager=True, seven_hour=False):
    require(not seven_hour or short_eager, "The seven-hour plan uses routine eager coverage")
    base, original = prefetch.selection(r, native, path, focused=True, short_eager=short_eager)
    jobs = schedule(base, {j["name"]: j for j in original["jobs"]}, focused, seven_hour)
    plan = {k: v for k, v in base.items() if k not in ("jobs", "native_plan", "queued")}
    plan.update(session=SESSION, focused=focused, proposals=7, jobs=list(jobs.values()),
                queued=list(jobs)[19:])
    if seven_hour:
        plan.update(session_seconds=SEVEN_SECONDS, extras=list(EXTRAS))
    return dict(plan, native_plan=digest(plan)), (base, original)


def pair_admission(disposition, jobs):
    """Reserve both deadlines for the prefill sizes or the full plan's predictive clients."""
    first, second = prefetch.COMPONENTS if expert.startup_audit.JOB in jobs else prefetch.PREDICTION

    def decide(job, state, now, deadline, margin):
        action = disposition(job, state, now, deadline, margin)
        if action == "ready" and job["name"] == first:
            if now + job["seconds"] + jobs[second]["seconds"] + 2 * margin >= deadline:
                return "refused"
        return action

    return decide


def later_work(disposition, run, cfg, jobs):
    boundary = prefetch.repair_boundary(disposition, run, cfg, jobs, last_priority=expert.NAMES[-1])
    guarded = pair_admission(boundary, jobs)
    first, second = prefetch.COMPONENTS

    def decide(job, state, now, deadline, margin):
        if (expert.startup_audit.JOB in jobs and job["name"] == second
                and state.get(first, {}).get("state") == "pass"):
            # Recheck time and dependencies, but consider a new repair request after the pair.
            return disposition(job, state, now, deadline, margin)
        return guarded(job, state, now, deadline, margin)

    return decide


def check_window(native, cfg, seven_hour):
    native.check_window(cfg)
    if seven_hour:
        require(cfg["work"] - cfg["authorised_at"] <= SEVEN_SECONDS - native.RESERVE_SECONDS,
                "Seven hours including shutdown exceeded")


def check_completion(native, jobs, state, seven_hour):
    if not seven_hour:
        return native.check_completion(jobs, state, True)
    require(set(jobs) == set(state) and tuple(jobs)[27:] == EXTRAS, "Incomplete seven-hour queue")
    # A refused first size normally blocks the second. No other dependency loss is optional.
    first, second = prefetch.COMPONENTS
    if state[first]["state"] == "refused":
        require(state[second]["state"] == "blocked", "Unexpected second prefill state")
    else:
        require(state[second]["state"] == "pass", "Incomplete prefill pair")
    skipped = {k for k in EXTRAS if state[k]["state"] == "refused"}
    if first in skipped:
        skipped.add(second)
    native.check_completion({k: j for k, j in jobs.items() if k not in skipped},
                            {k: s for k, s in state.items() if k not in skipped}, False)


def win_counts(folder, width):
    # Export only launch parameters and counts in the fixed shapes() order.
    review = expert.mini_sensitivity.projection_review(
        rows(folder / "components.jsonl"), width, read(folder / "config.json")["budget"])
    result = []
    for (s, n, k, _), entry in zip(shapes(), review.values(), strict=True):
        options = {expert.verifier_select.name(p): p for p in launches(s, n)}
        result.append([s, n, k, *options[entry["best"]], *entry["wins"], entry["eligible"]])
    return result


def install(r, native, plan, parents):
    base, original = parents
    require(plan["native_plan"] == digest({k: v for k, v in plan.items() if k != "native_plan"})
            and plan["session"] == SESSION and plan["proposals"] == 7 and plan["fixed"] == original["fixed"],
            "Wrong decode plan")
    installed = native.install(r, dict(original, native_plan=plan["native_plan"]))
    jobs = schedule(base, installed, plan["focused"], "extras" in plan)
    require(list(jobs.values()) == plan["jobs"] and all(jobs[k] == installed[k] for k in list(jobs)[:19])
            and ("extras" not in plan or (plan["extras"] == list(EXTRAS)
                 and plan["session_seconds"] == SEVEN_SECONDS and plan["fixed"].get("short_eager"))),
            "Changed grouped decode queue")
    prefetch.attach(r, native, plan, jobs)
    c = r.c
    prior_env, prior_check = c.environment, c.check

    def prepare(run, job):
        env = prior_env(run, job)
        name = job["name"]
        if name in expert.ALL:
            dest = run / "decode" / name
            require(not dest.exists() and not dest.is_symlink(), "Reused expert results")
            env.pop("CDNA2_KERNEL_CACHE", None)
            if name == expert.startup_audit.JOB:
                env.pop("INKLING2_MINI_CHECKPOINT", None)
            env["DECODE_RESULTS"] = str(dest)
            if name in expert.ROUTES or name in expert.TRIALS:
                path = run / "inputs.private.json"
                native.inputs(path, r.g.S / "configs/dspark-workloads.json")
                require("INKLING2_DSPARK_CHECKPOINT" in env, "No bundled draft")
                env.update(CDNA2_NATIVE_INPUTS=str(path), CDNA2_VERIFIER_CONTROLS=str(run / "results"))
            else:
                require("INKLING2_DSPARK_CHECKPOINT" not in env, "Unexpected draft mount")
        return env

    def checked(name, results, newdirs, log):
        if name in ROTATIONS:
            from scripts.mini_extensions import projections
            require(not newdirs, "Unexpected server during rotation")
            data = projections(results / name, ROTATIONS[name], r.g.SITE)
            return dict(native_plan=plan["native_plan"], count=len(data), changed=sum(x["changed"] for x in data),
                        shape_wins=win_counts(results / name, ROTATIONS[name]),
                        rotated_ratio=[x["rotated_ratio"] for x in data],
                        report_sha256=sha(results / name / "complete.json"))
        if name not in expert.ALL:
            return prior_check(name, results, newdirs, log)
        require(not newdirs, "Unexpected fixed server")
        summary = expert.verify(name, results.parent / "decode" / name, r.g.SITE)
        require(r.exporter.scrub(summary) == summary, "Unexportable decode fields")
        return dict(summary, native_plan=plan["native_plan"], report_sha256=digest(summary))

    groups = {"sensitivity/" + k for k in read(expert.mini_sensitivity.FIXTURES)["observed"]}
    if "extras" in plan:
        r.exporter.FIELDS.update({"startup_by_job", "startup_s", "median_s", "elapsed_s", "index_sha256",
                                  "index_seconds", "whole_s", "parallel_s", "abba_s"})
    r.exporter.FIELDS.update({*groups, "shape_wins", *expert.ALL, *expert.ARMS, *expert.PATTERNS, *expert.verifier.PATTERNS,
                              *expert.loop.arms(16), "streams", "rotate", "median_us", "ratios",
                              "speedup", "forward", "reverse", "wins",
                              "w13", "w2", "rows", "projection", "pattern", "control_over_candidate",
                              "by_launch_order", "paired_mad", "matrix", "median_ms", "rejected",
                              "selection_sha256", "selected"})
    c.DRAFT = (*c.DRAFT, *expert.ROUTES, *expert.TRIALS)
    c.environment, c.check = prepare, checked
    return jobs


def report(plan, state):
    jobs = {j["name"]: j for j in plan["jobs"]}
    require(set(jobs) == set(state) and list(jobs)[19:] == plan["queued"], "Wrong queue or partial export")
    experiments = {}
    for name, job in jobs.items():
        row = state[name]
        require(row["state"] in ("pass", "failed", "timeout", "blocked", "refused"), "Unfinished job")
        if row["state"] != "pass":
            continue
        require(type(row.get("code")) is int and row["code"] == 0
                and all(state[d]["state"] == "pass" for d in job["needs"]), "Invalid pass")
        if name in ("model-eager", "model-decode-graph"):
            count = 11 if plan["fixed"].get("short_eager") and name == "model-eager" else 14
            require(row["detail"]["count"] == count, "Wrong model coverage")
        if name not in plan["queued"] and name != "reasoning-zero":
            continue
        detail = row["detail"]
        require(detail["native_plan"] == plan["native_plan"], "Receipt from another plan")
        if name in ROTATIONS:
            require(detail["count"] == len(list(shapes())) == len(detail["shape_wins"]), "Lost shape receipts")
            for shape, receipt in zip(shapes(), detail["shape_wins"], strict=True):
                s, n, k, _ = shape
                require(len(receipt) == 9 and receipt[:3] == [s, n, k]
                        and tuple(receipt[3:6]) in launches(s, n)
                        and all(type(w) is int and 0 <= w <= 15 for w in receipt[6:8])
                        and type(receipt[-1]) is bool, "Invalid win counts")
                if receipt[-1]:
                    key = expert.verifier_select.table_key(ROTATIONS[name], s, n, k)
                    prior = read(expert.mini_sensitivity.FIXTURES)["shortlist"]["linear"]
                    require(prior.get(key) == receipt[3:6] and min(receipt[6:8]) >= expert.verifier_select.MIN_WINS,
                            "Unsupported projection")
        if name in expert.ALL:
            summary = {k: v for k, v in detail.items() if k not in ("report_sha256", "native_plan")}
            require(detail["report_sha256"] == digest(summary), "Changed expert receipt")
            if name == expert.loop.JOB:
                expert.check_loop_report(summary)
            if name == expert.SENSITIVITY:
                groups = {"sensitivity/" + k for k in read(expert.mini_sensitivity.FIXTURES)["observed"]}
                require(summary["checks"] == 96 and set(summary["matrix"]) == groups
                        and all("control" in v for v in summary["matrix"].values()), "Incomplete sensitivity")
            if name in expert.TRIALS:
                require(summary["clients"] == expert.TRIALS[name]
                        and summary["requests"] == (72 if summary["selected"] else 0)
                        and ("decode_tps" in summary) == bool(summary["selected"]), "Invalid trial")
                if not summary["selected"]:
                    experiments[name] = {"outcome": "no eligible kernel", **summary}
                    continue
        experiments[name] = detail
    return dict(native_plan=plan["native_plan"], diagnostic=True, qualified=False, proposals=7,
                job_states={k: state[k]["state"] for k in jobs}, measurements=experiments)


def main():
    import native
    import reasoning as r

    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    cli.add_argument("action", choices=("plan", "watch", "queue", "report"))
    cli.add_argument("path", type=Path)
    cli.add_argument("--reserve64-zero", action="store_true", required=True)
    cli.add_argument("--short-eager", action="store_true")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--focused", action="store_true", help="Finish after both loaders and the loop controller")
    modes.add_argument("--seven-hour", action="store_true", help="Bounded extra diagnostics after the controller")
    cli.add_argument("--inputs", type=Path)
    args = cli.parse_args()
    run = args.path.resolve(strict=True)
    if args.action == "report" and not args.inputs:
        cli.error("Report needs the original locked --inputs")
    if args.action in ("watch", "queue"):
        cfg = r.c.protect(run)
        check_window(native, cfg, args.seven_hour)
    inputs = {"plan": run, "report": args.inputs}.get(args.action, run / "inputs.private.json")
    plan, parents = selection(r, native, inputs, args.focused, args.short_eager, args.seven_hour)
    if args.action == "plan":
        print(json.dumps(plan, indent=2))
        return
    jobs = install(r, native, plan, parents)
    if args.action == "report":
        r.exporter.verify(run)
        with ZipFile(run) as archive:
            print(json.dumps(report(plan, json.loads(archive.read("status.json"))), indent=2))
        return
    require(cfg["native_plan"] == plan["native_plan"] and cfg["reasoning"] == plan["fixed"]
            and cfg["reasoning_plan"] == plan["reasoning_plan"], "Unbound protected session")
    if args.action == "watch":
        r.c.watch(run, cfg["work"], False)
        return
    require(not any((run / k).exists() or (run / k).is_symlink() for k in (
        "status.json", "results", "complete", "decode", "prefetch", "queue.lock", prefetch.REQUEST, prefetch.HANDOFF
    )), "Require a fresh protected queue")
    (run / "decode").mkdir(mode=0o700)
    if not args.focused:
        (run / "prefetch").mkdir(mode=0o700)
        r.c.disposition = later_work(r.c.disposition, run, cfg, jobs)
    state = r.c.queue(run, cfg["work"])
    check_completion(native, jobs, state, args.seven_hour)


if __name__ == "__main__":
    main()
