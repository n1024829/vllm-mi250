"""Shared admission checks and wave64 reporting for the private MI210 supervisor."""
import json
from pathlib import Path

LONG = "long-headroom"
ARMS = ("bf16", "argmax", "packed")
ROUTERS = tuple(f"{arm}-{order}" for order in (0, 1) for arm in ARMS[::1-2*order])
JOBS = (LONG, "micro", *ROUTERS)
LIMITS = {name: minutes*60 for name, minutes in zip(JOBS, (165, 15, *([45]*6)), strict=True)}
STARTUP = 90*60
REVIEW = 45*60
RESERVE = 75*60
TOTAL = STARTUP + sum(LIMITS.values()) + REVIEW + RESERVE


def required(job):
    """Leave room for a whole trio before starting its first arm."""
    if job in ROUTERS:
        i = ROUTERS.index(job)
        return sum(LIMITS[k] for k in ROUTERS[i:i+3-i%3])
    return LIMITS[job]


def combined(plan):
    wave = plan["followup"]
    steps = plan["steps"] + wave["steps"]
    if (plan["execution_authorized"] is not False or wave["execution_authorized"] is not False
            or plan["startup_limit_s"] != STARTUP
            or plan["shutdown_reserve_s"] != RESERVE or wave["shutdown_reserve_s"] != RESERVE
            or [(s["job"], s["limit_s"]) for s in steps] != list(LIMITS.items())
            or [s["package"] for s in steps] != ["drafttail1"] + ["wave64"]*7):
        raise ValueError("Unexpected combined plan")
    for step in steps[2:]:
        if (step["job"] != f'{step["arm"]}-{step["order"]}'
                or step["report_after"] != (step["job"] in ROUTERS[2::3])):
            raise ValueError("Unmatched wave64 order")
    data = {k: v for k, v in plan.items() if k not in ("followup", "launcher", "payload_sha256")}
    return dict(data, total_limit_s=TOTAL, review_s=REVIEW, boots=1,
                steps=[dict(s, minimum_remaining_s=RESERVE+required(s["job"]),
                            review_previous=JOBS[i-1] if i else None) for i, s in enumerate(steps)])


def prior(job, root):
    """Check the previous guest verdicts under the same supervisor lock."""
    if job not in JOBS or (root/job).exists() or (root/(job+".ok")).exists():
        raise ValueError("Unknown or duplicate start")
    for previous in JOBS[:JOBS.index(job)]:
        if not (root/(previous+".ok")).is_file():
            raise ValueError("Missing previous success")
    if job != LONG:
        summary = json.loads((root/"report.json").read_bytes())
        if summary["complete"] is not True or summary["synthetic"] is not False:
            raise ValueError("Missing long device success")


def wave_args(job, end, manifest):
    """Arguments for the sealed device CLI inside a fresh container."""
    if job not in JOBS[1:]:
        raise ValueError("Unknown wave64 job")
    args = ["-B", "-m", "scripts.mini_wave64_device", job.split("-")[0], "/results/run",
            "--manifest", manifest, "--end", str(end)]
    if job != "micro":
        args.extend(["--order", job[-1], "--timing", "/timing", "--inputs", "/inputs/inputs.private.json"])
    return args


def reviewed(job, previous, report):
    """Require a locally collected, checked result before the next requested start."""
    if job not in JOBS[1:] or previous != JOBS[JOBS.index(job)-1]:
        raise ValueError("Wrong review order")
    if previous == LONG:
        long = report[LONG]
        graph = report["graph_memory"]
        if (long.get("ok") is not True or long.get("complete") is not True
                or long.get("synthetic") is not False or "evidence_error" in graph
                or graph.get("version") != 1 or graph.get("stop", {}).get("reason") not in (None, "budget")):
            raise ValueError("Unresolved long or graph failure")
    elif (report["job"] != previous or report["verified"] is not True
          or (previous in ROUTERS[2::3] and report["serving"]["output_parity"] is not True)):
        raise ValueError("Invalid wave64 receipt")


def wave_report(job, root, plan, manifest):
    """Run only from the verified wave64 extraction after the device container exits."""
    from cdna2.io import digest, read, sha
    from scripts.mini_wave64_report import TABLE, marks, mini_load_report, report

    timing = root/"micro/run"
    if job == "micro":
        return dict(job=job, verified=True, router=report(plan, manifest, timing, [])["router"])
    arm, order = job.split("-")
    out = root/job/"run"
    summary, pairs = mini_load_report.audited(out, plan, manifest)
    keys = sorted(["expert/"+key for key in TABLE["expert"]] + marks(arm))
    if (summary["arm"] != arm or summary["order"] != int(order) or summary["sampled"] is not False
            or summary["grouped"] is not False or summary["marks"] != marks(arm)
            or summary["micro"] != sha(timing/"micro.json")
            or read(out/"mini-dspark.json") != plan["servers"][arm]
            or read(out/"verifier-dispatch.json") != dict(table=digest(TABLE), keys=keys)
            or sum(map(len, pairs)) != 168):
        raise ValueError("Unmatched router evidence")
    data = dict(job=job, verified=True, peak_hbm_bytes=summary["peak_hbm_bytes"], requests=168)
    if arm == "bf16":
        data["curve"] = mini_load_report.curve((summary, pairs))
    if job in ROUTERS[2::3]:
        paths = [root/f"{a}-{order}"/"run" for a in ARMS]
        data["serving"] = report(plan, manifest, timing, paths)["serving"]
    return data
