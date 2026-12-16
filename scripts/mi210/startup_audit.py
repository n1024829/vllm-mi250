"""Read completed private Mini results locally. Emit only aggregate server startup times."""
import argparse
import json
import math
from pathlib import Path
from statistics import median

JOB = "startup-audit"
FIXED_SERVERS = ("reasoning", "trace-graph", "trace-eager", "trace-unsplit", "chunked",
                 "model-eager", "model-decode-graph", "smoke", "eager", "graph")


def read(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Expected a regular private receipt")
    return json.loads(path.read_bytes())


def summarize(root):
    """startup.json measures server launch through health, excluding outer setup and warmups."""
    if not (root / "complete").is_file():
        raise ValueError("Require a closed attempt")
    return collect_completed(root, read(root / "status.json"))


def supervised(root):
    """Read the completed prefix while the supervisor owns this diagnostic."""
    status = read(root / "status.json")
    if (len(status) != 28 or status.pop(JOB, {}).get("state") != "running" or "loop-down" not in status
            or any(row["state"] not in ("pass", "refused", "failed", "timeout", "blocked")
                   for row in status.values())):
        raise ValueError("Expected the completed controller prefix")
    if not all(status.get(name, {}).get("state") == "pass" for name in FIXED_SERVERS):
        raise ValueError("Missing fixed server evidence")
    summary = collect_completed(root, status)
    summary["startup_by_job"] = summary.pop("jobs")
    return summary


def collect_completed(root, status):
    groups = {}

    def collect(name, paths):
        state = status.get(name, {})
        if state.get("state") != "pass":
            return
        duration = state["end"] - state["start"]
        times = []
        for path in paths:
            if not path.resolve().is_relative_to(root.resolve()):
                raise ValueError("Unexpected server location")
            seconds = read(path / "startup.json")["seconds"]
            if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0:
                raise ValueError("Invalid readiness time")
            times.append(seconds)
        if (type(state["code"]) is not int or state["code"] != 0 or not math.isfinite(duration)
                or duration <= 0 or sum(times) > duration):
            raise ValueError("Inconsistent job duration")
        groups[name] = dict(starts=len(times), startup_s=sum(times), median_s=median(times) if times else None,
                            elapsed_s=duration)

    results = root / "results"
    probe = "mini-tp1-cache0-reasoning"
    collect("reasoning", [results / probe])
    collect("reasoning-zero", [results / "reasoning-zero" / probe])
    for job in ("trace-graph", "trace-eager", "trace-unsplit", "chunked"):
        collect(job, [results / job])
    for mode in ("eager", "decode-graph"):
        job = "model-" + mode
        if status.get(job, {}).get("state") != "pass":
            continue
        paths = {}
        for path in results.glob("mini-tp1-cache[01]-*"):
            if path.name == probe or not (path / "dispatch.json").is_file():
                continue
            dispatch = read(path / "dispatch.json")
            if dispatch["mode_requested"] == mode:
                cached = dispatch["prefix_cache"]
                if type(cached) is not bool or cached in paths:
                    raise ValueError("Ambiguous model server")
                paths[cached] = path
        collect(job, [paths[False], paths[True]])
    for job in ("smoke", "eager", "graph"):
        arms = ("none-0", "dspark-0", "dspark-1", "none-1")
        collect(job, [results / job / arm for arm in (arms[:2] if job == "smoke" else arms)])
    for n in (1, 2):
        route = f"expert-routes-c{n}"
        collect(route, [root / "decode" / route / "capture/dspark-0"])
        for section, kind, candidate in (("decode", "expert", "expert"), ("prefetch", "predict", "predictive")):
            job = f"{kind}-dspark-c{n}"
            if status.get(job, {}).get("state") != "pass":
                continue
            requests = status[job]["detail"]["requests"]
            if requests != 72 and not (requests == 0 and kind == "expert"):
                raise ValueError("Partial application comparison")
            order = (("control", 0), (candidate, 0), (candidate, 1), ("control", 1))
            paths = [root / section / job / f"{arm}-{i}" / f"dspark-{i}" for arm, i in order]
            if not requests and any(path.exists() for path in paths):
                raise ValueError("Unexpected unselected engine")
            collect(job, paths if requests else [])
    for job in ("profile-dspark", "profile-ordinary"):
        collect(job, [results / job / "engine"])
    return dict(diagnostic=True, jobs=groups, starts=sum(r["starts"] for r in groups.values()),
                startup_s=sum(r["startup_s"] for r in groups.values()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("attempt", type=Path)
    print(json.dumps(summarize(cli.parse_args().attempt), indent=2, allow_nan=False))
