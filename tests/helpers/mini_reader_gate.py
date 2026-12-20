import math
import subprocess
import sys
from statistics import median

from vllm_cdna2.io import read, save
from vllm_cdna2.runtime import site_hash

ARMS = ("original", "q8local")


CHECKS = {
    "short1": ((129, 8),),
    "short2": ((129, 8), (2017, 8)),
    "solo": ((262185, 8),),
    "burst": ((262186, 8), (262184, 8)),
    "padded": ((262186, 8), (262184, 1)),
    "late": ((262665, 8), (262687, 8)),
}


TIMED = ("solo", "burst")


PAIRS = 12


REPLAYS = 5


MAX_RATIO = 0.95


MIN_WINS = 9


def summarize(pairs):
    if len(pairs) != PAIRS or any(
        set(p) != set(ARMS)
        or any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in p.values())
        for p in pairs
    ):
        raise ValueError("Missing or invalid paired GPU timings")
    ratios = [p["q8local"] / p["original"] for p in pairs]
    wins = sum(r < 1 for r in ratios)
    return dict(
        median_ms={arm: median(p[arm] for p in pairs) for arm in ARMS},
        median_ratio=median(ratios),
        wins=wins,
        passed=median(ratios) <= MAX_RATIO and wins >= MIN_WINS,
    )


def decide(report, sites):
    if (
        set(sites) != set(ARMS)
        or report.get("sites") != sites
        or report.get("complete") is not True
        or report.get("cases") != {key: list(map(list, val)) for key, val in CHECKS.items()}
        or report.get("device") != "gfx90a"
        or report.get("replays") != REPLAYS
    ):
        raise ValueError("Wrong device, site or incomplete reader probe")
    if any(report["exact"].get(key) is not True for key in CHECKS):
        return dict(selected="original", reason="accuracy")
    scores = {key: summarize(report["timings"][key]) for key in TIMED}
    ok = all(s["passed"] for s in scores.values())
    return dict(selected="q8local" if ok else "original", reason="passed" if ok else "speed", scores=scores)


def select(job, out, build):
    """Run the probe outside the server. An error must never promote the candidate."""
    sites = build.get("reader_sites")
    if not sites:
        return dict(selected="original", reason="disabled")
    if sites["original"] != build["site"] or site_hash(job / "site") != sites["original"]:
        raise ValueError("Changed original Mini site")
    try:
        with (out / "reader.log").open("x") as log:
            subprocess.run(
                [sys.executable, "-u", "-m", "scripts.mini_reader_gate", "--device"],
                cwd=job,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=300,
                check=True,
            )
        decision = decide(read(out / "reader.json"), sites)
        if decision["selected"] == "q8local" and site_hash(job / "q8local") != sites["q8local"]:
            raise ValueError("Changed q8local site")
    except (subprocess.SubprocessError, OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        decision = dict(selected="original", reason="probe_error", error=str(exc))
    save(out / "selection.json", decision)
    print("Mini reader selection", decision, flush=True)
    return decision
