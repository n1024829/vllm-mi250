"""Serial component and DSpark jobs for a separate, supervised Mini run."""

import argparse
import math
import os
from pathlib import Path
import statistics
import subprocess

from cdna2.io import read, save
from cdna2.models import ROOT
from cdna2.runtime import verified_site
from scripts.dspark_pair import require
from scripts.prefetch_predictive import TABLE

COMPONENTS = {"prefetch-512": 512, "prefetch-256": 256}
PREDICTION = {"predict-dspark-c1": 1, "predict-dspark-c2": 2}
ORDER = (("control", 0), ("predictive", 0), ("predictive", 1), ("control", 1))
PAIRS = 12
PAYLOAD = ROOT / "scripts/prefetch_payload"
STAGING = ROOT / "staging"


def comparisons(jobs, tokens):
    """Select by both arms. IDs alone can change if the offline screen changes."""
    result = []
    for fmt, control, candidate in (
        ("nv", "single_lut_s1", "pair_int_next"),
        ("nv", "pair_int_s1", "pair_int_next"),
        ("nv", "single_lut_s1", "pair_int_s1"),
        ("nv", "single_lut_s1", "pair_lut_s1"),
        ("nv", "single_lut_s1", "pair_lut_next"),
        ("nv", "single_lut_s1", "single_int_next"),
        ("mx", "single_lut_s1", "pair_lut_next"),
        ("mx", "pair_lut_s1", "pair_lut_next"),
        ("mx", "single_lut_s1", "pair_lut_s1"),
    ):

        def keys(variant):
            prefix = ["plan_" + str(128 + (8 * tokens - 128) // 16)] if variant.startswith("pair_") else []
            return prefix + [fmt + p + "_" + variant for p in ("13", "2")]

        matches = [
            job
            for job in jobs
            if job["kind"] == "expert"
            and job["tokens"] == tokens
            and job["fmt"] == fmt
            and job["control"] == keys(control)
            and job["candidate"] == keys(candidate)
        ]
        require(len(matches) == 1, "Missing or ambiguous expert comparison")
        result.append(matches[0])
    return result


def arm(name, index, clients, control, candidate):
    return dict(
        variant=name,
        index=index,
        clients=clients,
        repeats=3,
        capture=False,
        fusion=False,
        baseline=control,
        build=control if name == "control" else candidate,
        table=None if name == "control" else TABLE,
    )


def check_component(job, record):
    require(
        record["job"] == job
        and record["bitwise"] is True
        and record["component_only"] is True
        and "MI210" in record["device"]
        and record["triton"] == "3.9.0",
        "Wrong component evidence",
    )
    samples = record["samples_ms"]
    for side in ("control", "candidate"):
        v = samples[side]
        require(
            len(v) == PAIRS
            and all(type(x) in (int, float) and math.isfinite(x) and x > 0 for x in v)
            and statistics.median(v) == record["medians_ms"][side],
            "Bad component timing",
        )
    return dict(
        id=job["id"],
        control_ms=record["medians_ms"]["control"],
        candidate_ms=record["medians_ms"]["candidate"],
        paired_ratio=statistics.median(
            b / a for a, b in zip(samples["control"], samples["candidate"], strict=True)
        ),
    )


def check_legs(legs, clients, control, candidate):
    from scripts import verifier_study

    for (name, index), leg in zip(ORDER, legs, strict=True):
        job = arm(name, index, clients, control, candidate)
        require(
            leg["job"] == job
            and leg["build"] == job["build"]
            and leg["source"] == "device"
            and leg["clients"] == clients
            and leg["proof"]["version"] == 3
            and leg["repeats"] == 3
            and len(leg["batches"]) == 36 // clients,
            "Unmatched DSpark application evidence",
        )
    summary = verifier_study.compare(legs)
    require(
        summary["requests"] == 72 and all(p["counters"][0] == p["counters"][1] for p in summary["pairs"]),
        "Prediction changed draft work or acceptance",
    )
    return dict(
        requests=summary["requests"],
        clients=clients,
        starts=summary["starts"],
        reference=summary["reference"],
        candidate_over_control=summary["candidate_over_control"],
        decode_tps=[
            statistics.median(p[k]["decode_tps"] for p in summary["pairs"]) for k in ("control", "candidate")
        ],
    )


def verify_job(name, root):
    if name in COMPONENTS:
        from scripts.prefetch_payload.prefetch_bench import verify

        jobs = comparisons(verify(PAYLOAD)[0], COMPONENTS[name])
        return dict(
            tokens=COMPONENTS[name],
            comparisons=[check_component(j, read(root / f"{j['id']}.json")) for j in jobs],
        )
    from scripts import verifier_study

    legs = [verifier_study.verify(root / f"{variant}-{i}") for variant, i in ORDER]
    return check_legs(
        legs,
        PREDICTION[name],
        verified_site(STAGING / "mini-parity/site"),
        verified_site(STAGING / "predictive/site"),
    )


def execute(name):
    require(name == os.environ["MI_JOB"] and os.environ["ROCR_VISIBLE_DEVICES"] == "0", "Wrong job")
    root = Path(os.environ["PREFETCH_RESULTS"])
    root.mkdir(mode=0o700)
    if name in COMPONENTS:
        from scripts.prefetch_payload.prefetch_bench import verify

        jobs = comparisons(verify(PAYLOAD)[0], COMPONENTS[name])
        env = dict(os.environ, CDNA2_RESULTS=str(root))
        for job in jobs:
            subprocess.run(
                ["bash", "scripts/mi210/prefetch_component.sh", str(job["id"])], cwd=ROOT, env=env, check=True
            )
            check_component(job, read(root / f"{job['id']}.json"))
    else:
        baseline = STAGING / "mini-parity"
        candidate = STAGING / "predictive"
        control, trial = (verified_site(folder / "site") for folder in (baseline, candidate))
        env = dict(
            os.environ, CDNA2_VERIFIER_BASE=str(baseline), CDNA2_VERIFIER_CONTROLS=os.environ["CDNA2_RESULTS"]
        )
        for variant, index in ORDER:
            leg = root / f"{variant}-{index}"
            leg.mkdir()
            job = arm(variant, index, PREDICTION[name], control, trial)
            save(leg / "job.json", job)
            site = (baseline if variant == "control" else candidate) / "site"
            subprocess.run(
                [
                    "bash",
                    "scripts/rocm-python.sh",
                    "--verifier-study",
                    "-m",
                    "scripts.verifier_study",
                    "--execute",
                ],
                cwd=ROOT,
                env=dict(env, CDNA2_PLUGIN_SITE=str(site), CDNA2_RESULTS=str(leg)),
                check=True,
            )
    save(root / "verified.json", verify_job(name, root))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--execute", choices=[*COMPONENTS, *PREDICTION], required=True)
    execute(cli.parse_args().execute)
