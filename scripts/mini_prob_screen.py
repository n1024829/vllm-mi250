"""One supervised probabilistic screen. Never emit a qualification receipt."""
import argparse
from pathlib import Path
import time
from unittest.mock import patch

from cdna2.io import digest, read
from scripts.dspark_pair import require
from scripts.mini_study import Study


def screen(driver, out, end, plan, manifest, clock=time.time):
    require(not plan["mixed"], "Expected BF16-only release")
    study = Study(driver, out, mixed=False, end=end, clock=clock)
    study.data.update(diagnostic_only=True, manifest_sha256=manifest, plan_sha256=digest(plan))
    try:
        study.attempt("screen", "bf16/probabilistic")
    finally:
        study.close()
    require(study.data["starts"] == 1 and study.data["short_requests"] == 16, "Incomplete sampler screen")
    study.data["status"] = "screen-only"
    study.record("screen-only")
    return study.data


if __name__ == "__main__":
    from scripts.mini_study_dry import Synthetic
    from scripts.mini_study_package import verified_plan
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest")
    cli.add_argument("inputs", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    plan = verified_plan(args.manifest)
    driver = Synthetic(read(args.inputs), plan["servers"])
    with (patch("socket.socket", side_effect=AssertionError("Network in rehearsal")),
          patch("subprocess.Popen", side_effect=AssertionError("Process in rehearsal"))):
        report = screen(driver, args.out, 60000, plan, args.manifest, clock=lambda: 0)
        require(not driver.active and report["synthetic"], "Leaked or mislabeled screen")
    print(report["status"], report["short_requests"], flush=True)
