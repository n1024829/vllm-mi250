"""Rehearse Linux container arguments with an isolated PATH and a Docker recorder."""
import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from cdna2.io import save
from cdna2.models import ROOT
from cdna2.runtime import runtime
from scripts.dspark_pair import require


def rehearse(site):
    with TemporaryDirectory() as temp:
        work = Path(temp)
        binary = work / "bin"
        for name in ("bin", "model", "mtp", "controls", "out"):
            (work / name).mkdir()
        for name in ("bash", "realpath", "dirname", "mkdir"):
            (binary / name).symlink_to("/usr/bin/" + name)
        (binary / "python3").symlink_to(sys.executable)
        docker = binary / "docker"
        docker.write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n', encoding="utf8")
        docker.chmod(0o700)
        for name in ("inputs.json", "controls/status.json", "out/job.json"):
            save(work / name, {})
        env = dict(PATH=str(binary), PYTHONDONTWRITEBYTECODE="1", CDNA2_PLUGIN_SITE=str(site),
                   CDNA2_VERIFIER_BASE=str(site.parent), CDNA2_RESULTS=str(work / "out"),
                   CDNA2_VERIFIER_CONTROLS=str(work / "controls"), CDNA2_NATIVE_INPUTS=str(work / "inputs.json"),
                   INKLING2_MINI_CHECKPOINT=str(work / "model"), INKLING2_DSPARK_CHECKPOINT=str(work / "mtp"))
        cmd = ["bash", "scripts/rocm-python.sh", "--verifier-study", "-m", "scripts.verifier_study", "--execute"]
        result = subprocess.run(cmd, cwd=ROOT, env=env, text=True, capture_output=True, check=True)
        args = result.stdout.splitlines()
        require(args[-4:] == [runtime()["stock_image"], *cmd[-3:]] and args[args.index("--network")+1] == "none",
                "Wrong image, network or command")
        mounts = {args[i+1] for i, x in enumerate(args) if x == "--mount"}
        for path, target in ((work / "controls", "controls"), (work / "inputs.json", "native-inputs.json"),
                             (work / "model", "model"), (work / "mtp", "mtp"), (site, "opt/cdna2"),
                             (site.parent, "control"), (ROOT / "scripts", "workspace/scripts")):
            require(f"type=bind,src={path},dst=/{target},readonly" in mounts, "Wrong mount for " + target)
        require([m for m in mounts if not m.endswith(",readonly")] ==
                [f"type=bind,src={work / 'out'},dst=/results"], "Unexpected writable mount")
        bad = subprocess.run(cmd + ["--extra"], cwd=ROOT, env=env, text=True, capture_output=True)
        require(bad.returncode != 0 and "run" not in bad.stdout.splitlines(), "Unexpected command reached Docker")
        return "Isolated launcher passed. No Docker or GPU used."


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("site", type=Path)
    print(rehearse(parser.parse_args().site.resolve()))
