"""Exercise only the shell gates, using fake scheduler and container commands."""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

WORKER = Path("scripts/nano-kv-parity.sh").resolve()
HEAD = "a" * 40
DIGEST = hashlib.sha256(b"fixture").hexdigest()


def run_worker(tmp_path, **changes):
    for name, body in {
        "hostname": "echo test",
        "squeue": "echo \"12|MI210|${STATE:-RUNNING}|test\"",
        "git": """
case "$2" in
    HEAD) echo "$HEAD" ;;
    *parity.sh) cat "$WORKER" ;;
    *scratch.py) echo fixture ;;
    *) exit 2 ;;
esac""",
        "apptainer": """
printf '%s\\n' "$@" > options
cat > inner
exit "${EXIT:-0}" """,
    }.items():
        command = tmp_path / name
        command.write_text("#!/bin/bash\n" + body + "\n")
        command.chmod(0o700)
    wheel = tmp_path / "vllm_cdna2-test.whl"
    wheel.write_bytes(b"fixture")
    (tmp_path / "image").write_bytes(b"fixture")
    env = dict(
        PATH=f"{tmp_path}:{os.defpath}",
        TMPDIR=str(tmp_path),
        WORKER=str(WORKER),
        HEAD=HEAD,
        SLURM_JOB_ID="12",
        SLURM_JOB_PARTITION="MI210",
        SLURM_JOB_NUM_NODES="1",
        SLURM_GPUS_ON_NODE="1",
        SLURM_JOB_GPUS="0",
        SLURMD_NODENAME="test",
        ROCR_VISIBLE_DEVICES="0",
    )
    digest = changes.pop("digest", DIGEST)
    return subprocess.run(
        ["bash", WORKER, HEAD, "image", DIGEST, wheel, digest],
        cwd=tmp_path,
        env=env | changes,
        capture_output=True,
        text=True,
        timeout=5,
    )


pytestmark = pytest.mark.skipif(not shutil.which("bash"), reason="requires Bash")


@pytest.mark.parametrize(
    "changes",
    [
        {"SLURM_JOB_GPUS": "1"},
        {"HIP_VISIBLE_DEVICES": ""},
        {"SLURMD_NODENAME": "other"},
        {"STATE": "COMPLETING"},
        {"digest": "b" * 64},
    ],
)
def test_worker_stops_before_container(tmp_path, changes):
    result = run_worker(tmp_path, **changes)
    assert result.returncode != 0
    assert not (tmp_path / "options").exists()
    assert "KV parity complete" not in result.stdout


def test_preserve_visibility_and_fail_closed(tmp_path):
    result = run_worker(tmp_path, EXIT="17", HIP_VISIBLE_DEVICES="0")
    assert result.returncode == 17
    assert "KV parity complete" not in result.stdout
    opts = (tmp_path / "options").read_text().splitlines()
    assert "HIP_VISIBLE_DEVICES=0" in opts and "ROCR_VISIBLE_DEVICES=0" in opts
    assert not any("CUDA_VISIBLE_DEVICES" in arg for arg in opts)
    inner = (tmp_path / "inner").read_text()
    assert "--mi210-parity" in inner and "--slurm-gfx90a" not in inner
    assert "for attempt in 1 2" in inner
    assert run_worker(tmp_path).stdout.endswith(f"KV parity complete 12 {HEAD}\n")
