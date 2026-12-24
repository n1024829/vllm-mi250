"""Run the batch shell with stand-ins for Slurm, host memory, Git and Apptainer."""

import hashlib
import os
import shutil
import subprocess
from pathlib import Path

import pytest

WORKER = Path("scripts/nano-tp2-parity.sh").resolve()
HEAD = "a" * 40
DIGEST = hashlib.sha256(b"fixture").hexdigest()
LINES = [f"Nano W2 parity rank={rank} BM={bm}\n" for bm in (1, 16) for rank in (1, 0)]


def run_worker(tmp_path, lines=LINES, **changes):
    for name, body in {
        "hostname": "echo test",
        "squeue": 'echo "12|MI210|${STATE:-RUNNING}|test"',
        "awk": 'exit "${MEMORY_ERROR:-0}"',
        "git": """
case "$2" in
    HEAD) echo "$HEAD" ;;
    *parity.sh) cat "$WORKER" ;;
    *parity.py) echo fixture ;;
    *) exit 2 ;;
esac""",
        "apptainer": """
printf '%s\\n' "$@" > options
cat > inner
cat transcript
exit "${EXIT:-0}" """,
    }.items():
        command = tmp_path / name
        command.write_text("#!/bin/bash\n" + body + "\n")
        command.chmod(0o700)
    wheel = tmp_path / "vllm_cdna2-test.whl"
    wheel.write_bytes(b"fixture")
    (tmp_path / "image").write_bytes(b"fixture")
    (tmp_path / "transcript").write_text("".join(lines))
    env = dict(
        PATH=f"{tmp_path}:{os.defpath}",
        TMPDIR=str(tmp_path),
        WORKER=str(WORKER),
        HEAD=HEAD,
        SLURM_JOB_ID="12",
        SLURM_JOB_PARTITION="MI210",
        SLURM_JOB_NUM_NODES="1",
        SLURM_GPUS_ON_NODE="2",
        SLURM_JOB_GPUS="0,1",
        SLURMD_NODENAME="test",
        SLURM_NTASKS="1",
        SLURM_CPUS_PER_TASK="4",
        ROCR_VISIBLE_DEVICES="0,1",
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
        {"SLURM_NTASKS": "2"},
        {"HIP_VISIBLE_DEVICES": ""},
        {"SLURMD_NODENAME": "other"},
        {"STATE": "COMPLETING"},
        {"MEMORY_ERROR": "1"},
        {"digest": "b" * 64},
    ],
)
def test_invalid_allocation_or_artifact_stops_before_container(tmp_path, changes):
    result = run_worker(tmp_path, **changes)
    assert result.returncode != 0
    assert not (tmp_path / "options").exists()


def test_rank_transcript_and_exit_both_required(tmp_path):
    result = run_worker(tmp_path, HIP_VISIBLE_DEVICES="0,1")
    assert result.returncode == 0 and result.stdout.endswith(f"Nano W2 complete 12 {HEAD}\n")
    options = (tmp_path / "options").read_text().splitlines()
    assert "HIP_VISIBLE_DEVICES=0,1" in options and "ROCR_VISIBLE_DEVICES=0,1" in options
    assert not any("CUDA_VISIBLE_DEVICES" in option for option in options)
    inner = (tmp_path / "inner").read_text()
    assert "--nproc-per-node=2" in inner and "--max-restarts=0" in inner
    for lines in ([], LINES[:-1], LINES + LINES[:1], LINES[:2] * 2):
        result = run_worker(tmp_path, lines)
        assert result.returncode != 0 and "Nano W2 complete" not in result.stdout
    result = run_worker(tmp_path, EXIT="17")
    assert result.returncode == 17 and "Nano W2 complete" not in result.stdout
