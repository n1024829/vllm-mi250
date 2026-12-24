"""Rehearse the M1.1 qualification driver without starting an engine."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts import mini_qualification as qualification
from vllm_cdna2.io import append, save


@pytest.mark.skipif(shutil.which("bash") is None, reason="Linux Slurm launcher requires Bash")
@pytest.mark.parametrize("pr", ["", "123", "0", "8/head", "-1"])
def test_exact_draft_pin(pr):
    # Stop at the deliberately mismatched head. No real Git, model, Slurm or runtime access.
    script = """
    git() {
        case $1 in
            rev-parse) echo checkout ;;
            status) return 0 ;;
            ls-remote) echo "$*" >&2; echo changed ;;
            *) exit 99 ;;
        esac
    }
    apptainer() { exit 99; }
    sbatch() { exit 99; }
    sinfo() { exit 99; }
    python3() { exit 99; }
    source scripts/mini-slurm.sh check quantize
    """
    result = subprocess.run(
        ["bash", "-c", script], env={**os.environ, "MINI_PR": pr}, text=True, capture_output=True
    )
    assert result.returncode == 2
    if pr in ("", "123"):
        assert f"ls-remote --exit-code origin refs/pull/{pr or '8'}/head" in result.stderr
        assert "before submission" in result.stderr
    else:
        assert "positive numeric MINI_PR" in result.stderr and "ls-remote" not in result.stderr


@pytest.mark.skipif(shutil.which("bash") is None, reason="Linux Slurm launcher requires Bash")
@pytest.mark.parametrize("fault", ["status", "moved", "clean"])
def test_quantize_submission_rechecks_and_pins_launcher(tmp_path, fault):
    script = """
    export MINI_RUNTIME="$PWD/private"
    mkdir -p private/wheels
    touch private/runtime.sif private/wheels/pytest-local.whl
    echo image > private/image
    printf '%064d  runtime.sif\\n' 1 > private/runtime.sha256
    git() {
        case $1 in
            rev-parse) echo checkout ;;
            status) [[ $FAULT != status ]] ;;
            ls-remote)
                if [[ -f estimated && $FAULT == moved ]]; then echo changed; else echo checkout; fi ;;
            archive) echo staged ;;
            show) [[ $2 == checkout:scripts/mini-slurm.sh ]] || exit 99; echo pinned ;;
            *) exit 99 ;;
        esac
    }
    apptainer() { exit 99; }
    sinfo() { exit 99; }
    python3() { echo image; }
    sha256sum() { echo synthetic; }
    sbatch() {
        if [[ $1 == --test-only ]]; then touch estimated; return; fi
        touch submitted
        for arg; do
            if [[ $arg == */worker.sh && $(cat "$arg") == pinned ]]; then echo 123; return; fi
        done
        exit 99
    }
    source "$LAUNCHER" submit quantize
    """
    result = subprocess.run(
        ["bash", "-c", script],
        env={
            **os.environ,
            "FAULT": fault,
            "MINI_PR": "44",
            "MINI_PARTITION": "MI210",
            "LAUNCHER": Path("scripts/mini-slurm.sh").resolve().as_posix(),
        },
        cwd=tmp_path,
        text=True,
        capture_output=True,
    )
    assert (tmp_path / "submitted").exists() == (fault == "clean")
    if fault == "clean":
        assert result.returncode == 0 and "Submitted 123" in result.stdout
    else:
        assert result.returncode == 2
        assert ("verify checkout" if fault == "status" else "changed during preflight") in result.stderr


@pytest.mark.parametrize("index,expected", [(0, [None, "A"]), (1, ["A", None])])
def test_fusion_pair(tmp_path, monkeypatch, index, expected):
    for flag in ("VLLM_CDNA2_DSPARK_FUSION", "VLLM_CDNA2_FUSION"):
        monkeypatch.delenv(flag, raising=False)
    monkeypatch.setenv("VLLM_CDNA2_PROFILE", "default")
    save(tmp_path / "eager" / f"dspark-{index}" / "trial.json", {"method": "dspark"})
    order = []

    def measure(trial, path, engine, blocks, smoke):
        variant = os.getenv("VLLM_CDNA2_DSPARK_FUSION")
        assert variant == trial["mini_fusion"] and engine == index and not smoke
        order.append(variant)
        worker = dict(mini_fusion=variant, dspark_fusion=variant, fusion_enabled=bool(variant))
        save(path / "worker-0.json", worker)
        for i in range(-3, blocks):
            append(path / ("warmups.jsonl" if i < 0 else "requests.jsonl"), {"tpot_s": 1 / (10 + i)})
        counters = dict(steps=1, proposed=7, accepted=7, verified=7, **{f"pos{i}": 1 for i in range(7)})
        return dict(recovery=[1, 2], counters=counters)

    monkeypatch.setattr(qualification.spec_bench, "measure", measure)
    monkeypatch.setattr(
        qualification.spec_bench, "compare", lambda a, b: {"greedy_parity": bool(a and a == b)}
    )
    result = qualification.fusion_pair(tmp_path, index)
    assert order == expected and list(result) == [arm or "control" for arm in expected]
    assert result["A"] == result["control"] == dict(median=12, minimum=10, maximum=14)
    assert not os.getenv("VLLM_CDNA2_DSPARK_FUSION") and not os.getenv("VLLM_CDNA2_FUSION")


def test_failure_restores_environment(monkeypatch, tmp_path):
    monkeypatch.delenv("VLLM_CDNA2_FUSION", raising=False)
    monkeypatch.delenv("VLLM_CDNA2_DSPARK_FUSION", raising=False)
    monkeypatch.setenv("VLLM_CDNA2_PROFILE", "default")
    save(tmp_path / "eager/dspark-1/trial.json", {})

    def fail(*args):
        assert os.getenv("VLLM_CDNA2_DSPARK_FUSION") == "A"
        raise ValueError("Dispatch failure")

    monkeypatch.setattr(qualification.spec_bench, "measure", fail)
    with pytest.raises(ValueError, match="Dispatch failure"):
        qualification.fusion_pair(tmp_path, 1)
    assert not os.getenv("VLLM_CDNA2_DSPARK_FUSION") and not os.getenv("VLLM_CDNA2_FUSION")
