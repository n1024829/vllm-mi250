"""Check local CPU selection without starting Docker or importing vLLM."""

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import conftest


@pytest.mark.parametrize("tier", conftest.TIERS)
def test_runtime_cpu_selects_stock_cpu_before_collection(monkeypatch, tier):
    env = {"VLLM_TARGET_DEVICE": "rocm", "VLLM_CDNA2_ENABLE": "1"}
    monkeypatch.setattr(conftest, "os", SimpleNamespace(environ=env))
    conftest.pytest_configure(SimpleNamespace(getoption=lambda option: tier))
    assert env["VLLM_TARGET_DEVICE"] == ("cpu" if tier == "runtime_cpu" else "rocm")
    assert env["VLLM_CDNA2_ENABLE"] == ("0" if tier == "runtime_cpu" else "1")


@pytest.mark.skipif(os.name != "posix", reason="The deployment wrapper runs on Linux")
def test_container_cpu_override_is_local(tmp_path):
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    docker.chmod(0o755)
    script = Path(__file__).resolve().parents[2] / "scripts/container-run.sh"

    def arguments(*args):
        env = dict(os.environ, PATH=str(tmp_path), WEIGHTS="/weights", VLLM_TARGET_DEVICE="cpu")
        return subprocess.check_output(["/bin/bash", script, *args], env=env, text=True).splitlines()

    cpu = arguments("--cpu", "/opt/cdna2/smoke.py")
    assert "VLLM_TARGET_DEVICE=cpu" in cpu and "VLLM_CDNA2_ENABLE=0" in cpu
    assert cpu[-1] == "/opt/cdna2/smoke.py"
    assert not any(arg.startswith("--device") for arg in cpu)
    serving = arguments("serve", "/models")
    assert "--device=/dev/kfd" in serving
    assert not any(arg.startswith("VLLM_TARGET_DEVICE") for arg in serving)
