"""Capture the Linux wrapper's Docker arguments without invoking a device or daemon."""

import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(os.name != "posix", reason="Linux deployment wrapper")
ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def launch(tmp_path):
    docker = tmp_path / "docker"
    docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
    docker.chmod(0o755)

    def run(*args, weights=None):
        env = dict(PATH=f"{tmp_path}:/usr/bin:/bin", VLLM_CDNA2_PROFILE="untuned", VLLM_CDNA2_IMAGE="test")
        if weights:
            env["WEIGHTS"] = weights
        return subprocess.check_output(
            ["/bin/bash", ROOT / "scripts/container-run.sh", *args], env=env, text=True
        ).splitlines()

    return run


@pytest.mark.parametrize("weights", [None, "/local weights"])
def test_gpu_diagnostics(launch, weights):
    smoke = launch("--smoke-gpu", weights=weights)
    code = launch("--python", "-c", "print(1 + 2)", weights=weights)
    for args in (smoke, code):
        assert "--device=/dev/kfd" in args and "--device=/dev/dri" in args
        assert args[args.index("--entrypoint") + 1] == "python"
        assert "VLLM_CDNA2_PROFILE=untuned" in args and "VLLM_CDNA2_ENABLE=1" in args
        assert "-p" not in args
    assert smoke[-3:] == ["test", "/opt/cdna2/smoke.py", "--gpu"]
    assert "-v" not in smoke
    assert code[-3:] == ["test", "-c", "print(1 + 2)"]
    assert ("-v" in code) == bool(weights)
    if weights:
        assert f"{weights}:/models:ro" in code


def test_gpu_pytest_uses_installed_wheel(launch):
    args = launch("--python", "-m", "pytest", "--tier", "gpu")
    assert args[-5:] == ["test", "-m", "pytest", "--tier", "gpu"]
    assert f"{ROOT}/tests:/work/tests:ro" in args
    assert f"{ROOT}/pyproject.toml:/work/pyproject.toml:ro" in args
    assert args[args.index("-w") + 1] == "/work"


def test_serving_still_requires_weights_and_cpu_stays_isolated(launch):
    with pytest.raises(subprocess.CalledProcessError):
        launch("serve", "/models")
    serving = launch("serve", "/models", weights="/local weights")
    assert "/local weights:/models:ro" in serving and "127.0.0.1:8000:8000" in serving
    assert "--entrypoint" not in serving and serving[-3:] == ["test", "serve", "/models"]
    cpu = launch("--cpu", "/opt/cdna2/smoke.py", weights="/local weights")
    assert not any(arg.startswith("--device") for arg in cpu)
    assert "-v" not in cpu and "VLLM_CDNA2_ENABLE=0" in cpu
