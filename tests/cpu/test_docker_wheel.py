"""Check both container recipes build and install the exact project wheel in-container."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_docker_builds_current_version_from_source():
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    dockerfile = (ROOT / "deploy/docker/Dockerfile").read_text()
    lines = dockerfile.splitlines()
    assert f"ARG VERSION={version}" in lines
    assert not any(line.startswith("COPY dist/") for line in lines)
    assert (
        "python -m pip wheel --no-build-isolation --no-index --no-deps --no-cache-dir "
        "--wheel-dir /tmp/wheels /src" in dockerfile
    )
    assert "set -- /tmp/wheels/vllm_cdna2-${VERSION}-*.whl" in dockerfile
    assert "COPY --from=builder /tmp/wheels/vllm_cdna2-${VERSION}-py3-none-any.whl" in dockerfile
    assert "*" not in dockerfile.split("pip install")[1].splitlines()[0]


def test_apptainer_builds_matching_wheel_from_source():
    definition = (ROOT / "deploy/apptainer/apptainer.def").read_text()
    assert "{{ VERSION }}" in definition
    assert (
        "python -m pip wheel --no-build-isolation --no-index --no-deps --no-cache-dir "
        "--wheel-dir /opt/wheels /opt/build" in definition
    )
    assert 'set -- /opt/wheels/vllm_cdna2-"$VERSION"-*.whl' in definition
    assert 'python -m pip install --no-deps --no-cache-dir "$1"' in definition
