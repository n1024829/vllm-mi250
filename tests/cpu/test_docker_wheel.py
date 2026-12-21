"""Check direct Docker builds against a dist directory containing multiple releases."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_docker_selects_only_current_wheel(tmp_path):
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    dockerfile = (ROOT / "deploy/docker/Dockerfile").read_text().splitlines()
    assert f"ARG VERSION={version}" in dockerfile
    (copy,) = (line for line in dockerfile if line.startswith("COPY dist/"))
    (install,) = (line for line in dockerfile if "pip install" in line)
    source, dest = copy.split()[1:]
    current = tmp_path / "dist" / f"vllm_cdna2-{version}-py3-none-any.whl"
    current.parent.mkdir()
    for stale in ("0.0.1", "99.0.0"):
        (current.parent / f"vllm_cdna2-{stale}-py3-none-any.whl").touch()
    pattern = source.replace("${VERSION}", version)
    assert not list(tmp_path.glob(pattern))
    current.touch()
    assert list(tmp_path.glob(pattern)) == [current]
    assert dest + current.name in install.replace("${VERSION}", version).split()
    assert "*" not in install
