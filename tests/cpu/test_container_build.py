"""Check container build context selection and recipe parity validation."""

import importlib.util
import json
import os
import shutil
import subprocess
import tarfile
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_hygiene():
    spec = importlib.util.spec_from_file_location("hygiene", ROOT / ".github/hygiene.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HYGIENE = load_hygiene()


def recipe_inputs():
    image = json.loads((ROOT / "src/vllm_cdna2/data/runtime.lock.json").read_text())["stock_image"]
    version = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
    return {
        "docker": (ROOT / "deploy/docker/Dockerfile").read_text(),
        "apptainer": (ROOT / "deploy/apptainer/apptainer.def").read_text(),
        "helper": (ROOT / "scripts/build-container.sh").read_text(),
        "image": image,
        "version": version,
    }


def test_current_container_recipes_pass_hygiene():
    inputs = recipe_inputs()
    errors = HYGIENE.recipe_errors(
        inputs["docker"],
        inputs["apptainer"],
        inputs["helper"],
        inputs["image"],
        inputs["version"],
    )
    assert errors == []


@pytest.mark.parametrize(
    ("recipe", "original", "replacement"),
    [
        (
            "docker",
            "COPY pyproject.toml README.md LICENSE NOTICE THIRD_PARTY.md /src/\n",
            "",
        ),
        ("docker", "COPY src/ /src/src/\n", ""),
        ("docker", "COPY configs/ /opt/cdna2/configs/\n", ""),
        (
            "docker",
            'org.opencontainers.image.version="${VERSION}"',
            'org.opencontainers.image.version="0.2.0"',
        ),
        ("apptainer", '    VERSION="{{ VERSION }}"\n', ""),
        ("apptainer", "    configs /opt/build/configs\n", ""),
        (
            "apptainer",
            "    org.opencontainers.image.version {{ VERSION }}",
            "    org.opencontainers.image.version 0.2.0",
        ),
        (
            "helper",
            'opts=(--force --build-arg "VERSION=$version")',
            "opts=(--force)",
        ),
        (
            "helper",
            '--build-arg "VERSION=$version" ',
            "",
        ),
        (
            "docker",
            "COPY src/vllm_cdna2/data/mooncake.lock.json /opt/cdna2/mooncake.lock.json\n",
            "",
        ),
        (
            "docker",
            "COPY scripts/install_mooncake.py /opt/cdna2/install_mooncake.py\n",
            "",
        ),
        (
            "docker",
            "COPY scripts/mooncake_smoke.py /opt/cdna2/mooncake_smoke.py\n",
            "",
        ),
        (
            "docker",
            "python /opt/cdna2/mooncake_smoke.py /opt/cdna2/mooncake.lock.json",
            "",
        ),
        ("apptainer", "    scripts/install_mooncake.py /opt/build/install_mooncake.py\n", ""),
        (
            "apptainer",
            "    python /opt/build/install_mooncake.py /opt/build/src/vllm_cdna2/data/mooncake.lock.json\n",
            "",
        ),
        (
            "apptainer",
            "    python /opt/cdna2/mooncake_smoke.py /opt/cdna2/mooncake.lock.json\n",
            "",
        ),
    ],
    ids=[
        "docker-source-files",
        "docker-source-tree",
        "docker-configs",
        "docker-version-label",
        "apptainer-version-argument",
        "apptainer-configs",
        "apptainer-version-label",
        "helper-apptainer-version",
        "helper-docker-version",
        "docker-mooncake-lock",
        "docker-mooncake-installer",
        "docker-mooncake-smoke",
        "docker-mooncake-smoke-run",
        "apptainer-mooncake-installer",
        "apptainer-mooncake-install-run",
        "apptainer-mooncake-smoke-run",
    ],
)
def test_recipe_parity_rejects_instruction_drift(recipe, original, replacement):
    inputs = recipe_inputs()
    assert original in inputs[recipe]
    inputs[recipe] = inputs[recipe].replace(original, replacement, 1)
    errors = HYGIENE.recipe_errors(
        inputs["docker"],
        inputs["apptainer"],
        inputs["helper"],
        inputs["image"],
        inputs["version"],
    )
    assert errors


@pytest.mark.skipif(not (shutil.which("git") and shutil.which("tar")), reason="Needs git and tar")
def test_build_context_contains_dockerfile_and_only_tracked_inputs(tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    shutil.copy2(ROOT / "scripts/build-container.sh", repo / "scripts/build-container.sh")
    for relative in (
        "pyproject.toml",
        "src/vllm_cdna2/data/runtime.lock.json",
        "src/vllm_cdna2/data/mooncake.lock.json",
        "deploy/docker/Dockerfile",
        "deploy/apptainer/apptainer.def",
        "scripts/install_mooncake.py",
        "scripts/mooncake_smoke.py",
        ".gitignore",
    ):
        destination = repo / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    fixtures = {
        "README.md": "fixture\n",
        "LICENSE": "fixture\n",
        "NOTICE": "fixture\n",
        "THIRD_PARTY.md": "fixture\n",
        "src/vllm_cdna2/__init__.py": "fixture = True\n",
        "configs/mini-4k.yaml": "fixture: true\n",
        "scripts/smoke.py": "print('smoke')\n",
    }
    for relative, content in fixtures.items():
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    private = {
        "configs/inputs.private.json": "{}",
        "src/example.safetensors": "private",
        "configs/untracked.yaml": "private: true\n",
    }
    for relative, content in private.items():
        (repo / relative).write_text(content)
    tracked = [
        ".gitignore",
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY.md",
        "src/vllm_cdna2/data/runtime.lock.json",
        "src/vllm_cdna2/__init__.py",
        "configs/mini-4k.yaml",
        "scripts/smoke.py",
        "scripts/install_mooncake.py",
        "scripts/mooncake_smoke.py",
        "deploy/docker/Dockerfile",
        "deploy/apptainer/apptainer.def",
        "src/vllm_cdna2/data/mooncake.lock.json",
    ]
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)
    subprocess.run(["git", "add", "--", *tracked], cwd=repo, check=True)

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text('#!/bin/sh\ncat > "$DOCKER_CONTEXT"\nprintf "%s\\n" "$@" > "$DOCKER_ARGS"\n')
    docker.chmod(0o755)
    context = tmp_path / "context.tar"
    args = tmp_path / "docker-args"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}:{os.environ['PATH']}",
        "DOCKER_CONTEXT": str(context),
        "DOCKER_ARGS": str(args),
    }
    subprocess.run(
        ["/bin/bash", str(repo / "scripts/build-container.sh")],
        cwd=repo,
        env=env,
        check=True,
    )

    with tarfile.open(context) as archive:
        names = set(archive.getnames())
    assert "deploy/docker/Dockerfile" in names
    assert names == {
        "pyproject.toml",
        "README.md",
        "LICENSE",
        "NOTICE",
        "THIRD_PARTY.md",
        "src/vllm_cdna2/data/runtime.lock.json",
        "src/vllm_cdna2/__init__.py",
        "configs/mini-4k.yaml",
        "scripts/smoke.py",
        "scripts/install_mooncake.py",
        "scripts/mooncake_smoke.py",
        "deploy/docker/Dockerfile",
        "src/vllm_cdna2/data/mooncake.lock.json",
    }
    assert names.isdisjoint(private)
    docker_args = args.read_text().splitlines()
    assert "-f" in docker_args
    assert docker_args[docker_args.index("-f") + 1] == "deploy/docker/Dockerfile"
    assert docker_args[docker_args.index("--build-arg") + 1] == "VERSION=0.2.0"


def test_dockerignore_allows_all_recipe_inputs():
    lines = set((ROOT / "deploy/docker/Dockerfile.dockerignore").read_text().splitlines())
    required = {
        "!pyproject.toml",
        "!README.md",
        "!LICENSE",
        "!NOTICE",
        "!THIRD_PARTY.md",
        "!src/**",
        "!configs/*.yaml",
        "!scripts/smoke.py",
        "!scripts/install_mooncake.py",
        "!scripts/mooncake_smoke.py",
    }
    assert required <= lines
