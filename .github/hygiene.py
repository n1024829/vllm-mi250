"""Check tracked paths, links, locks and container recipe parity without third-party dependencies."""

import json
import re
import shlex
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT_FILES = set(
    "README.md LICENSE NOTICE THIRD_PARTY.md CONTRIBUTING.md AGENTS.md ROADMAP.md CHANGELOG.md pyproject.toml .gitignore .gitattributes .git-blame-ignore-revs .pre-commit-config.yaml".split()
)
DIRECTORIES = set("src tests docs deploy configs scripts .github".split())
files = subprocess.check_output(["git", "ls-files", "-z"]).decode().strip("\0").split("\0")
errors = [f"Missing {name}" for name in ROOT_FILES.difference(files)]
for name in files:
    path = Path(name)
    if (len(path.parts) == 1 and name not in ROOT_FILES) or (
        len(path.parts) > 1 and path.parts[0] not in DIRECTORIES
    ):
        errors.append(f"Unexpected path {name}")
    if not path.is_file():
        errors.append(f"Missing {name}")
        continue
    if path.suffix.lower() in {".whl", ".safetensors", ".sif", ".sqfs"} or path.stat().st_size > 2_000_000:
        errors.append(f"Keep build outputs and large files out of Git ({name})")
    if path.parts[0] == "configs" and path.suffix != ".yaml":
        errors.append(f"Expected serving YAML at {path}")
    if path.suffix != ".md":
        continue
    for link in re.findall(r"\[[^\]\n]*\]\(([^)\s]+)\)", path.read_text(encoding="utf8")):
        url = urlsplit(link)
        if url.scheme or not url.path:
            continue
        dest = (path.parent / unquote(url.path)).resolve()
        if not dest.is_relative_to(Path.cwd()) or not dest.exists():
            errors.append(f"Broken link in {path} to {link}")
        elif dest.is_file() and dest.relative_to(Path.cwd()).as_posix() not in files:
            errors.append(f"Untracked link in {path} to {link}")


def continuations(text):
    lines = text.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index].strip()
        while line.endswith("\\") and index + 1 < len(lines):
            index += 1
            line = line[:-1] + " " + lines[index].strip()
        yield line
        index += 1


def docker_env(text):
    env = {}
    for line in continuations(text):
        if line.startswith("ENV "):
            for token in shlex.split(line[4:]):
                key, _, value = token.partition("=")
                env[key] = value
    return env


def section(text, name):
    match = re.search(rf"(?ms)^%{name}\n(.*?)(?=^%|\Z)", text)
    return match.group(1) if match else ""


def apptainer_environment(text):
    env = {}
    for line in section(text, "environment").splitlines():
        match = re.match(r"\s*export\s+([A-Za-z_][A-Za-z0-9_]*)=(.*?)\s*$", line)
        if match:
            env[match.group(1)] = match.group(2).strip("\"'")
    return env


image = json.loads(Path("src/vllm_cdna2/data/runtime.lock.json").read_text())["stock_image"]
digest = image.split("@", 1)[1]
version_match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', Path("pyproject.toml").read_text())
version = version_match.group(1) if version_match else ""

dockerfile = Path("deploy/docker/Dockerfile").read_text()
apptainer = Path("deploy/apptainer/apptainer.def").read_text()

docker_froms = [line for line in continuations(dockerfile) if line.startswith("FROM ")]
if docker_froms != [f"FROM {image} AS builder", f"FROM {image}"]:
    errors.append("Docker base image or stage drift")
apptainer_froms = re.findall(r"(?im)^From:\s*(\S+)\s*$", apptainer)
if apptainer_froms != [image]:
    errors.append("Apptainer base image drift")

if not version:
    errors.append("Missing project version")
docker_versions = re.findall(r"(?m)^ARG VERSION=(\S+)$", dockerfile)
if len(docker_versions) != 2 or set(docker_versions) != {version}:
    errors.append("Docker VERSION defaults differ from pyproject.toml")
if apptainer.count("{{ VERSION }}") < 2:
    errors.append("Apptainer recipe must template VERSION in %post and %labels")
if '--build-arg "VERSION=$version"' not in Path("scripts/build-container.sh").read_text():
    errors.append("Build helper does not pass VERSION to both recipes")

if docker_env(dockerfile) != apptainer_environment(apptainer):
    errors.append("Docker ENV and Apptainer %environment differ")
if f"base.digest {digest}" not in apptainer or f'base.digest="{digest}"' not in dockerfile:
    errors.append("Container labels differ from the runtime lock digest")
for label in ("title", "version", "base.name"):
    if (
        f"org.opencontainers.image.{label}" not in dockerfile
        or f"org.opencontainers.image.{label}" not in apptainer
    ):
        errors.append(f"Container labels are missing {label}")

for source in ("pyproject.toml", "README.md", "LICENSE", "NOTICE", "THIRD_PARTY.md", "src", "configs"):
    if source not in dockerfile or source not in apptainer:
        errors.append(f"Container recipes do not both stage {source}")
if "scripts/smoke.py" not in dockerfile or "scripts/smoke.py" not in apptainer:
    errors.append("Container recipes do not both stage scripts/smoke.py")
for recipe, text in (("Dockerfile", dockerfile), ("Apptainer recipe", apptainer)):
    if "python -m pip wheel --no-deps --no-cache-dir" not in text:
        errors.append(f"{recipe} does not build the wheel inside the container")
    if "python -m pip install --no-deps --no-cache-dir" not in text:
        errors.append(f"{recipe} does not install the built wheel")
    if "/opt/cdna2/configs" not in text or "/opt/cdna2/smoke.py" not in text:
        errors.append(f"{recipe} installs different runtime paths")
    if "chmod 644 /opt/cdna2/smoke.py /opt/cdna2/configs/*.yaml" not in text:
        errors.append(f"{recipe} does not normalize installed file permissions")
if 'ENTRYPOINT ["vllm"]' not in dockerfile or 'CMD ["--help"]' not in dockerfile:
    errors.append("Docker entrypoint drift")
if 'exec vllm "$@"' not in section(apptainer, "runscript"):
    errors.append("Apptainer runscript drift")

if errors:
    sys.exit("\n".join(errors))
