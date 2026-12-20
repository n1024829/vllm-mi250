"""Check tracked paths and local links without third-party dependencies."""

import json
import re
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
image = json.loads(Path("src/vllm_cdna2/data/runtime.lock.json").read_text())["stock_image"]
if Path("deploy/docker/Dockerfile").read_text().splitlines()[0] != "FROM " + image:
    errors.append("Docker image drift")
if errors:
    sys.exit("\n".join(errors))
