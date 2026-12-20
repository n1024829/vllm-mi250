#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(python3 -c 'import tomllib; print(tomllib.load(open("pyproject.toml","rb"))["project"]["version"])')
base=$(python3 -c 'import json; print(json.load(open("src/vllm_cdna2/data/runtime.lock.json"))["stock_image"])')
grep -Fxq "FROM $base" deploy/docker/Dockerfile || { echo "Image differs from runtime lock" >&2; exit 1; }
uv build --wheel
wheel="dist/vllm_cdna2-$version-py3-none-any.whl"
test -f "$wheel"
# Send only the chosen wheel, configs and smoke helper to the daemon.
tar -cf - deploy/docker/Dockerfile "$wheel" configs/*.yaml scripts/smoke.py |
  docker build -f deploy/docker/Dockerfile --build-arg "VERSION=$version" -t "vllm-cdna2:$version" -
