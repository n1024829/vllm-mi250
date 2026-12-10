#!/usr/bin/env bash
# Run from a Linux staging machine. Stage source, hashed runtime wheels and the base image.
set -euo pipefail
: "${1:?Usage: bash scripts/stage-inkling.sh /path/to/staging}"
mkdir -p "$1/wheels" "$1/source"
staging=$(realpath "$1")
ref=db9e2b9628f90a33655f3102c94108b59c0348cc
source_sha=efe12305f064b9c5301231d66eb42b7c0db5895f
base=docker.io/vllm/vllm@sha256:3cb773d23f063afa86291ef75773cdd486154ddea94c213300f4ed7cc42b7af1
if [[ ! -d "$staging/inkling/.git" ]]; then
  git init "$staging/inkling"
fi
if [[ $(git -C "$staging/inkling" rev-parse HEAD 2>/dev/null || true) != "$ref" ]]; then
  git -C "$staging/inkling" fetch --depth 1 https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles.git "$ref"
  git -C "$staging/inkling" checkout --detach "$ref"
fi
curl --fail --location --retry 1 --max-time 240 \
  --output "$staging/source/vllm-$source_sha.tar.gz" \
  "https://codeload.github.com/vllm-project/vllm/tar.gz/$source_sha"
docker pull "$base"
docker run --rm --user "$(id -u):$(id -g)" \
  --mount "type=bind,src=$staging/wheels,dst=/wheels" \
  --entrypoint python3 "$base" -m pip download --timeout 30 --retries 1 \
  --no-deps --only-binary=:all: --no-cache-dir -d /wheels \
  xgrammar==0.2.9 compressed-tensors==0.20.1 tensorizer==2.12.1 tblib==3.2.2
