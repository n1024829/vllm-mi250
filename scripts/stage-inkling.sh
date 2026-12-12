#!/usr/bin/env bash
# Optional legacy comparison only. Reuse a pinned checkout or take an explicit source.
set -euo pipefail
: "${1:?Usage: bash scripts/stage-inkling.sh /path/to/staging [legacy-repository]}"
mkdir -p "$1/wheels" "$1/source"
staging=$(realpath "$1")
source "$(dirname "$0")/runtime.sh"
ref=$(lock_value inkling_revision)
source_sha=$(lock_value source)
base=$(lock_value legacy_base)
mapfile -t wheels < <(lock_value legacy_wheels)
if [[ $(git -C "$staging/inkling" rev-parse HEAD 2>/dev/null || true) != "$ref" ]]; then
  repo=${2:?Supply a local Git repository or explicit remote for the frozen legacy comparison}
  if [[ -d "$repo" ]]; then repo=$(realpath "$repo"); fi
  if [[ ! -d "$staging/inkling/.git" ]]; then git init "$staging/inkling"; fi
  git -C "$staging/inkling" fetch --depth 1 -- "$repo" "$ref"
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
  "${wheels[@]}"
