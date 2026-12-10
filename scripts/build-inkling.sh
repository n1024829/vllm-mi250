#!/usr/bin/env bash
# Run on a Linux Docker host with the pinned base image and staged dependencies.
set -euo pipefail
: "${1:?Usage: bash scripts/build-inkling.sh /path/to/staging}"
staging=$(realpath "$1")
root=$(cd "$(dirname "$0")/.." && pwd)
ref=db9e2b9628f90a33655f3102c94108b59c0348cc
base=docker.io/vllm/vllm@sha256:3cb773d23f063afa86291ef75773cdd486154ddea94c213300f4ed7cc42b7af1
[[ $(git -C "$staging/inkling" rev-parse HEAD) == "$ref" ]]
[[ -z $(git -C "$staging/inkling" status --porcelain) ]]
tree="$staging/inkling/vllm_0.34.0_inkling"
# The repository is immutable and was reviewed for the version variables.
source "$tree/VERSIONS"
printf '%s  %s\n' 6d8675de3af5ba663cb5bf47cc40e175fafcf40632465bfc24edd98151982fd8 \
  "$staging/source/$VLLM_SOURCE_TARBALL" | sha256sum -c -
(
  cd "$staging/wheels"
  printf '%s  %s\n' "$XGRAMMAR_WHEEL_SHA256" "$XGRAMMAR_WHEEL" \
    "$COMPRESSED_TENSORS_WHEEL_SHA256" "$COMPRESSED_TENSORS_WHEEL" \
    "$TENSORIZER_WHEEL_SHA256" "$TENSORIZER_WHEEL" "$TBLIB_WHEEL_SHA256" "$TBLIB_WHEEL" | sha256sum -c -
)
docker image inspect "$base" > /dev/null
docker build --network none \
  --build-context "vllmsrc=$staging/source" --build-context "wheels=$staging/wheels" \
  --build-arg BASE_IMAGE="$base" --build-arg VLLM_SOURCE_SHA="$VLLM_SOURCE_SHA" \
  --build-arg VLLM_SOURCE_TARBALL="$VLLM_SOURCE_TARBALL" --build-arg VLLM_TREE_SHA="$VLLM_TREE_SHA" \
  --build-arg TRITON_KERNELS_PIN="$TRITON_KERNELS_PIN" --build-arg TRITON_KERNELS_SHA256="$TRITON_KERNELS_SHA256" \
  --build-arg VLLM_VERSION_OVERRIDE="$VLLM_VERSION_OVERRIDE" --build-arg FORK_TAG="$FORK_TAG" \
  --build-arg MAX_JOBS="$BUILD_MAX_JOBS" -t "$IMAGE_TAG" "$tree"
docker run --rm --network none --entrypoint bash "$IMAGE_TAG" /tests/t0-static.sh
docker run --rm --network none --entrypoint bash "$IMAGE_TAG" /tests/t1-cpu.sh
docker image inspect --format '{{.Id}}' "$IMAGE_TAG" > "$staging/inkling-image-id"
printf 'Use checkout %s for the mounted campaign runner\n' "$root"
