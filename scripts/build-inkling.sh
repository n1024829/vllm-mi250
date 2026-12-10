#!/usr/bin/env bash
# Run on a Linux Docker host with the pinned base image and staged dependencies.
set -euo pipefail
: "${1:?Usage: bash scripts/build-inkling.sh /path/to/staging}"
staging=$(realpath "$1")
source "$(dirname "$0")/runtime.sh"
ref=$(lock_value inkling_revision)
base=$(lock_value legacy_base)
[[ $(git -C "$staging/inkling" rev-parse HEAD) == "$ref" ]]
[[ -z $(git -C "$staging/inkling" status --porcelain) ]]
tree="$staging/inkling/$(lock_value inkling_tree)"
# The repository is immutable and was reviewed for the version variables.
source "$tree/VERSIONS"
[[ "$VLLM_SOURCE_SHA" == "$(lock_value source)" && "$VLLM_TREE_SHA" == "$(lock_value patched_tree)" ]]
[[ "$IMAGE_TAG" == "$(lock_value inkling_tag)" ]]
printf '%s  %s\n' "$(lock_value source_tar_sha256)" \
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
docker run --rm --network none --entrypoint bash "$IMAGE_TAG" /usr/local/bin/inkling-verify
docker run --rm --network none --entrypoint bash "$IMAGE_TAG" /tests/t1-cpu.sh
docker image inspect --format '{{.Id}}' "$IMAGE_TAG" > "$staging/inkling-image-id"
printf 'Use checkout %s for the mounted campaign runner\n' "$root"
