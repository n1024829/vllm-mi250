#!/usr/bin/env bash
# No pull, no network, no checkpoint. Use a previously staged stock image.
set -euo pipefail
source "$(dirname "$0")/runtime.sh"
cd "$root"
site=$(realpath -e "${1:-staging/plugin/site}")
base=$(lock_value stock_image)
test -f "$site/cdna2_inkling/loop.py"
command -v docker >/dev/null || { echo "Missing Docker" >&2; exit 2; }
docker image inspect "$base" >/dev/null
args=(--rm --pull never --network none --entrypoint python3
      -e VLLM_USE_RUST_FRONTEND=0 -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1
      -e PYTHONPATH=/opt/cdna2 --mount "type=bind,src=$site,dst=/opt/cdna2,readonly")
device_args=()
if [[ ${2:-} == --gfx90a ]]; then
    test -c /dev/kfd && test -d /dev/dri || { echo "Missing ROCm devices" >&2; exit 2; }
    device_args=(--device /dev/kfd --device /dev/dri -e "ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-0}")
fi
timeout 180 docker run "${args[@]}" "${device_args[@]}" "$base" -c \
  'from cdna2.runtime import check_version; print(check_version()); import vllm; from cdna2.plugin import parse_profiles; print(parse_profiles())'
if [[ ${2:-} == --gfx90a ]]; then
    timeout 180 docker run "${args[@]}" "${device_args[@]}" -e VLLM_PLUGINS=cdna2 \
      -e CDNA2_INKLING=1 -e VLLM_ROCM_USE_AITER=0 "$base" -m cdna2.plugin
fi
