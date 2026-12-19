#!/usr/bin/env bash
# Shipped as run.sh in the offline bundle. No rental, download or network.
set -euo pipefail
[[ $# == 3 && $1 == --run ]] || { echo 'Usage: bash run.sh --run MODEL_DIR NEW_RESULTS_DIR' >&2; exit 2; }
job=$(cd "$(dirname "$0")" && pwd -P)
model=$(realpath -e -- "$2")
out=$(realpath -m -- "$3")
[[ -f $model/mtp.safetensors && -f $model/model-00001-of-00001.safetensors ]]
[[ $out != "$model" && $out != "$model/"* && $out != "$job" && $out != "$job/"* ]]
(cd "$job" && sha256sum --quiet -c SHA256SUMS)
umask 077
mkdir -- "$out"
exec docker run --rm --init --pull never --network none --shm-size 8g \
  --device /dev/kfd --device /dev/dri --workdir /job \
  --mount "type=bind,src=$job,dst=/job,readonly" \
  --mount "type=bind,src=$model,dst=/model,readonly" \
  --mount "type=bind,src=$out,dst=/results" \
  -e PYTHONPATH=/job/site -e PYTHONDONTWRITEBYTECODE=1 -e CDNA2_INKLING=1 -e VLLM_PLUGINS=cdna2 \
  -e ROCR_VISIBLE_DEVICES=0 -e VLLM_ROCM_USE_AITER=0 -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
  -e VLLM_USE_RUST_FRONTEND=0 -e VLLM_SERVER_DEV_MODE=0 \
  --entrypoint python3 "$(cat "$job/image")" -u -m scripts.mini_final --live
