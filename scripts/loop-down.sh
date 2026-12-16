#!/usr/bin/env bash
# Isolated component only. No serving changes.
set -euo pipefail
source "$(dirname "$0")/runtime.sh"
cd "$root"
[[ $# == 4 && $1 == --execute ]] || {
    echo 'usage: bash scripts/loop-down.sh --execute parity-build mini-checkpoint new-results' >&2
    exit 2
}
control=$(realpath -e "$2")
model=$(realpath -e "$3")
out=$(realpath -m "$4")
[[ -f "$control/build.json" && -d "$control/site" && -f "$model/config.json" && ! -e "$out" ]] || exit 2
mkdir "$out"
flags=()
if [[ ${MI_JOB:-} == loop-down && $out == "${DECODE_RESULTS:-}/device" ]]; then
    flags+=(--admitted)
fi
exec docker run --rm --init --pull never --network none --shm-size 8g -w /workspace \
    --mount "type=bind,src=$root/scripts,dst=/workspace/scripts,readonly" \
    --mount "type=bind,src=$root/cdna2,dst=/workspace/cdna2,readonly" \
    --mount "type=bind,src=$control,dst=/control,readonly" \
    --mount "type=bind,src=$model,dst=/model,readonly" \
    --mount "type=bind,src=$out,dst=/results" \
    --device /dev/kfd --device /dev/dri -e ROCR_VISIBLE_DEVICES=0 \
    -e PYTHONPATH=/workspace:/control/site -e PYTHONDONTWRITEBYTECODE=1 \
    -e VLLM_PLUGINS=cdna2 -e CDNA2_INKLING=1 -e VLLM_ROCM_USE_AITER=0 \
    -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e OMP_NUM_THREADS=1 \
    --entrypoint python3 "$(lock_value stock_image)" -B -m scripts.loop_down_device \
    --execute /control/site /model /results/controller "${flags[@]}"
