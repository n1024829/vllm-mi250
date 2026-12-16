#!/usr/bin/env bash
# One sealed component in the same labelled, isolated stock container as the fixed checks.
set -euo pipefail
source "$(dirname "$0")/../runtime.sh"
cd "$root"
[[ $# == 1 && $1 =~ ^[0-9]+$ && $MI_JOB =~ ^prefetch-(512|256)$ && $ROCR_VISIBLE_DEVICES == 0 ]]
[[ -z ${INKLING2_MINI_CHECKPOINT:-} && -z ${INKLING2_DSPARK_CHECKPOINT:-} ]]
out=$(realpath -e "$CDNA2_RESULTS")
exec docker run --rm --init --pull never --network none --shm-size 8g -w /bench \
    --device /dev/kfd --device /dev/dri -e ROCR_VISIBLE_DEVICES=0 \
    --mount "type=bind,src=$root/scripts/prefetch_payload,dst=/bench,readonly" \
    --mount "type=bind,src=$out,dst=/results" \
    -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 \
    --entrypoint python3 "$(lock_value stock_image)" prefetch_bench.py \
    --execute "$1" --pairs 12 --output "/results/$1.json"
