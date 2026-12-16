#!/usr/bin/env bash
# Separately admitted MI210 diagnostic. Never launched by the decode queue.
set -euo pipefail
source "$(dirname "$0")/runtime.sh"
cd "$root"
[[ $# -ge 4 && $1 == --execute ]] || { echo '--execute control-build checkpoint new-results [--capture [counters...]]' >&2; exit 2; }
control=$(realpath -e "$2")
model=$(realpath -e "$3")
dest=$(realpath -m "$4")
shift 4
[[ -f "$control/build.json" && -d "$control/site" && -d "$model" && ! -e "$dest" ]] || exit 2
entry=python3
flags=()
capture=()
if (($#)); then
    [[ $1 == --capture ]] || exit 2
    shift
    capture=(--capture)
    entry=rocprofv3
    flags=(--kernel-trace -d /results/profile --output-format csv)
    if (($#)); then
        for pmc in "$@"; do [[ $pmc =~ ^[a-zA-Z][a-zA-Z0-9_]*$ ]] || exit 2; done
        flags+=(--pmc "$@")
    fi
    flags+=(-- python3)
fi
mkdir -m 700 "$dest"
exec docker run --rm --init --pull never --network none --shm-size 8g -w /workspace \
    --mount "type=bind,src=$root/scripts,dst=/workspace/scripts,readonly" \
    --mount "type=bind,src=$root/cdna2,dst=/workspace/cdna2,readonly" \
    --mount "type=bind,src=$control,dst=/control,readonly" \
    --mount "type=bind,src=$model,dst=/model,readonly" \
    --mount "type=bind,src=$dest,dst=/results" \
    --device /dev/kfd --device /dev/dri -e ROCR_VISIBLE_DEVICES=0 \
    -e VLLM_PLUGINS=cdna2 -e CDNA2_INKLING=1 -e VLLM_ROCM_USE_AITER=0 \
    -e PYTHONPATH=/workspace:/control/site -e PYTHONDONTWRITEBYTECODE=1 \
    -e HF_HUB_OFFLINE=1 -e VLLM_NO_USAGE_STATS=1 -e OMP_NUM_THREADS=1 \
    --entrypoint "$entry" "$(lock_value stock_image)" "${flags[@]}" -B -m scripts.expert_device \
    --execute --site /control/site --checkpoint /model --output /results/loaders "${capture[@]}"
