#!/usr/bin/env bash
# Manually admitted local MI210 component check. Never part of offline rehearsal.
set -euo pipefail
source "$(dirname "$0")/runtime.sh"
cd "$root"
[[ $# -ge 5 ]] || { echo 'control-build checkpoint new-results w13-mode w2-mode [--capture [counters...]]' >&2; exit 2; }
control=$(realpath -e "$1")
model=$(realpath -e "$2")
dest=$(realpath -m "$3")
w13=$4
w2=$5
shift 5
for choice in "$w13" "$w2"; do
    case "$choice" in control|packed16|exact16) ;; *) exit 2 ;; esac
done
[[ -f "$control/build.json" && -d "$control/site" && -d "$model" && ! -e "$dest" ]] || exit 2
launch=(--entrypoint python3)
flags=()
if (($#)); then
    [[ $1 == --capture ]] || exit 2
    shift
    launch=(--entrypoint rocprofv3)
    flags=(--kernel-trace -d /results/profile --output-format csv)
    if (($#)); then
        for pmc in "$@"; do [[ $pmc =~ ^[a-zA-Z][a-zA-Z0-9_]*$ ]] || exit 2; done
        flags+=(--pmc "$@")
    fi
    flags+=(-- python3)
    set -- --capture
fi
mkdir "$dest"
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
    "${launch[@]}" "$(lock_value stock_image)" "${flags[@]}" scripts/mini_loader_device.py \
    --execute --site /control/site --checkpoint /model --output /results/loaders --w13 "$w13" --w2 "$w2" "$@"
