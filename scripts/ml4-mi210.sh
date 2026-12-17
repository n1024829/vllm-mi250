#!/usr/bin/env bash
# Standalone Mistral check. No plugin, queue, full checkpoint or network access.
set -euo pipefail
source "$(dirname "$0")/runtime.sh"
cd "$root"
usage() {
    echo "Usage: bash scripts/ml4-mi210.sh SAMPLES NEW_RESULT_DIR [--format mxfp4|nvfp4] [--benchmark] [--execute]" >&2
    exit 2
}
[[ $# -ge 2 ]] || usage
samples=$(realpath -e -- "$1")
out=$(realpath -m -- "$2")
[[ -d $samples && ! -e $out && ! -L $2 ]] || usage
shift 2
device=${ROCR_VISIBLE_DEVICES:-0}
[[ $device =~ ^[0-9]+$ ]] || usage
execute=no
extra=()
format=mxfp4
while (( $# )); do
    case "$1" in
        --format) [[ ${2:-} == mxfp4 || ${2:-} == nvfp4 ]] || usage
                  format=$2; shift ;;
        --execute) execute=yes ;;
        --benchmark) extra=(--benchmark) ;;
        *) usage ;;
    esac
    shift
done
python3 -B -m cdna2.ml4 "$samples" --format "$format"
image=$(lock_value stock_image)
cmd=(docker run --rm --init --pull never --network none --shm-size 8g -w /workspace
     --device /dev/kfd --device /dev/dri -e "ROCR_VISIBLE_DEVICES=$device"
     --mount "type=bind,src=$root/cdna2,dst=/workspace/cdna2,readonly"
     --mount "type=bind,src=$samples,dst=/samples,readonly"
     --mount "type=bind,src=$out,dst=/results"
     -e PYTHONPATH=/workspace -e PYTHONDONTWRITEBYTECODE=1 -e HF_HUB_OFFLINE=1
     -e VLLM_NO_USAGE_STATS=1 -e VLLM_ROCM_USE_AITER=0
     --entrypoint python3 "$image" -m cdna2.ml4_probe /results/report.json
     --samples /samples --format "$format" --device gfx90a "${extra[@]}")
if [[ $execute == no ]]; then
    printf 'Plan only. Add --execute to run.\n'
    printf '%q ' "${cmd[@]}"
    printf '\n'
    exit 0
fi
mkdir -p -- "$(dirname "$out")"
mkdir -- "$out"
exec "${cmd[@]}"
