#!/usr/bin/env bash
# Local Docker entry point for an already provisioned host. Never starts or stops a VM.
set -euo pipefail
usage() {
    echo 'nano-4k.sh check|check-mini MODEL KIT MANIFEST_SHA256' >&2
    echo 'nano-4k.sh approved-run|approved-mini MODEL KIT MANIFEST_SHA256 EVIDENCE RUN_ID STOP_EPOCH' >&2
    echo 'nano-4k.sh approved-probe|approved-performance MODEL KIT MANIFEST_SHA256 EVIDENCE RUN_ID STOP_EPOCH STAGE_OR_CAMPAIGN' >&2
    exit 2
}
[[ $# -ge 4 ]] || usage
mode=$1
model=$(realpath -e "$2")
kit=$(realpath -e "$3")
checksum=$4
[[ -d $model && -d $kit && $checksum =~ ^[a-f0-9]{64}$ ]] || usage
[[ $(sha256sum "$kit/manifest.json" | cut -d' ' -f1) == "$checksum" ]] || exit 1
# Verify before pip sees the wheel. Never install extra files in the mount.
mapfile -t manifest < <(python3 - "$kit" <<'PY'
import hashlib,json,pathlib,sys
folder=pathlib.Path(sys.argv[1])
data=json.loads((folder/"manifest.json").read_bytes())
wheel=data["wheel"]
if not wheel.startswith("vllm_cdna2-") or not wheel.endswith(".whl") or pathlib.Path(wheel).name!=wheel:
    raise ValueError("Invalid wheel path")
if hashlib.sha256((folder/wheel).read_bytes()).hexdigest()!=data["files"][wheel]:
    raise ValueError("Wheel changed")
print(data["runtime"])
print(wheel)
PY
)
[[ ${#manifest[@]} == 2 ]] || exit 1
image=${manifest[0]}
[[ $image =~ ^docker.io/vllm/vllm@sha256:[a-f0-9]{64}$ ]] || exit 1
opts=(--rm --pull never --network none --entrypoint bash --shm-size 2g
      -e VLLM_CDNA2_ENABLE=0 -e VLLM_NO_USAGE_STATS=1 -e HF_HUB_OFFLINE=1
      -v "$model:/models:ro" -v "$kit:/kit:ro")
if [[ $mode != check-mini && $mode != approved-mini && $mode != approved-boundaries ]]; then
    opts+=(-v "$model/tekken.json:/nano-tokenizer/tekken.json:ro"
           -v "$model/config.json:/nano-tokenizer/config.json:ro")
fi
if [[ ( $mode == check || $mode == check-mini ) && $# == 4 ]]; then
    # Also permit the locally built project image on a CPU-only workstation.
    if ! docker image inspect "$image" >/dev/null 2>&1; then
        base=$(docker image inspect vllm-cdna2:0.2.0 --format '{{index .Config.Labels "org.opencontainers.image.base.digest"}}')
        [[ $base == "${image#*@}" ]] || exit 1
        image=vllm-cdna2:0.2.0
    fi
    if [[ $mode == check ]]; then opts+=(-e VLLM_CDNA2_NANO=1); fi
    opts+=(-e VLLM_TARGET_DEVICE=cpu -e ATEN_CPU_CAPABILITY=avx2
           -e VLLM_ENABLE_V1_MULTIPROCESSING=0 -e OMP_NUM_THREADS=1
           -e CUDA_VISIBLE_DEVICES= -e HIP_VISIBLE_DEVICES= -e ROCR_VISIBLE_DEVICES=)
    cmd=("$mode" /models /kit "$checksum")
    limit=1800
elif [[ ( ( $mode == approved-run || $mode == approved-mini || $mode == approved-boundaries ) && $# == 7 ) || ( ( $mode == approved-probe || $mode == approved-performance ) && $# == 8 ) ]]; then
    evidence=$(realpath -e "$5")
    id=$6
    stop=$7
    [[ -d $evidence && $id =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$ && ! -e $evidence/$id ]] || usage
    [[ $stop =~ ^[1-9][0-9]{9}$ ]] || usage
    now=$(date +%s)
    maximum=5400
    if [[ $mode == approved-performance ]]; then
        maximum=7200
        [[ $8 =~ ^(screen-all|(screen|qualify)-(graph|prefill|combined|conv|rms|wave|softmax|stack))$ ]] || usage
    fi
    (( stop > now + 780 && stop <= now + maximum )) || usage
    limit=$((stop - now - 240))
    opts+=(--device=/dev/kfd --device=/dev/dri -v "$evidence:/evidence:rw"
           --cidfile "$evidence/$id.cid")
    if [[ $mode == approved-mini || $mode == approved-boundaries ]]; then
        if [[ $mode == approved-boundaries ]]; then opts+=(-e MINI_BOUNDARIES=1); fi
        (( stop <= now + 1440 )) || usage
        opts+=(-e ROCR_VISIBLE_DEVICES=0 -e MINI_SESSION_ID="$id" -e VLLM_HOST_IP=127.0.0.1
               -e VLLM_CDNA2_NANO= -e VLLM_CDNA2_NANO_4K= -e VLLM_ENABLE_V1_MULTIPROCESSING=1)
        cmd=(mini /models /kit "$checksum" "/evidence/$id")
    else
        cmd=(run /models /kit "$checksum" "/evidence/$id" --approved-run "$id" --stop-epoch "$stop")
        if [[ $mode == approved-performance ]]; then cmd+=(--campaign "$8"); fi
        if [[ $mode == approved-probe ]]; then cmd+=(--focus "$8"); fi
    fi
    [[ ! -e $evidence/$id.cid ]] || exit 1
    cleanup() {
        if [[ -s $evidence/$id.cid ]]; then
            local cid
            cid=$(cat "$evidence/$id.cid")
            if [[ $cid =~ ^[a-f0-9]{64}$ ]]; then
                timeout 30 docker stop -t 10 "$cid" >/dev/null 2>&1 || true
            fi
        fi
    }
    trap cleanup EXIT
else
    usage
fi
timeout --foreground --kill-after=20 "$limit" docker run "${opts[@]}" "$image" -ec '
    python -m pip install --no-index --no-deps --force-reinstall "/kit/$1"
    shift
    exec python -u -m vllm_cdna2.models.mistral5_nano.run_4k "$@"
' bash "${manifest[1]}" "${cmd[@]}"
