#!/usr/bin/env bash
# Run only on an already supervised, dedicated host. The outer job owns the deadline.
set -euo pipefail
[[ $# == 4 ]] || exit 2
mode=$1
tree=$(realpath -e "$2")
image=$3
evidence=$(realpath -e "$4")
[[ $image =~ ^sha256:[0-9a-f]{64}$ && -d $evidence ]] || exit 2
unset WEIGHTS VLLM_CDNA2_NANO VLLM_CDNA2_NANO_4K VLLM_CDNA2_FUSION VLLM_CDNA2_DSPARK_FUSION
export VLLM_CDNA2_IMAGE="$image" VLLM_CDNA2_ENABLE=1 ROCR_VISIBLE_DEVICES=0 ATEN_CPU_CAPABILITY=avx2
# The host supplies a fixed cutoff including setup. Only yield between successful processes.
step() {
    local name=$1 now
    shift
    if [[ -n ${MI210_WORK_END:-} ]]; then
        [[ "$MI210_WORK_END" =~ ^[1-9][0-9]{9}$ ]] || exit 2
        now=$(date +%s)
        (( now < MI210_WORK_END )) || exit 2
        if (( MI210_WORK_END - now < 270 )); then
            printf 'yield %s %s\n' "$name" "$now" >> "$evidence/steps.log"
            exit 75
        fi
    fi
    printf 'begin %s %s\n' "$name" "$(date +%s)" >> "$evidence/steps.log"
    "$@"
    printf 'done %s %s\n' "$name" "$(date +%s)" >> "$evidence/steps.log"
}
case "$mode" in
  approved-docker)
    # Keep the matching wrapper intact. Add only containment options to docker run.
    mkdir "$evidence/bin"
    export MI210_DOCKER
    MI210_DOCKER=$(command -v docker)
    cat > "$evidence/bin/docker" <<'SH'
#!/usr/bin/env bash
set -euo pipefail
[[ $1 == run ]] || exit 2
shift
for arg in "$@"; do
    # After the image, -p is a pytest plugin argument, not a published port.
    if [[ "$arg" == "$VLLM_CDNA2_IMAGE" ]]; then break; fi
    case "$arg" in -p|--publish*|--network*|*:/models*) exit 2 ;; esac
done
exec "$MI210_DOCKER" run --pull never --network none -e HF_HUB_OFFLINE=1 "$@"
SH
    chmod 700 "$evidence/bin/docker"
    export PATH="$evidence/bin:$PATH"
    wrapper="$tree/scripts/container-run.sh"
    for profile in default untuned untuned default; do
        export VLLM_CDNA2_PROFILE=$profile
        step "smoke-$profile" bash "$wrapper" --smoke-gpu
        step "verify-$profile" bash "$wrapper" --python -c '
import sys,torch
from vllm_cdna2 import plugin,runtime
devices=plugin.capability(torch)
if len(devices)!=1 or not devices[0]["supported"] or runtime.profile().tuned!=(sys.argv[1]=="default"):
    raise RuntimeError("Wrong profile or device")
print("Device verified",sys.argv[1],devices)
' "$profile"
    done
    step plugin bash "$wrapper" --python -m pytest -p no:cacheprovider --tier gpu -q tests/gpu/test_device.py::test_plugin_kernels
    ;;
  approved-attention)
    scripts=$(cd "$(dirname "$0")" && pwd)
    opts=(--rm --pull never --network none --device=/dev/kfd --device=/dev/dri --entrypoint python
          -e HF_HUB_OFFLINE=1 -e VLLM_CDNA2_ENABLE=1 -e ATEN_CPU_CAPABILITY=avx2 -e ROCR_VISIBLE_DEVICES=0
          -v "$scripts:/probes:ro" -v "$tree/tests:/work/tests:ro" -v "$tree/pyproject.toml:/work/pyproject.toml:ro" -w /work)
    step switches docker run "${opts[@]}" "$image" -B /probes/mi210_profiles.py --approved switches
    step attention docker run "${opts[@]}" "$image" -B -m pytest -p no:cacheprovider --tier gpu -q tests/gpu/test_attention.py
    ;;
  *) exit 2 ;;
esac
