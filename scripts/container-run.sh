#!/usr/bin/env bash
set -euo pipefail
image=${VLLM_CDNA2_IMAGE:-vllm-cdna2:0.2.0}
opts=(--rm --ipc=host)
if [[ ${1:-} == --cpu ]]; then
  shift
  opts+=(--entrypoint python -e VLLM_CDNA2_ENABLE=0 -e VLLM_TARGET_DEVICE=cpu)
else
  opts+=(--device=/dev/kfd --device=/dev/dri)
  case ${1:-} in
    --smoke-gpu)
      shift
      opts+=(--entrypoint python)
      set -- /opt/cdna2/smoke.py --gpu "$@"
      ;;
    --python)
      shift
      opts+=(--entrypoint python)
      if [[ -n ${WEIGHTS:-} ]]; then opts+=(-v "$WEIGHTS:/models:ro"); fi
      if [[ ${1:-} == -m && ${2:-} == pytest ]]; then
        root=$(cd "$(dirname "$0")/.." && pwd)
        opts+=(-v "$root/tests:/work/tests:ro" -v "$root/pyproject.toml:/work/pyproject.toml:ro" -w /work)
      fi
      ;;
    *)
      : "${WEIGHTS:?Set WEIGHTS to the local model directory}"
      opts+=(-v "$WEIGHTS:/models:ro" -p 127.0.0.1:8000:8000)
      ;;
  esac
  opts+=(-e "VLLM_CDNA2_ENABLE=${VLLM_CDNA2_ENABLE:-1}")
fi
opts+=(-e "VLLM_CDNA2_PROFILE=${VLLM_CDNA2_PROFILE:-default}")
for key in VLLM_CDNA2_NANO VLLM_CDNA2_NANO_4K ATEN_CPU_CAPABILITY VLLM_CDNA2_FUSION VLLM_CDNA2_DSPARK_FUSION ROCR_VISIBLE_DEVICES; do
  if [[ -n ${!key:-} ]]; then opts+=(-e "$key"); fi
done
exec docker run "${opts[@]}" "$image" "$@"
