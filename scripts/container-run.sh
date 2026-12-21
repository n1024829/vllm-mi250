#!/usr/bin/env bash
set -euo pipefail
image=${VLLM_CDNA2_IMAGE:-vllm-cdna2:0.2.0}
opts=(--rm --ipc=host)
if [[ ${1:-} == --cpu ]]; then
  shift
  opts+=(--entrypoint python -e VLLM_CDNA2_ENABLE=0 -e VLLM_TARGET_DEVICE=cpu)
else
  : "${WEIGHTS:?Set WEIGHTS to the local model directory}"
  opts+=(--device=/dev/kfd --device=/dev/dri -v "$WEIGHTS:/models:ro" -p 127.0.0.1:8000:8000)
  opts+=(-e "VLLM_CDNA2_ENABLE=${VLLM_CDNA2_ENABLE:-1}")
fi
opts+=(-e "VLLM_CDNA2_PROFILE=${VLLM_CDNA2_PROFILE:-default}")
for key in VLLM_CDNA2_NANO VLLM_CDNA2_NANO_4K ATEN_CPU_CAPABILITY VLLM_CDNA2_FUSION VLLM_CDNA2_DSPARK_FUSION ROCR_VISIBLE_DEVICES; do
  if [[ -n ${!key:-} ]]; then opts+=(-e "$key"); fi
done
exec docker run "${opts[@]}" "$image" "$@"
