#!/usr/bin/env bash
# M2.12 isolated synthetic Nano expert qualification. Submit from a clean checkout of the recorded head.
set -euo pipefail
umask 077

die() {
    echo "$*" >&2
    exit 2
}

: "${SLURM_JOB_ID:?Run through sbatch}" "${SLURM_JOB_PARTITION:?Run through sbatch}"
[[ $SLURM_JOB_PARTITION == MI210 || $SLURM_JOB_PARTITION == MI250 ]] || die 'Expected MI210 or MI250 allocation'
: "${HEAD_SHA:?}" "${SIF:?}" "${SIF_SHA256:?}" "${SCRATCH:?}"
[[ $HEAD_SHA =~ ^[a-f0-9]{40}$ ]] || die 'Expected the full lowercase HEAD_SHA'
[[ $SIF_SHA256 =~ ^[a-f0-9]{64}$ ]] || die 'Expected a lowercase SIF_SHA256 digest'
SIF=$(realpath -e "$SIF") || die 'Missing SIF'
SCRATCH=$(realpath -e "$SCRATCH") || die 'Missing SCRATCH directory'
[[ -f $SIF && -r $SIF && -d $SCRATCH && -w $SCRATCH ]] || die 'Need a readable SIF and writable SCRATCH'
[[ $(git rev-parse HEAD) == "$HEAD_SHA" ]] || die 'Checkout HEAD differs from HEAD_SHA'
[[ -z $(git status --porcelain) ]] || die 'Use a clean checkout'
sif_sha=$(sha256sum "$SIF" | cut -d' ' -f1)
[[ $sif_sha == "$SIF_SHA256" ]] || die 'SIF digest mismatch'
work="$SCRATCH/expert-$SLURM_JOB_ID"
[[ ! -e $work ]] || die 'Scratch work directory already exists'
mkdir -m 700 "$work"
printf 'Nano M2.12 %s job %s on %s\n' "$HEAD_SHA" "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION"
printf 'SIF %s %s\n' "$sif_sha" "$SIF"
binds=("$PWD:/study:ro" "$work:/scratch")
args=(--rocm --cleanenv --pwd /study)
for bind in "${binds[@]}"; do args+=(--bind "$bind"); done
for key in ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
    if [[ -v $key ]]; then args+=(--env "$key=${!key}"); fi
done
apptainer exec "${args[@]}" \
    --env "SLURM_JOB_ID=$SLURM_JOB_ID,SLURM_JOB_PARTITION=$SLURM_JOB_PARTITION,HEAD_SHA=$HEAD_SHA,SIF_SHA256=$SIF_SHA256" \
    "$SIF" bash -seu <<'RUN'
export TRITON_CACHE_DIR=/scratch/triton TORCHINDUCTOR_CACHE_DIR=/scratch/inductor
export VLLM_CACHE_ROOT=/scratch/vllm HF_HOME=/scratch/hf HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 VLLM_NO_USAGE_STATS=1
python - <<'PY'
import torch

from vllm_cdna2 import runtime
from vllm_cdna2.plugin import capability

devices = capability(torch)
if len(devices) != 1 or not devices[0]["supported"]:
    raise SystemExit("Expected one supported gfx90a device")
if "MI210" not in devices[0]["name"] and "MI250" not in devices[0]["name"]:
    raise SystemExit("Expected an MI210 or MI250 allocation")
if runtime.check_version() != runtime.rocm_build():
    raise SystemExit("vLLM runtime does not match the locked ROCm build")
PY
python /study/scripts/nano_expert_qualification.py /scratch/evidence
RUN
echo "Nano M2.12 qualification finished at $HEAD_SHA"
