#!/usr/bin/env bash
# M2.49/M2.59 synthetic Nano MXFP4 component qualification. No submission.
set -euo pipefail
umask 077

die() {
    echo "$*" >&2
    exit 2
}

: "${SLURM_JOB_ID:?Run through sbatch}" "${SLURM_JOB_PARTITION:?Run through sbatch}"
[[ $SLURM_JOB_PARTITION == MI210 ]] || die 'Expected MI210 allocation'
: "${HEAD_SHA:?}" "${SIF:?}" "${SIF_SHA256:?}" "${WHEEL:?}" "${WHEEL_SHA256:?}" "${SCRATCH:?}"
[[ $HEAD_SHA =~ ^[a-f0-9]{40}$ ]] || die 'Expected the full lowercase HEAD_SHA'
[[ $SIF_SHA256 =~ ^[a-f0-9]{64}$ ]] || die 'Expected a lowercase SIF_SHA256 digest'
[[ $WHEEL_SHA256 =~ ^[a-f0-9]{64}$ ]] || die 'Expected a lowercase WHEEL_SHA256 digest'
SIF=$(realpath -e "$SIF") || die 'Missing SIF'
WHEEL=$(realpath -e "$WHEEL") || die 'Missing wheel'
SCRATCH=$(realpath -e "$SCRATCH") || die 'Missing SCRATCH directory'
[[ -f $SIF && -r $SIF && -f $WHEEL && -r $WHEEL && -d $SCRATCH && -w $SCRATCH ]] ||
    die 'Need a readable SIF and wheel plus writable SCRATCH'
wheel_name=${WHEEL##*/}
[[ $wheel_name =~ ^vllm_cdna2-[a-zA-Z0-9_.-]+\.whl$ && $WHEEL != *[,:]* ]] || die 'Invalid wheel name'
[[ $(git rev-parse HEAD) == "$HEAD_SHA" ]] || die 'Checkout HEAD differs from HEAD_SHA'
[[ -z $(git status --porcelain) ]] || die 'Use a clean checkout'
[[ $(sha256sum "$SIF" | cut -d' ' -f1) == "$SIF_SHA256" ]] || die 'SIF digest mismatch'
[[ $(sha256sum "$WHEEL" | cut -d' ' -f1) == "$WHEEL_SHA256" ]] || die 'Wheel digest mismatch'
work="$SCRATCH/mxfp4-$SLURM_JOB_ID"
[[ ! -e $work ]] || die 'Scratch work directory already exists'
mkdir -m 700 "$work"
printf 'Nano MXFP4 component %s job %s on %s\n' "$HEAD_SHA" "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION"
printf 'SIF %s %s\n' "$SIF_SHA256" "$SIF"
printf 'Wheel %s %s\n' "$WHEEL_SHA256" "$wheel_name"
binds=("$PWD:/study:ro" "$work:/scratch" "$WHEEL:/wheel/$wheel_name:ro")
args=(--cleanenv --rocm --pwd /study)
for bind in "${binds[@]}"; do args+=(--bind "$bind"); done
for key in ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
    if [[ -v $key ]]; then args+=(--env "$key=${!key}"); fi
done
apptainer exec "${args[@]}" \
    --env "SLURM_JOB_ID=$SLURM_JOB_ID,SLURM_JOB_PARTITION=$SLURM_JOB_PARTITION,HEAD_SHA=$HEAD_SHA,SIF_SHA256=$SIF_SHA256,WHEEL=/wheel/$wheel_name,WHEEL_SHA256=$WHEEL_SHA256,GIT_CLEAN=1" \
    "$SIF" bash -seu -- "$wheel_name" <<'RUN'
wheel_name=$1
export TRITON_CACHE_DIR=/scratch/triton TORCHINDUCTOR_CACHE_DIR=/scratch/inductor
export VLLM_CACHE_ROOT=/scratch/vllm HF_HOME=/scratch/hf HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 VLLM_NO_USAGE_STATS=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python -m pip install --quiet --no-index --no-deps --no-compile --target /scratch/site "/wheel/$wheel_name"
export PYTHONPATH=/scratch/site
python - <<'PY'
import torch

from vllm_cdna2 import runtime
from vllm_cdna2.plugin import capability

devices = capability(torch)
if len(devices) != 1 or not devices[0]["supported"]:
    raise SystemExit("Expected one supported gfx90a device")
if "MI210" not in devices[0]["name"]:
    raise SystemExit("Expected an MI210 allocation")
if runtime.check_version() != runtime.rocm_build():
    raise SystemExit("vLLM runtime does not match the locked ROCm build")
PY
python -u /study/scripts/nano_mxfp4_qualify.py run /scratch/evidence
RUN
echo "Nano MXFP4 component qualification finished at $HEAD_SHA"
