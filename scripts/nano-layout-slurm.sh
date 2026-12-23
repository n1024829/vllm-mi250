#!/usr/bin/env bash
# Invoke inside one allocated Slurm step. This script never submits a job.
set -euo pipefail
umask 077
[[ $# == 1 && ( $1 == check || $1 == run ) ]] || { echo 'Expected check or run' >&2; exit 2; }
mode=$1
: "${SIF:?}" "${SIF_SHA256:?}" "${MODEL:?}" "${BUNDLE:?}" "${BUNDLE_SHA256:?}" "${SCRATCH:?}" "${DRIVER_COMMIT:?}"
[[ $BUNDLE_SHA256 =~ ^[a-f0-9]{64}$ && $DRIVER_COMMIT =~ ^[a-f0-9]{40}$ ]]
[[ $(git rev-parse HEAD) == "$DRIVER_COMMIT" && -z $(git status --porcelain) ]]
[[ $(sha256sum "$BUNDLE/bundle.json" | cut -d' ' -f1) == "$BUNDLE_SHA256" ]]
[[ -f $SIF && -d $SCRATCH && -f $MODEL/config.json && -f $MODEL/tekken.json ]]
[[ $SIF_SHA256 =~ ^[a-f0-9]{64}$ && $(sha256sum "$SIF" | cut -d' ' -f1) == "$SIF_SHA256" ]]
opts=(--cleanenv --pwd /driver --bind "$PWD/scripts:/driver/scripts:ro" --bind "$MODEL:/models:ro"
      --bind "$MODEL/config.json:/nano-tokenizer/config.json:ro"
      --bind "$MODEL/tekken.json:/nano-tokenizer/tekken.json:ro" --bind "$BUNDLE:/bundle:ro")
args=("$mode" /models /bundle "$BUNDLE_SHA256")
if [[ $mode == run ]]; then
    : "${SLURM_JOB_ID:?}" "${RUN_ID:?}"
    stop=${SLURM_JOB_END_TIME:-${STOP_EPOCH:?}}
    [[ $RUN_ID =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$ && $stop =~ ^[0-9]{10}$ ]]
    [[ ! -e "$SCRATCH/$RUN_ID" ]]
    opts+=(--rocm --env "SLURM_JOB_ID=$SLURM_JOB_ID" --env "M225_IMAGE=$SIF_SHA256")
    for key in ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES; do
        if [[ -v $key ]]; then opts+=(--env "$key=${!key}"); fi
    done
    args+=(--out "/scratch/$RUN_ID" --approved-run "$RUN_ID" --commit "$DRIVER_COMMIT" --stop-epoch "$stop")
else
    opts+=(--env VLLM_TARGET_DEVICE=cpu,VLLM_CDNA2_ENABLE=0)
fi
cache=$(mktemp -d "$SCRATCH/m225-cache.XXXXXXXX")
opts+=(--bind "$SCRATCH:/scratch" --bind "$cache:/cache"
       --env TRITON_CACHE_DIR=/cache/triton,TORCHINDUCTOR_CACHE_DIR=/cache/inductor
       --env VLLM_CACHE_ROOT=/cache/vllm,HF_HOME=/cache/hf,TMPDIR=/cache
       --env OMP_NUM_THREADS=2,MKL_NUM_THREADS=2,OPENBLAS_NUM_THREADS=1)
exec apptainer exec "${opts[@]}" "$SIF" python -B -u -m scripts.nano_layout "${args[@]}"
