#!/usr/bin/env bash
# M1.5. Submit with sbatch from a clean checkout of the recorded draft head.
set -euo pipefail
umask 077
: "${SLURM_JOB_ID:?}" "${HEAD_SHA:?}" "${WEIGHTS:?}" "${SIF:?}" "${SCRATCH:?}"
[[ ${SLURM_JOB_PARTITION:-} == MI210 || ${SLURM_JOB_PARTITION:-} == MI250 ]]
[[ $(git rev-parse HEAD) == "$HEAD_SHA" ]]
dirty=$(git status --porcelain)
[[ -z $dirty ]]
work="$SCRATCH/sampler-$SLURM_JOB_ID"
mkdir -m 700 "$work"
printf 'Mini M1.5 %s job %s on %s\n' "$HEAD_SHA" "$SLURM_JOB_ID" "$SLURM_JOB_PARTITION"
sha256sum "$SIF"
binds=("$PWD:/study:ro" "$WEIGHTS:/model:ro" "$work:/scratch")
: "${APPLICATIONS:?path to rendered Mini applications JSON}"
binds+=("$APPLICATIONS:/scratch/applications.json:ro")
profile=/scratch/applications.json
# Use the image's pytest if present, otherwise supply offline test wheels.
if [[ -n ${TEST_WHEELS:-} ]]; then binds+=("$TEST_WHEELS:/wheels:ro"); fi
args=(--rocm --cleanenv --pwd /study)
for bind in "${binds[@]}"; do args+=(--bind "$bind"); done
for key in ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
    if [[ -v $key ]]; then args+=(--env "$key=${!key}"); fi
done
apptainer exec "${args[@]}" --env "SLURM_JOB_ID=$SLURM_JOB_ID,SLURM_JOB_PARTITION=$SLURM_JOB_PARTITION" \
    "$SIF" bash -seu -- "$profile" <<'RUN'
export TRITON_CACHE_DIR=/scratch/triton TORCHINDUCTOR_CACHE_DIR=/scratch/inductor
export VLLM_CACHE_ROOT=/scratch/vllm HF_HOME=/scratch/hf HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 VLLM_NO_USAGE_STATS=1
python -c 'import torch; from vllm_cdna2.plugin import capability; from vllm_cdna2 import runtime
(d,) = capability(torch)
if not d["supported"] or runtime.check_version()!=runtime.rocm_build(): raise SystemExit("Expected pinned gfx90a")'
if ! python -c "import pytest" 2>/dev/null; then
    python -m pip install --no-index --find-links /wheels --target /scratch/test-deps pytest
    export PYTHONPATH=/scratch/test-deps
fi
tests=(tests/gpu/test_mini_sampling.py tests/gpu/test_dspark.py::test_mini_draft_math
       tests/gpu/test_dspark.py::test_paged_context_and_noncause_block)
if [[ $SLURM_JOB_PARTITION == MI210 ]]; then
    tests+=(tests/gpu/test_dspark.py::test_mi210_draft_registration)
fi
python -c 'import sys; from pathlib import Path; from tests.helpers.mini_live_4k import applications; applications(Path(sys.argv[1]))' "$1"
python -m pytest --tier gpu -q -p no:cacheprovider "${tests[@]}"
python -m scripts.mini_sampler "$1" /scratch/evidence
RUN
echo "Mini M1.5 collection finished at $HEAD_SHA"
