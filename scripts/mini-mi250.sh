#!/usr/bin/env bash
# MI250 Phase 1 Slurm batch payload only. No submission or retry logic.
#
# Usage:
#   bash scripts/mini-mi250.sh inventory
#
# Run from a clean checkout at HEAD_SHA. Required environment:
#   HEAD_SHA       full 40-hex commit whose git archive is SOURCE_TAR
#   SOURCE_TAR     git archive tar containing the pinned checkout
#   SOURCE_SHA256  SHA-256 of SOURCE_TAR
#   SIF            pinned runtime SIF image
#   SIF_SHA256     SHA-256 of SIF
#   WHEEL          pinned vllm_cdna2 wheel
#   WHEEL_SHA256   SHA-256 of WHEEL
#   WEIGHTS        verified Mini/MTP snapshot directory (mounted read-only)
#   ATTEMPT_ROOT   existing writable private root for fresh attempt directories
#
# The payload verifies the allocation, archived commit, artifact digests and
# clean source; creates $ATTEMPT_ROOT/$SLURM_JOB_ID/{evidence,scratch,run.log};
# mounts only read-only source/model/wheel plus writable scratch/evidence; and
# runs the offline inventory runner. Review the wrapper attempt with:
#   python -m scripts.mini_mi250 review --attempt "$ATTEMPT_ROOT/$SLURM_JOB_ID"
# Optional Slurm accounting JSON (slurm-accounting.json, sacct.json or
# accounting.json) is discovered beside run.log or inside evidence/.
# Later gates extend the single case arm.
set -euo pipefail
umask 077

die() {
    echo "$*" >&2
    exit 2
}

[[ $# == 1 ]] || die 'Usage: mini-mi250.sh inventory'
gate=$1
case "$gate" in
inventory) ;;
*) die 'Unsupported MI250 gate; expected inventory' ;;
esac

for name in HEAD_SHA SOURCE_TAR SOURCE_SHA256 SIF SIF_SHA256 WHEEL WHEEL_SHA256 WEIGHTS ATTEMPT_ROOT; do
    [[ -n ${!name:-} ]] || die "Set $name"
done
[[ $HEAD_SHA =~ ^[0-9a-f]{40}$ ]] || die 'Invalid HEAD_SHA'
[[ $SOURCE_SHA256 =~ ^[0-9a-f]{64}$ && $SIF_SHA256 =~ ^[0-9a-f]{64}$ &&
    $WHEEL_SHA256 =~ ^[0-9a-f]{64}$ ]] || die 'Invalid artifact digest'

[[ ${SLURM_JOB_ID:-} =~ ^[1-9][0-9]*$ && ${SLURM_JOB_PARTITION:-} == MI250 ]] ||
    die 'Expected an allocated MI250 Slurm job'
[[ ${SLURM_JOB_NUM_NODES:-} == 1 ]] || die 'Expected one allocated node'
if [[ -v SLURM_NNODES && $SLURM_NNODES != 1 ]]; then
    die 'Inconsistent node count'
fi
node=$(hostname -s)
[[ $node == electra018 ]] || die 'Expected electra018 host'
if [[ -v SLURMD_NODENAME && $SLURMD_NODENAME != electra018 ]]; then
    die 'Expected electra018 Slurm node'
fi
[[ ${SLURM_GPUS_ON_NODE:-} == 8 && ${SLURM_JOB_GPUS:-} == 0,1,2,3,4,5,6,7 ]] ||
    die 'Expected eight allocated GPUs'
for key in SLURM_STEP_GPUS ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
    if [[ -v $key && ${!key} != 0,1,2,3,4,5,6,7 ]]; then
        die "Ambiguous or narrowed $key mask"
    fi
done

command -v git >/dev/null || die 'Missing git'
[[ $(git rev-parse HEAD) == "$HEAD_SHA" ]] || die 'Checkout HEAD differs from HEAD_SHA'
[[ -z $(git status --porcelain) ]] || die 'Use a clean checkout'
git show "$HEAD_SHA:scripts/mini-mi250.sh" | cmp -s - "$0" || die 'Worker script differs from pinned commit'

source_tar=$(realpath -e "$SOURCE_TAR") || die 'Missing source archive'
sif=$(realpath -e "$SIF") || die 'Missing SIF'
wheel=$(realpath -e "$WHEEL") || die 'Missing wheel'
weights=$(realpath -e "$WEIGHTS") || die 'Missing weights directory'
attempt_root=$(realpath -e "$ATTEMPT_ROOT") || die 'Missing attempt root'
[[ -f $source_tar && -f $sif && -f $wheel && -d $weights && -d $attempt_root && -w $attempt_root ]] ||
    die 'Need readable source/SIF/wheel/weights and writable attempt root'
wheel_name=${wheel##*/}
[[ $wheel_name =~ ^vllm_cdna2-[a-zA-Z0-9_.-]+\.whl$ ]] || die 'Invalid wheel name'
for path in "$source_tar" "$sif" "$wheel" "$weights" "$attempt_root"; do
    [[ $path != *[,:]* ]] || die 'Artifact path contains a bind separator'
done

[[ $(sha256sum <"$source_tar") == "$SOURCE_SHA256  -" ]] || die 'Source archive digest mismatch'
[[ $(git get-tar-commit-id <"$source_tar") == "$HEAD_SHA" ]] || die 'Unexpected archived commit'
[[ $(sha256sum <"$sif") == "$SIF_SHA256  -" ]] || die 'SIF digest mismatch'
[[ $(sha256sum <"$wheel") == "$WHEEL_SHA256  -" ]] || die 'Wheel digest mismatch'

[[ -d /home/software/tools/apptainer/1.5.0/bin ]] &&
    export PATH="/home/software/tools/apptainer/1.5.0/bin:$PATH"
command -v apptainer >/dev/null || die 'Missing apptainer'
export TMPDIR=/tmp APPTAINER_TMPDIR=/tmp

attempt="$attempt_root/$SLURM_JOB_ID"
[[ ! -e $attempt ]] || die 'Attempt directory already exists'
mkdir -m 700 "$attempt"
scratch="$attempt/scratch"
evidence="$attempt/evidence"
mkdir -m 700 "$scratch" "$evidence"
for path in "$attempt" "$scratch" "$evidence"; do
    [[ $path != *[,:]* ]] || die 'Attempt path contains a bind separator'
done
log="$attempt/run.log"

{
    echo "MI250 gate $gate job $SLURM_JOB_ID partition $SLURM_JOB_PARTITION host $node"
    echo "commit $HEAD_SHA source $SOURCE_SHA256"
    echo "SIF $SIF_SHA256 $sif"
    echo "wheel $WHEEL_SHA256 $wheel_name"
    echo "model $weights"
} | tee "$log"

opts=(--cleanenv --rocm --no-home --net --network none --pwd /scratch
    -B "$source_tar:/source.tar:ro"
    -B "$weights:/model:ro"
    -B "$wheel:/wheel/$wheel_name:ro"
    -B "$scratch:/scratch"
    -B "$evidence:/evidence")
for key in SLURM_JOB_ID SLURM_JOB_PARTITION SLURM_JOB_NUM_NODES SLURM_NNODES SLURMD_NODENAME \
    SLURM_GPUS_ON_NODE SLURM_JOB_GPUS SLURM_STEP_GPUS ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES \
    CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HEAD_SHA SOURCE_SHA256 SIF_SHA256 WHEEL_SHA256; do
    if [[ -v $key ]]; then
        opts+=(--env "$key=${!key}")
    fi
done

set +e
apptainer exec "${opts[@]}" "$sif" bash -seu -o pipefail -- "$gate" "$wheel_name" "$WHEEL_SHA256" <<'INNER' 2>&1 |
    tee -a "$log"
gate=$1
wheel_name=$2
wheel_sha=$3
export HOME=/tmp TMPDIR=/tmp APPTAINER_TMPDIR=/tmp
export HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf
export VLLM_NO_USAGE_STATS=1 VLLM_ROCM_USE_AITER=0 VLLM_CDNA2_ENABLE=0 VLLM_CDNA2_PROFILE=default
export VLLM_CACHE_ROOT=/tmp/vllm XDG_CACHE_HOME=/tmp/cache
export TRITON_CACHE_DIR=/tmp/triton TORCHINDUCTOR_CACHE_DIR=/tmp/inductor
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset VLLM_CDNA2_FUSION VLLM_CDNA2_DSPARK_FUSION VLLM_CDNA2_DSPARK_VARIANT || true

[[ $gate == inventory ]] || { echo "Unsupported gate $gate" >&2; exit 2; }
[[ $(sha256sum <"/wheel/$wheel_name") == "$wheel_sha  -" ]] || { echo 'Wheel changed' >&2; exit 2; }
mkdir -p /scratch/repo /scratch/site /tmp/hf /tmp/vllm /tmp/cache /tmp/triton /tmp/inductor
tar -xf /source.tar -C /scratch/repo
[[ -f /scratch/repo/scripts/mini_mi250.py ]] || { echo 'Archive missing inventory runner' >&2; exit 2; }
python -m pip install -q --no-index --no-deps --no-cache-dir --target /scratch/site "/wheel/$wheel_name"
export PYTHONPATH="/scratch/site:/scratch/repo"
export PATH="/scratch/site/bin:$PATH"
python -m scripts.mini_mi250 inventory --model /model --output /evidence
INNER
rc=${PIPESTATUS[0]}
set -e
echo "MI250 gate $gate exit $rc attempt ${attempt##*/}" | tee -a "$log"
exit "$rc"
