#!/usr/bin/env bash
# MI250 Phase 2 long-context Slurm batch payload only. No submission or retry logic.
#
# Usage:
#   bash scripts/mini-mi250-long.sh <profile> <sampler> <tp>
#
# Profiles:
#   256k-chat 256k-shared 512k-chat 512k-shared 1m-chat 1m-shared
# Samplers:
#   chat profiles accept probabilistic only; shared profiles accept greedy or probabilistic
# TP:
#   2, 4 or 8 (must match the profile allowed TP and allocated GPU count/mask)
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
# mounts only read-only source/model/wheel plus writable scratch/evidence; runs
# the Phase 1 torchrun worker phase into evidence/worker; and runs the
# fail-closed long-context gate into evidence/. The attempt directory and logs
# are preserved on failure. Supplied visibility masks must match the allocated
# SLURM_JOB_GPUS mask. If ROCR_VISIBLE_DEVICES is absent on the host, the
# wrapper derives and exports an effective mask from SLURM_JOB_GPUS and
# passes/records it into Apptainer; absent other masks stay absent.
# Review a wrapper attempt from the exact attempt commit (or matching wheel/SIF
# package), because validate_runtime recomputes the producer site_hash:
#   python -m scripts.mini_mi250_long review \
#     --profile <profile> --sampler <sampler> --tp <tp> \
#     --attempt "$ATTEMPT_ROOT/$SLURM_JOB_ID"
# Example:
#   python -m scripts.mini_mi250_long review --profile 256k-shared \
#     --sampler greedy --tp 2 --attempt "$ATTEMPT_ROOT/$SLURM_JOB_ID"
# Optional Slurm accounting JSON (slurm-accounting.json, sacct.json or
# accounting.json) is discovered beside run.log or inside evidence/.
set -euo pipefail
umask 077

die() {
    echo "$*" >&2
    exit 2
}

[[ $# == 3 ]] || die 'Usage: mini-mi250-long.sh <profile> <sampler> <tp>'
profile=$1
sampler=$2
tp=$3
case "$profile" in
    256k-chat | 256k-shared | 512k-chat | 512k-shared | 1m-chat | 1m-shared) ;;
    *) die 'Unsupported long-context profile; expected 256k/512k/1m chat or shared' ;;
esac
case "$sampler" in
    greedy | probabilistic) ;;
    *) die 'Unsupported sampler; expected greedy or probabilistic' ;;
esac
case "$tp" in
    2 | 4 | 8) ;;
    *) die 'Expected TP2, TP4 or TP8' ;;
esac
case "$profile" in
    *-chat)
        [[ $sampler == probabilistic ]] || die 'Chat profiles require probabilistic sampling'
        ;;
esac

has_unique_gpu_ids() {
    local mask=$1 count=$2 id seen=' ' n=0
    [[ $mask =~ ^[0-7](,[0-7])*$ ]] || return 1
    local IFS=,
    local -a ids
    read -r -a ids <<<"$mask"
    [[ ${#ids[@]} == "$count" ]] || return 1
    for id in "${ids[@]}"; do
        [[ $seen != *" $id "* ]] || return 1
        seen+="$id "
        n=$((n + 1))
    done
    [[ $n == "$count" ]]
}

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
case "$tp" in
    2) count_word=two ;;
    4) count_word=four ;;
    8) count_word=eight ;;
esac
if [[ $tp == 8 ]]; then
    [[ ${SLURM_GPUS_ON_NODE:-} == 8 ]] ||
        die "Expected eight allocated GPUs: got '${SLURM_GPUS_ON_NODE:-}', expected '8'"
    [[ ${SLURM_JOB_GPUS:-} == 0,1,2,3,4,5,6,7 ]] ||
        die "Expected unchanged eight-GPU Slurm job mask: got '${SLURM_JOB_GPUS:-}', expected '0,1,2,3,4,5,6,7'"
    for key in SLURM_STEP_GPUS ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
        if [[ -v $key && ${!key} != 0,1,2,3,4,5,6,7 ]]; then
            die "Ambiguous or narrowed $key mask: got '${!key}', expected '0,1,2,3,4,5,6,7'"
        fi
    done
else
    [[ ${SLURM_GPUS_ON_NODE:-} == "$tp" ]] ||
        die "Expected $count_word allocated GPUs: got '${SLURM_GPUS_ON_NODE:-}', expected '$tp'"
    job_mask=${SLURM_JOB_GPUS:-}
    has_unique_gpu_ids "$job_mask" "$tp" ||
        die "Expected $count_word-GPU Slurm job mask: got '$job_mask', expected $count_word unique GPU IDs in 0..7"
    for key in SLURM_STEP_GPUS ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
        if [[ -v $key && ${!key} != "$job_mask" ]]; then
            die "Ambiguous or narrowed $key mask: got '${!key}', expected '$job_mask'"
        fi
    done
fi

# Apptainer --rocm may expose every die when ROCr has no mask. Export the
# validated allocation mask only when the host left ROCR_VISIBLE_DEVICES unset;
# supplied masks were checked above and other absent masks stay absent.
if [[ ! -v ROCR_VISIBLE_DEVICES ]]; then
    export ROCR_VISIBLE_DEVICES=$SLURM_JOB_GPUS
    derived_rocr=1
else
    derived_rocr=''
fi

command -v git >/dev/null || die 'Missing git'
[[ $(git rev-parse HEAD) == "$HEAD_SHA" ]] || die 'Checkout HEAD differs from HEAD_SHA'
[[ -z $(git status --porcelain) ]] || die 'Use a clean checkout'
git show "$HEAD_SHA:scripts/mini-mi250-long.sh" | cmp -s - "$0" || die 'Worker script differs from pinned commit'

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

attempt="$attempt_root/$SLURM_JOB_ID"
[[ ! -e $attempt ]] || die 'Attempt directory already exists'
mkdir -m 700 "$attempt"
scratch="$attempt/scratch"
evidence="$attempt/evidence"
mkdir -m 700 "$scratch" "$evidence"
for path in "$attempt" "$scratch" "$evidence"; do
    [[ $path != *[,:]* ]] || die 'Attempt path contains a bind separator'
done
export TMPDIR="$scratch" APPTAINER_TMPDIR="$scratch"
log="$attempt/run.log"

{
    echo "MI250 long profile $profile sampler $sampler TP$tp job $SLURM_JOB_ID partition $SLURM_JOB_PARTITION host $node"
    echo "commit $HEAD_SHA source $SOURCE_SHA256"
    echo "GPU mask $SLURM_JOB_GPUS ROCR_VISIBLE_DEVICES $ROCR_VISIBLE_DEVICES"
    if [[ -n $derived_rocr ]]; then
        echo "ROCR_VISIBLE_DEVICES derived from SLURM_JOB_GPUS"
    fi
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
apptainer exec "${opts[@]}" "$sif" bash -seu -o pipefail -- "$profile" "$sampler" "$tp" "$wheel_name" "$WHEEL_SHA256" <<'INNER' 2>&1 | tee -a "$log"
profile=$1
sampler=$2
tp=$3
wheel_name=$4
wheel_sha=$5
export HOME=/tmp TMPDIR=/tmp APPTAINER_TMPDIR=/tmp
export HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf
export VLLM_NO_USAGE_STATS=1 VLLM_ROCM_USE_AITER=0 VLLM_CDNA2_ENABLE=0 VLLM_CDNA2_PROFILE=default
export VLLM_CACHE_ROOT=/tmp/vllm XDG_CACHE_HOME=/tmp/cache
export TRITON_CACHE_DIR=/tmp/triton TORCHINDUCTOR_CACHE_DIR=/tmp/inductor
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset VLLM_CDNA2_FUSION VLLM_CDNA2_DSPARK_FUSION VLLM_CDNA2_DSPARK_VARIANT || true

case "$profile" in
    256k-chat | 256k-shared | 512k-chat | 512k-shared | 1m-chat | 1m-shared) ;;
    *) echo "Unsupported long-context profile $profile" >&2; exit 2 ;;
esac
case "$sampler" in
    greedy | probabilistic) ;;
    *) echo "Unsupported sampler $sampler" >&2; exit 2 ;;
esac
case "$tp" in
    2 | 4 | 8) ;;
    *) echo "Expected TP2, TP4 or TP8" >&2; exit 2 ;;
esac
case "$profile" in
    *-chat)
        [[ $sampler == probabilistic ]] || { echo 'Chat profiles require probabilistic sampling' >&2; exit 2; }
        ;;
esac
[[ $(sha256sum <"/wheel/$wheel_name") == "$wheel_sha  -" ]] || { echo 'Wheel changed' >&2; exit 2; }
mkdir -p /scratch/repo /scratch/site /tmp/hf /tmp/vllm /tmp/cache /tmp/triton /tmp/inductor
tar -xf /source.tar -C /scratch/repo
[[ -f /scratch/repo/scripts/mini_mi250_long.py ]] || { echo 'Archive missing long gate runner' >&2; exit 2; }
[[ -f /scratch/repo/scripts/mini_mi250.py ]] || { echo 'Archive missing Phase 1 gate runner' >&2; exit 2; }
python -m pip install -q --no-index --no-deps --no-cache-dir --target /scratch/site "/wheel/$wheel_name"
export PYTHONPATH="/scratch/site:/scratch/repo"
export PATH="/scratch/site/bin:$PATH"
export MASTER_ADDR=127.0.0.1
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
worker_rc=0
python -m torch.distributed.run --nnodes=1 --nproc-per-node="$tp" --max-restarts=0 \
    --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 --local-addr=127.0.0.1 \
    /scratch/repo/scripts/mini_mi250.py worker --tp "$tp" --output /evidence/worker ||
    worker_rc=$?
long_rc=0
python -m scripts.mini_mi250_long run --profile "$profile" --sampler "$sampler" \
    --tp "$tp" --model /model --output /evidence || long_rc=$?
if [[ $long_rc -ne 0 ]]; then
    exit "$long_rc"
fi
exit "$worker_rc"
INNER
rc=${PIPESTATUS[0]}
set -e
echo "MI250 long profile $profile sampler $sampler TP$tp exit $rc attempt ${attempt##*/}" | tee -a "$log"
exit "$rc"
