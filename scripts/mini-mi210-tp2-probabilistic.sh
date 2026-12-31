#!/usr/bin/env bash
# MI210 TP2 paired greedy-vs-probabilistic qualification Slurm batch payload only.
# No submission or retry logic.
#
# Usage:
#   bash scripts/mini-mi210-tp2-probabilistic.sh <profile> <order>
#
# Profiles:
#   4k | 256k-shared (explicit paired profiles at TP2 only)
# Orders:
#   ab    greedy then probabilistic
#   ba    probabilistic then greedy
#   both  run both launch orders inside one attempt
#
# Optional APPLICATIONS points at a locked rendered Mini applications JSON file.
# It is mounted read-only and validated by digest inside the payload. Deterministic
# planted retrieval prompts are always used for natural-stop/quality evidence.
#
# Allocate one exclusive MI210 node with exactly two GPUs and no --mem request:
#   --partition=MI210 --exclusive --no-requeue --nodes=1 --ntasks=1 --gres=gpu:2
# The payload rejects any other job on the allocated node and records observed
# /proc/meminfo and cgroup memory entitlement instead of Slurm memory values.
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
# The payload verifies the MI210 TP2 allocation, archived commit, artifact
# digests and clean source; creates $ATTEMPT_ROOT/$SLURM_JOB_ID/{evidence,scratch,run.log};
# mounts only read-only source/model/wheel plus writable scratch/evidence; and
# runs the fail-closed paired runner into evidence/. The attempt directory and
# logs are preserved on failure. Supplied visibility masks must match the
# allocated SLURM_JOB_GPUS mask. If ROCR_VISIBLE_DEVICES is absent on the host,
# the wrapper derives and exports an effective mask from SLURM_JOB_GPUS and
# passes/records it into Apptainer; absent other masks stay absent.
# Review a wrapper attempt from the exact attempt commit (or matching wheel/SIF
# package), because validate_runtime recomputes the producer site_hash:
#   python -m scripts.mini_mi210_tp2_probabilistic review \
#     --profile <profile> --attempt "$ATTEMPT_ROOT/$SLURM_JOB_ID"
# Optional explicit owner waiver:
#   python -m scripts.mini_mi210_tp2_probabilistic review \
#     --profile <profile> --attempt "$ATTEMPT_ROOT/$SLURM_JOB_ID" \
#     --owner-waiver /path/to/waiver.json
# Separate ab and ba attempts may be passed as multiple --attempt arguments.
set -euo pipefail
umask 077

die() {
    echo "$*" >&2
    exit 2
}

[[ $# == 2 ]] || die 'Usage: mini-mi210-tp2-probabilistic.sh <profile> <order>'
profile=$1
order=$2
case "$profile" in
    4k | 256k-shared) ;;
    *) die 'Unsupported paired profile; expected 4k or 256k-shared' ;;
esac
case "$order" in
    ab | ba | both) ;;
    *) die 'Unsupported launch order; expected ab, ba or both' ;;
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

[[ ${SLURM_JOB_ID:-} =~ ^[1-9][0-9]*$ && ${SLURM_JOB_PARTITION:-} == MI210 ]] ||
    die 'Expected an allocated MI210 Slurm job'
[[ ${SLURM_JOB_NUM_NODES:-} == 1 ]] || die 'Expected one allocated node'
if [[ -v SLURM_NNODES && $SLURM_NNODES != 1 ]]; then
    die 'Inconsistent node count'
fi
for key in SLURM_MEM_PER_NODE SLURM_MEM_PER_CPU SLURM_MEM_PER_GPU; do
    if [[ -v $key ]]; then
        die "Rejected memory request $key; allocate without a memory request and record observed memory"
    fi
done
node=${SLURMD_NODENAME:-$(hostname -s)}
node=${node%%.*}
[[ -n $node ]] || die 'Missing allocated node hostname'
command -v squeue >/dev/null || die 'Missing squeue for exclusive-node preflight'
command -v scontrol >/dev/null || die 'Missing scontrol for exclusive-node preflight'
current=$(squeue -h -j "$SLURM_JOB_ID" -o '%i' | head -n1 || true)
[[ $current == "$SLURM_JOB_ID" ]] || die 'Current job is not present in the Slurm queue'
others=$(squeue -h -w "$node" -o '%i' 2>/dev/null | awk -v self="$SLURM_JOB_ID" '$1 != self {print $1}' || true)
[[ -z $others ]] || die "Other job(s) share allocated node $node: $others"
[[ ${SLURM_GPUS_ON_NODE:-} == 2 ]] ||
    die "Expected two allocated GPUs: got '${SLURM_GPUS_ON_NODE:-}', expected '2'"
job_mask=${SLURM_JOB_GPUS:-}
has_unique_gpu_ids "$job_mask" 2 ||
    die "Expected two-GPU Slurm job mask: got '$job_mask', expected two unique GPU IDs in 0..7"
for key in SLURM_STEP_GPUS ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
    if [[ -v $key && ${!key} != "$job_mask" ]]; then
        die "Ambiguous or narrowed $key mask: got '${!key}', expected '$job_mask'"
    fi
done

# Apptainer --rocm may expose every GPU when ROCr has no mask. Export the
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
git show "$HEAD_SHA:scripts/mini-mi210-tp2-probabilistic.sh" | cmp -s - "$0" ||
    die 'Worker script differs from pinned commit'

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
applications_arg=none
applications_mount=
if [[ -n ${APPLICATIONS:-} ]]; then
    applications=$(realpath -e "$APPLICATIONS") || die 'Missing applications file'
    [[ -f $applications ]] || die 'Applications input is not a regular file'
    [[ $applications != *[,:]* ]] || die 'Applications path contains a bind separator'
    applications_arg=/applications.json
    applications_mount=$applications
fi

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
    echo "MI210 TP2 probabilistic paired profile $profile order $order job $SLURM_JOB_ID partition $SLURM_JOB_PARTITION host $node"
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
if [[ -n $applications_mount ]]; then
    opts+=(-B "$applications_mount:/applications.json:ro")
fi
for key in SLURM_JOB_ID SLURM_JOB_PARTITION SLURM_JOB_NUM_NODES SLURM_NNODES SLURMD_NODENAME \
    SLURM_GPUS_ON_NODE SLURM_JOB_GPUS SLURM_STEP_GPUS ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES \
    CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL HEAD_SHA SOURCE_SHA256 SIF_SHA256 WHEEL_SHA256; do
    if [[ -v $key ]]; then
        opts+=(--env "$key=${!key}")
    fi
done

set +e
apptainer exec "${opts[@]}" "$sif" bash -seu -o pipefail -- "$profile" "$order" "$wheel_name" "$WHEEL_SHA256" "$applications_arg" <<'INNER' 2>&1 | tee -a "$log"
profile=$1
order=$2
wheel_name=$3
wheel_sha=$4
applications_arg=$5
export HOME=/tmp TMPDIR=/tmp APPTAINER_TMPDIR=/tmp
export HF_HUB_OFFLINE=1 HF_HOME=/tmp/hf
export VLLM_NO_USAGE_STATS=1 VLLM_ROCM_USE_AITER=0 VLLM_CDNA2_ENABLE=0 VLLM_CDNA2_PROFILE=default
export VLLM_CACHE_ROOT=/tmp/vllm XDG_CACHE_HOME=/tmp/cache
export TRITON_CACHE_DIR=/tmp/triton TORCHINDUCTOR_CACHE_DIR=/tmp/inductor
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
unset VLLM_CDNA2_FUSION VLLM_CDNA2_DSPARK_FUSION VLLM_CDNA2_DSPARK_VARIANT \
    VLLM_CDNA2_MINI_PROFILE VLLM_CDNA2_MINI_WIDTH VLLM_CDNA2_MINI_KV_DSPARK \
    VLLM_CDNA2_MINI_INT8_KV VLLM_CDNA2_CONV_TAIL VLLM_CDNA2_MINI_SNAPSHOT \
    VLLM_CDNA2_TRAFFIC VLLM_CDNA2_SLOT_DIAGNOSTIC VLLM_CDNA2_CHUNK_DIAGNOSTIC \
    VLLM_CDNA2_LAYER_DIAGNOSTIC VLLM_CDNA2_UNSPLIT_DIAGNOSTIC \
    VLLM_CDNA2_TEACHER_TILE_DIAGNOSTIC VLLM_CDNA2_DIAGNOSTIC_SCORES \
    VLLM_CDNA2_REFERENCE_SCORES VLLM_CDNA2_REFERENCE_SHA256 \
    VLLM_CDNA2_TEST_RESULTS VLLM_BATCH_INVARIANT || true

[[ $profile == 4k || $profile == 256k-shared ]] || { echo "Unsupported paired profile $profile" >&2; exit 2; }
case "$order" in
    ab | ba | both) ;;
    *) echo "Unsupported launch order $order" >&2; exit 2 ;;
esac
[[ $(sha256sum <"/wheel/$wheel_name") == "$wheel_sha  -" ]] || { echo 'Wheel changed' >&2; exit 2; }
mkdir -p /scratch/repo /scratch/site /tmp/hf /tmp/vllm /tmp/cache /tmp/triton /tmp/inductor
tar -xf /source.tar -C /scratch/repo
[[ -f /scratch/repo/scripts/mini_mi210_tp2_probabilistic.py ]] ||
    { echo 'Archive missing paired probabilistic runner' >&2; exit 2; }
[[ -f /scratch/repo/scripts/mini_mi210_tp2.py ]] || { echo 'Archive missing TP2 core runner' >&2; exit 2; }
[[ -f /scratch/repo/scripts/mini_mi210_tp2_long.py ]] || { echo 'Archive missing TP2 long runner' >&2; exit 2; }
python -m pip install -q --no-index --no-deps --no-cache-dir --target /scratch/site "/wheel/$wheel_name"
export PYTHONPATH="/scratch/site:/scratch/repo"
export PATH="/scratch/site/bin:$PATH"
export MASTER_ADDR=127.0.0.1
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
if [[ $applications_arg == /applications.json ]]; then
    [[ -f /applications.json ]] || { echo 'Mounted applications file missing' >&2; exit 2; }
    python -m scripts.mini_mi210_tp2_probabilistic run --profile "$profile" --order "$order" \
        --model /model --applications /applications.json --output /evidence
else
    python -m scripts.mini_mi210_tp2_probabilistic run --profile "$profile" --order "$order" \
        --model /model --output /evidence
fi
INNER
rc=${PIPESTATUS[0]}
set -e
echo "MI210 TP2 probabilistic paired profile $profile order $order exit $rc attempt ${attempt##*/}" | tee -a "$log"
exit "$rc"
