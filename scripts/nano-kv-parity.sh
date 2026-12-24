#!/usr/bin/env bash
# Allocated MI210 batch worker only. No submission, model mounts or timing.
set -euo pipefail
umask 077
die() { echo "$1" >&2; exit 2; }
[[ $# == 5 ]] || die 'Expected commit, image, image digest, wheel and wheel digest'
head=$1
[[ $head =~ ^[0-9a-f]{40}$ && $3 =~ ^[0-9a-f]{64}$ && $5 =~ ^[0-9a-f]{64}$ ]] || die 'Invalid pins'
[[ ${SLURM_JOB_ID:-} =~ ^[1-9][0-9]*$ && ${SLURM_JOB_PARTITION:-} == MI210 &&
   ${SLURM_JOB_NUM_NODES:-} == 1 && ${SLURM_GPUS_ON_NODE:-} == 1 &&
   ${SLURM_JOB_GPUS:-} == 0 && ${ROCR_VISIBLE_DEVICES:-} == 0 ]] || die 'Unexpected allocation'
for key in SLURM_STEP_GPUS HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
    [[ ! -v $key || ${!key} == 0 ]] || die 'Ambiguous device mask'
done
node=$(hostname -s)
[[ -n $node && $node == "${SLURMD_NODENAME:-}" &&
   $(squeue --me -h -j "$SLURM_JOB_ID" -o '%i|%P|%T|%N') == "$SLURM_JOB_ID|MI210|RUNNING|$node" ]] ||
    die 'Cannot confirm running job on this host'
[[ $(git rev-parse HEAD) == "$head" ]] || die 'Unexpected checkout'
git show "$head:scripts/nano-kv-parity.sh" | cmp -s - "$0" || die 'Worker differs from checkout'
image=$(realpath -e "$2")
wheel=$(realpath -e "$4")
name=${wheel##*/}
[[ -f $image && -f $wheel && $name =~ ^vllm_cdna2-[a-zA-Z0-9_.-]+\.whl$ &&
   $wheel != *[,:]* ]] || die 'Invalid artifact'
[[ $(sha256sum <"$image") == "$3  -" && $(sha256sum <"$wheel") == "$5  -" ]] || die 'Artifact changed'
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
[[ $scratch != *[,:]* ]] || die 'Invalid scratch mount'
git show "$head:scripts/nano_kv_scratch.py" >"$scratch/driver.py"
# Match the driver's canonical JSON lines exactly, including order and types.
for rows in 1 4 8; do
    for width in 128 2048; do
        printf '{"diagnostic": "MI210", "rows": %d, "width": %d, "parity": true}\n' "$rows" "$width"
    done
done >"$scratch/shapes"
opts=(--cleanenv --containall --no-mount hostfs,bind-paths,cwd --net --network none
      --rocm --pwd /tmp --workdir "$scratch" -B "$scratch/driver.py:/driver.py:ro"
      -B "$scratch/shapes:/expected:ro" -B "$wheel:/wheels/$name:ro")
for key in SLURM_JOB_ID SLURM_JOB_PARTITION SLURM_JOB_NUM_NODES SLURM_GPUS_ON_NODE SLURM_JOB_GPUS \
           SLURM_STEP_GPUS ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
    if [[ -v $key ]]; then opts+=(--env "$key=${!key}"); fi
done
echo "KV parity MI210 job $SLURM_JOB_ID commit $head SIF $3 wheel $5"
apptainer exec "${opts[@]}" "$image" bash -seu -- "$name" "$5" <<'INNER' | tee "$scratch/records"
export HF_HUB_OFFLINE=1 VLLM_CDNA2_ENABLE=0 VLLM_NO_USAGE_STATS=1 VLLM_ROCM_USE_AITER=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
[[ $(sha256sum <"/wheels/$1") == "$2  -" ]]
python -m pip install -q --no-index --no-deps --no-cache-dir --target /tmp/site "/wheels/$1" >&2
export PYTHONPATH=/tmp/site
python -c 'from vllm_cdna2.runtime import check_version; check_version()' >&2
set -o pipefail
for attempt in 1 2; do
    echo "KV parity process $attempt"
    python -u /driver.py --mi210-parity | tee /tmp/observed
    cmp -s /expected /tmp/observed || { echo 'Incomplete parity process' >&2; exit 2; }
done
INNER
for attempt in 1 2; do
    echo "KV parity process $attempt"
    cat "$scratch/shapes"
done >"$scratch/expected"
cmp -s "$scratch/expected" "$scratch/records" || die 'Incomplete parity transcript'
echo "KV parity complete $SLURM_JOB_ID $head"
