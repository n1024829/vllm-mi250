#!/usr/bin/env bash
# M2.41 batch payload only. No submission, checkpoint mounts or automatic retries.
set -euo pipefail
umask 077
die() { echo "$1" >&2; exit 2; }
[[ $# == 5 ]] || die 'Expected commit, image, image digest, wheel and wheel digest'
head=$1
[[ $head =~ ^[0-9a-f]{40}$ && $3 =~ ^[0-9a-f]{64}$ && $5 =~ ^[0-9a-f]{64}$ ]] || die 'Invalid pins'
[[ ${SLURM_JOB_ID:-} =~ ^[1-9][0-9]*$ && ${SLURM_JOB_PARTITION:-} == MI210 &&
   ${SLURM_JOB_NUM_NODES:-} == 1 && ${SLURM_NTASKS:-} == 1 && ${SLURM_CPUS_PER_TASK:-} == 4 &&
   ${SLURM_GPUS_ON_NODE:-} == 2 && ${SLURM_JOB_GPUS:-} == 0,1 &&
   ${ROCR_VISIBLE_DEVICES:-} == 0,1 ]] || die 'Unexpected allocation'
for key in SLURM_STEP_GPUS HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
    [[ ! -v $key || ${!key} == 0,1 ]] || die 'Ambiguous device mask'
done
node=$(hostname -s)
[[ -n $node && $node == "${SLURMD_NODENAME:-}" &&
   $(squeue --me -h -j "$SLURM_JOB_ID" -o '%i|%P|%T|%N') == "$SLURM_JOB_ID|MI210|RUNNING|$node" ]] ||
    die 'Cannot confirm running job on this host'
# This additional free-memory check cannot establish the site's allocation limit.
awk '$1 == "MemAvailable:" && $3 == "kB" && $2 >= 33554432 {ok=1} END {exit !ok}' /proc/meminfo ||
    die 'Need 32 GiB free host memory'
[[ $(git rev-parse HEAD) == "$head" ]] || die 'Unexpected checkout'
[[ -z $(git status --porcelain) ]] || die 'Use a clean checkout'
git show "$head:scripts/nano-tp2-parity.sh" | cmp -s - "$0" || die 'Worker differs from checkout'
image=$(realpath -e "$2")
wheel=$(realpath -e "$4")
name=${wheel##*/}
[[ -f $image && -f $wheel && $name =~ ^vllm_cdna2-[a-zA-Z0-9_.-]+\.whl$ &&
   $wheel != *[,:]* ]] || die 'Invalid artifact'
[[ $(sha256sum <"$image") == "$3  -" && $(sha256sum <"$wheel") == "$5  -" ]] || die 'Artifact changed'
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
[[ $scratch != *[,:]* ]] || die 'Invalid scratch mount'
git show "$head:scripts/nano_tp2_parity.py" >"$scratch/driver.py"
opts=(--cleanenv --containall --no-mount hostfs,bind-paths,cwd --net --network none
      --rocm --pwd /tmp --workdir "$scratch" -B "$scratch/driver.py:/driver.py:ro"
      -B "$wheel:/wheels/$name:ro")
for key in SLURM_JOB_ID SLURM_JOB_PARTITION SLURM_JOB_NUM_NODES SLURM_GPUS_ON_NODE SLURM_JOB_GPUS \
           SLURM_STEP_GPUS ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
    if [[ -v $key ]]; then opts+=(--env "$key=${!key}"); fi
done
echo "Nano W2 MI210 job $SLURM_JOB_ID commit $head SIF $3 wheel $5"
apptainer exec "${opts[@]}" "$image" bash -seu -- "$name" "$5" <<'INNER' | tee "$scratch/records"
export HF_HUB_OFFLINE=1 VLLM_CDNA2_ENABLE=0 VLLM_NO_USAGE_STATS=1 VLLM_ROCM_USE_AITER=0
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo
[[ $(sha256sum <"/wheels/$1") == "$2  -" ]]
python -m pip install -q --no-index --no-deps --no-cache-dir --target /tmp/site "/wheels/$1" >&2
export PYTHONPATH=/tmp/site
python -m torch.distributed.run --nnodes=1 --nproc-per-node=2 --max-restarts=0 \
    --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 --local-addr=127.0.0.1 /driver.py
INNER
# Rank arrival order can differ. Never collapse duplicate records.
for rank in 0 1; do
    for bm in 1 16; do echo "Nano W2 parity rank=$rank BM=$bm"; done
done >"$scratch/expected"
grep '^Nano W2 parity' "$scratch/records" | LC_ALL=C sort | cmp -s - "$scratch/expected" ||
    die 'Missing, malformed or duplicate rank evidence'
echo "Nano W2 complete $SLURM_JOB_ID $head"
