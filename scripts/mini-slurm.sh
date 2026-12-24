#!/usr/bin/env bash
# M1.1. Run from a clean checkout of the published draft on the AMD cluster.
set -euo pipefail
umask 077
die() { echo "$*" >&2; exit 2; }
action=${1:-check}
scope=${2:-full}
root=${MINI_RUNTIME:-$HOME/.local/share/pr-night}
task=M1.1
[[ -x "$root/fuse/bin/squashfuse" ]] && export PATH="$root/fuse/bin:$PATH"
case "$scope" in
  quantize) minutes=20; task=R1.5 ;;
  switches) minutes=20 ;;
  target) minutes=60 ;;
  full) minutes=110 ;;
  *) die 'Expected quantize, switches, target or full' ;;
esac

if [[ $action == prepare ]]; then
    [[ $scope != quantize ]] || die 'The quantize scope needs no model'
    # Explicit staging only. Never modify an existing snapshot or submit a job here.
    dest=${MINI_MODEL:-$root/mini}
    [[ ! -e $dest && -d $root ]] || die 'Use a fresh MINI_MODEL directory and an existing runtime root'
    command -v curl >/dev/null || die 'Missing curl'
    mkdir -p "$(dirname "$dest")"
    stage=$(mktemp -d "$dest.staging-XXXXXXXX")
    PYTHONPATH=src python3 -B - "$stage" <<'PY'
import shutil
import subprocess
import sys
from pathlib import Path
from vllm_cdna2.catalog import MINI, checkpoint_check, models
from vllm_cdna2.models.inkling2.dspark import verify_draft

target = Path(sys.argv[1])
model = models()[MINI]
files = [f for f in model["files"] if not f["name"].startswith(".") and not f["name"].endswith(".md")]
if shutil.disk_usage(target).free < sum(f["size"] for f in files) + 2**30:
    raise SystemExit("Insufficient space for the locked Mini snapshot")
for entry in files:
    name = entry["name"]
    print("Staging", name, flush=True)
    url = f"https://huggingface.co/{MINI}/resolve/{model['revision']}/{name}"
    subprocess.run(["curl", "-fsSL", "--proto", "=https", "--retry", "3", "--create-dirs",
                    "--max-filesize", str(entry["size"]), "-o", str(target / name), url], check=True)
if checkpoint_check(target, hash_weights=True):
    raise SystemExit("Mini snapshot verification failed")
verify_draft(target)
PY
    mv -T -n "$stage" "$dest"
    [[ ! -d $stage ]] || die 'Destination already exists'
    echo 'Verified the locked Mini and DSpark files. No job submitted.'
    exit 0
fi

if [[ $action != worker ]]; then
    [[ $action == check || $action == submit ]] || die 'Expected check or submit'
    [[ $# -le 2 ]] || die 'Set MINI_MODEL and MINI_MTP in the environment'
    for tool in apptainer sbatch sinfo git python3; do command -v "$tool" >/dev/null || die "Missing $tool"; done
    sha=$(git rev-parse HEAD)
    dirty=$(git status --porcelain) || die 'Could not verify checkout'
    [[ -z $dirty ]] || die 'Use a clean checkout'
    pr=${MINI_PR:-8}
    [[ $pr =~ ^[1-9][0-9]*$ ]] || die 'Expected a positive numeric MINI_PR'
    head=$(git ls-remote --exit-code origin "refs/pull/$pr/head" | cut -f1)
    [[ $head == "$sha" ]] || die "Fetch the current PR $pr head before submission"
    [[ -f $root/runtime.sif && -f $root/runtime.sha256 && -f $root/image ]] || die 'Missing pr-night runtime'
    compgen -G "$root/wheels/pytest-*.whl" >/dev/null || die 'Missing offline pytest wheels'
    pin=$(python3 -c 'import json; print(json.load(open("src/vllm_cdna2/data/runtime.lock.json"))["stock_image"])')
    [[ $(cat "$root/image") == "$pin" ]] || die 'Wrong runtime image'
    model=-
    mtp=-
    if [[ $scope == target || $scope == full ]]; then
        model=${MINI_MODEL:-$root/mini}
        mtp=${MINI_MTP:-$model}
        [[ -f $model/config.json ]] || die 'Set MINI_MODEL or run bash scripts/mini-slurm.sh prepare first.'
        model=$(realpath "$model")
        if [[ $scope == full ]]; then
            [[ -f $mtp/mtp.safetensors ]] || die 'Set MINI_MTP to the verified DSpark directory'
            mtp=$(realpath "$mtp")
        else
            mtp=-
        fi
        PYTHONPATH=src python3 -B - "$model" "$mtp" <<'PY'
import sys
from vllm_cdna2.catalog import checkpoint_check
from vllm_cdna2.models.inkling2.dspark import verify_draft
if errors := checkpoint_check(sys.argv[1], hash_weights=True):
    raise SystemExit(f"Mini lock mismatch: {errors}")
if sys.argv[2] != "-":
    verify_draft(sys.argv[2])
PY
    fi
    (cd "$root" && sha256sum -c runtime.sha256)
    sif=$(cut -d' ' -f1 "$root/runtime.sha256")
    [[ $sif =~ ^[a-f0-9]{64}$ ]] || die 'Expected a single runtime SIF hash'
    partition=${MINI_PARTITION:-MI210}
    [[ $partition == MI210 || $partition == MI250 ]] || die 'Expected MI210 or MI250'
    args=(--parsable --no-requeue --nodes=1 --ntasks=1 --cpus-per-task=4 --gres=gpu:1
          --partition="$partition" --time="$minutes" --job-name=mini-m11 --export=PATH,HOME)
    if [[ $scope == full ]]; then
        [[ $partition == MI210 ]] || die 'Full DSpark telemetry requires a single-GPU MI210 node'
        # Slurm GRES may include a type and socket annotation. Avoid multi-card hosts.
        node=$(sinfo -h -N -p MI210 -o '%N %G %t' | awk '
            $2 ~ /^gpu:([^:]+:)?1(\(.*\))?$/ && $3 ~ /^(idle|mix|alloc)$/ {
                if (!first || $3 == "idle") first=$1
            } END {print first}')
        [[ -n $node ]] || die 'No eligible single-GPU MI210 node. Check sinfo before retrying.'
        args+=(--nodelist="$node")
    fi
    echo "$task $scope $sha $partition limit ${minutes}m"
    sbatch --test-only "${args[@]}" scripts/mini-slurm.sh worker "$scope" "$sha" "$root" "$model" "$mtp" "$sif"
    [[ $action == submit ]] || exit 0
    run=$(mktemp -d "$root/m11-XXXXXXXX")
    git archive "$sha" > "$run/source.tar"
    # Staging and hashing can take minutes. Pin the submitted launcher too,
    # then recheck the remote draft immediately before the real submission.
    git show "$sha:scripts/mini-slurm.sh" > "$run/worker.sh"
    (cd "$run" && sha256sum source.tar > source.sha256 && mkdir evidence)
    head=$(git ls-remote --exit-code origin "refs/pull/$pr/head" | cut -f1)
    [[ $head == "$sha" ]] || die "PR $pr changed during preflight"
    job=$(sbatch "${args[@]}" --chdir="$run" --output="$run/slurm.log" "$run/worker.sh" \
          worker "$scope" "$sha" "$root" "$model" "$mtp" "$sif")
    echo "Submitted $job. Private run directory under the runtime root: ${run##*/}"
    exit 0
fi

: "${SLURM_JOB_ID:?Run through sbatch}" "${SLURM_JOB_PARTITION:?}"
[[ $SLURM_JOB_PARTITION =~ ^MI(210|250)$ && $3 =~ ^[a-f0-9]{40}$ ]] || die 'Unexpected allocation or commit'
root=$4
[[ -x "$root/fuse/bin/squashfuse" ]] && export PATH="$root/fuse/bin:$PATH"
sha256sum -c source.sha256
[[ $(git get-tar-commit-id < source.tar) == "$3" ]] || die 'Unexpected archive revision'
printf '%s  %s\n' "$7" "$root/runtime.sif" | sha256sum -c --status || die 'Runtime changed'
echo "Runtime SIF $7"
echo "$task $scope $3 $SLURM_JOB_ID $SLURM_JOB_PARTITION"
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
opts=(--cleanenv --containall --workdir "$scratch" --no-mount hostfs,bind-paths,cwd
      --net --network none --rocm --pwd /tmp -B "$PWD/source.tar:/source.tar:ro"
      -B "$PWD/evidence:/evidence" -B "$root/wheels:/wheels:ro")
for key in ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
    if [[ -n ${!key:-} ]]; then opts+=(--env "$key=${!key}"); fi
done
if [[ $scope == target || $scope == full ]]; then opts+=(-B "$5:/model:ro"); fi
if [[ $scope == full ]]; then
    opts+=(-B "$6:/mtp:ro")
    [[ ${SLURM_JOB_GPUS:-} == 0 && -z ${ROCR_VISIBLE_DEVICES:-} ]] && opts+=(--env ROCR_VISIBLE_DEVICES=0)
fi
cd "$root"
apptainer exec "${opts[@]}" "$root/runtime.sif" bash -seu -- "$scope" "$3" "$7" "$SLURM_JOB_ID" <<'INNER'
set -o pipefail
export VLLM_USE_RUST_FRONTEND=0 VLLM_ROCM_USE_AITER=0 VLLM_NO_USAGE_STATS=1
export VLLM_CDNA2_ENABLE=0 VLLM_CDNA2_PROFILE=default HF_HUB_OFFLINE=1
export ATEN_CPU_CAPABILITY=avx2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
mkdir repo
cd repo
tar -xf /source.tar
python -m pip wheel -q --no-deps --no-cache-dir --no-build-isolation -w /tmp/dist .
wheel=(/tmp/dist/vllm_cdna2-*.whl)
[[ ${#wheel[@]} == 1 ]]
sha256sum "$wheel"
python -m pip install -q --no-deps --target /tmp/site "$wheel" /wheels/*.whl
export PYTHONPATH="/tmp/site:$PWD" PATH="/tmp/site/bin:$PATH"
python -c 'from vllm_cdna2.models.inkling2_mini.components import gpu; torch, devices = gpu(); assert len(devices) == 1; print(devices)'
if [[ $1 == quantize ]]; then
    python -m pytest -q --tier gpu tests/gpu/test_cdna2.py tests/gpu/test_cdna2_prodshape.py \
        tests/gpu/test_nv_quantize.py tests/gpu/test_inkling_preparation.py
    exit 0
fi
python -m pytest -q --tier gpu tests/gpu/test_device.py tests/gpu/test_attention.py
python -u -m scripts.mini_qualification "$1" "$2" "$3" "$4" "$wheel"
INNER
echo "$task completed $scope $3 $SLURM_JOB_ID"
