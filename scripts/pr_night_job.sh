#!/usr/bin/env bash
# The controller passes a clean environment and exports only HOME and PATH to Slurm.
set -euo pipefail
umask 077
root="$HOME/.local/share/pr-night"
if [[ $1 == cpu && -e "$root/gpu-only" ]]; then
  echo 'CPU repairs disabled. Report failures for desktop review.' >"$3"
  exit 75
fi
if [[ -x "$root/fuse/bin/squashfuse" ]]; then export PATH="$root/fuse/bin:$PATH"; fi
apptainer=${PR_NIGHT_APPTAINER:-$(command -v apptainer || true)}
[[ -x $apptainer ]] || { echo "Missing Apptainer" >&2; exit 2; }
probe=$1
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
args=(--cleanenv --containall --workdir "$scratch" --no-mount hostfs,bind-paths,cwd --net --network none)
if [[ $probe == cpu ]]; then
  source_dir=$2
  exec >"$3" 2>&1
  python3 -c 'import os, sys; sys.exit(len(os.sched_getaffinity(0)) != 1)'
  args+=(--env VLLM_TARGET_DEVICE=cpu)
else
  [[ -n ${SLURM_JOB_ID:-} && ${SLURM_JOB_PARTITION:-} =~ ^MI(210|250)$ ]]
  [[ $probe =~ ^(device|gpu|boundary|graph|prefill|tp2|sampler)$ ]]
  [[ $probe != gpu || $SLURM_JOB_PARTITION == MI210 ]]
  source_dir=$(realpath source)
  sha=$(cat commit)
  [[ $sha =~ ^[a-f0-9]{40}$ && $(git -C "$source_dir" rev-parse HEAD) == "$sha" ]]
  dirty=$(git -C "$source_dir" status --porcelain --untracked-files=all)
  [[ -z $dirty ]]
  echo "commit $sha on $SLURM_JOB_PARTITION job $SLURM_JOB_ID"
  args+=(--rocm)
  for key in ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
    if [[ -n ${!key:-} ]]; then args+=(--env "$key=${!key}"); fi
  done
fi
(cd "$root" && sha256sum -c runtime.sha256 && cat runtime.sha256)
# Use temporary container storage. Mount just the checkout and offline wheels read-only.
(
  cd "$root"
  "$apptainer" exec "${args[@]}" -B "$source_dir:/input:ro,$root/wheels:/wheels:ro" \
    --pwd /tmp "$root/runtime.sif" bash -seu -- "$probe" "${SLURM_JOB_PARTITION:-}" <<'INNER'
set -o pipefail
export VLLM_USE_RUST_FRONTEND=0 VLLM_ROCM_USE_AITER=0 VLLM_NO_USAGE_STATS=1
export VLLM_CDNA2_ENABLE=0 VLLM_CDNA2_PROFILE=default HF_HUB_OFFLINE=1
threads=2
if [[ $1 == cpu ]]; then
  python -c 'import os, sys; sys.exit(len(os.sched_getaffinity(0)) != 1)'
  threads=1
  export MAKEFLAGS=-j1 CMAKE_BUILD_PARALLEL_LEVEL=1 NUMEXPR_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
fi
export ATEN_CPU_CAPABILITY=avx2 OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=1
export RUFF_NUM_THREADS=$threads RAYON_NUM_THREADS=$threads MAX_JOBS=$threads
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir repo
cd repo
cp -r /input/{.github,src,tests,scripts,docs,deploy,configs,*.md,LICENSE,NOTICE,pyproject.toml,.gitignore,.gitattributes,.pre-commit-config.yaml,.git-blame-ignore-revs} .
python -m pip wheel -q --no-deps --no-cache-dir --no-build-isolation -w /tmp/dist .
wheel=(/tmp/dist/vllm_cdna2-*.whl)
[[ ${#wheel[@]} == 1 ]]
sha256sum "$wheel"
python -m pip install -q --no-deps --target /tmp/site "$wheel" /wheels/*.whl
export PYTHONPATH="/tmp/site:$PWD" PATH="/tmp/site/bin:$PATH"
if [[ $1 == cpu ]]; then
  ruff check
  ruff format --check
  for tier in cpu draft_cpu runtime_cpu; do python -m pytest -q --tier "$tier"; done
  exit 0
fi
python - "$1" <<'PY'
import sys
import torch
from vllm_cdna2.runtime import check_version
check_version()
expected = 2 if sys.argv[1] == "tp2" else 1
if torch.cuda.device_count() != expected:
    raise SystemExit(f"Expected {expected} visible GPU(s)")
for index in range(expected):
    gpu = torch.cuda.get_device_properties(index)
    print(gpu.name, gpu.gcnArchName)
    if gpu.gcnArchName.split(":")[0] != "gfx90a":
        raise SystemExit("Expected gfx90a")
PY
echo "PR_NIGHT_STARTED $1"
case $1 in
  boundary)
    python -u -m vllm_cdna2.models.mistral5_nano.prefill_boundary --gfx90a ;;
  graph|prefill)
    python -u scripts/mi210_nano_diagnostics.py --approved-synthetic --case "$1" \
      --wheel "$wheel" --sha256 "$(sha256sum "$wheel" | cut -d' ' -f1)" \
      --stop-epoch "$(($(date +%s)+595))" ;;
  device|gpu|tp2|sampler)
    export VLLM_CDNA2_ENABLE=1 VLLM_PLUGINS=vllm_cdna2
    tests=()
    if [[ $1 == device ]]; then tests=(tests/gpu/test_device.py); fi
    if [[ $1 == tp2 ]]; then
      tests=(--tp 2 tests/gpu/test_tiny_model.py::test_tiny_looped_model_selected_tp_generates)
    fi
    if [[ $1 == sampler ]]; then
      tests=(tests/gpu/test_mini_sampling.py tests/gpu/test_dspark.py::test_mini_draft_math
             tests/gpu/test_dspark.py::test_paged_context_and_noncause_block)
      if [[ $2 == MI210 ]]; then tests+=(tests/gpu/test_dspark.py::test_mi210_draft_registration); fi
    fi
    python -m pytest -q --tier gpu "${tests[@]}" ;;
  *) exit 2 ;;
esac
INNER
)
if [[ $probe != cpu ]]; then echo "PR_NIGHT_PASS $probe $sha"; fi
