#!/usr/bin/env bash
set -euo pipefail
umask 077
root="$HOME/.local/share/pr-night"
[[ -n ${SLURM_JOB_ID:-} && ${SLURM_JOB_PARTITION:-} == MI210 ]]
[[ ${SLURM_JOB_NUM_NODES:-} == 1 && ${SLURM_GPUS_ON_NODE:-} == 2 ]]
[[ ${SLURM_JOB_GPUS:-} == 0,1 ]]
for key in ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL SLURM_STEP_GPUS; do
  [[ ${!key-0,1} == 0,1 ]]
done
awk '/^MemAvailable:/ {exit ($2 < 40*1024*1024)}' /proc/meminfo
if [[ -x "$root/fuse/bin/squashfuse" ]]; then export PATH="$root/fuse/bin:$PATH"; fi
apptainer=${PR_NIGHT_APPTAINER:-$(command -v apptainer || true)}
[[ -x $apptainer ]] || { echo "Missing Apptainer" >&2; exit 2; }
probe=tp2
scratch=$(mktemp -d)
trap 'rm -rf -- "$scratch"' EXIT
args=(--cleanenv --containall --workdir "$scratch" --no-mount hostfs,bind-paths,cwd --net --network none)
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
# The pinned ROCm SDK ships two copies of libamd_comgr. In the cold registry
# interpreter, importing vLLM before torch can initialise both and abort LLVM.
# Limit the ordering change to the registry and TP2 spawn interpreters.
mkdir /tmp/registry-bootstrap
cat > /tmp/registry-bootstrap/sitecustomize.py <<'REGISTRY_BOOTSTRAP'
import os
import re
import sys

args = sys.orig_argv[1:]
spawn = (
    os.environ.get("CDNA2_TP2_BOOTSTRAP") == "1"
    and len(args) >= 3
    and args[-3] == "-c"
    and args[-1] == "--multiprocessing-fork"
    and re.fullmatch(
        r"from multiprocessing\.spawn import spawn_main; spawn_main\(tracker_fd=[0-9]+, pipe_handle=[0-9]+\)",
        args[-2],
    )
)
if spawn or args == ["-m", "vllm.model_executor.models.registry"]:
    try:
        import torch
    except Exception as exc:
        if spawn:
            raise SystemExit("TP2 spawn bootstrap failed") from exc
        raise SystemExit("Cold registry bootstrap failed") from exc
    if spawn:
        with open("/tmp/registry-bootstrap/spawned", "a", encoding="ascii") as marker:
            marker.write("torch-first\n")
REGISTRY_BOOTSTRAP
unset CDNA2_TP2_BOOTSTRAP
export PYTHONPATH="/tmp/registry-bootstrap:$PYTHONPATH"
python - "$1" "$2" <<'PY'
import sys
import torch
from vllm_cdna2.runtime import check_version
check_version()
if torch.cuda.device_count() != 2:
    raise SystemExit("Expected two visible GPUs")
for index in range(2):
    gpu = torch.cuda.get_device_properties(index)
    if "MI210" not in gpu.name or gpu.gcnArchName.split(":")[0] != "gfx90a":
        raise SystemExit("Expected MI210 gfx90a")
PY
export VLLM_CDNA2_ENABLE=1 VLLM_PLUGINS=vllm_cdna2 CDNA2_TP2_BOOTSTRAP=1
python -m pytest -q --tier gpu --tp 2 \
  tests/gpu/test_tiny_model.py::test_tiny_looped_model_selected_tp_generates | tee /tmp/probe.log
grep -Eq '(^| )1 passed([, ]|$)' /tmp/probe.log
grep -qx 'torch-first' /tmp/registry-bootstrap/spawned
echo "TP2 spawn bootstrap observed"
INNER
)
echo "TP2_PASS $sha"
