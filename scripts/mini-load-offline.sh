#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export HF_HUB_OFFLINE=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
r=$1
builds=${2:-"$r/sites"}
extra=()
if [[ ${3:-} == --batch ]]; then extra+=(--batch); fi
mkdir -p "$r"
export TRITON_CACHE_DIR="$PWD/$r/triton"
for mode in compile replay; do
  export TRITON_INTERPRET=0
  if [[ "$mode" == replay ]]; then export TRITON_INTERPRET=1; fi
  uv run --offline --no-project --with triton==3.9.0 --with numpy python -B scripts/mini_load_kernels.py \
    "$builds" "$r/$mode" --checkpoint staging/mini-fcd43a4 "${extra[@]}" | tee "$r/$mode.log"
done
