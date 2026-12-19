#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export HF_HUB_OFFLINE=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export TRITON_CACHE_DIR="$PWD/$2/triton"
if [[ $# == 4 ]]; then
  TRITON_INTERPRET=1 uv run --offline --no-project --with triton==3.9.0 --with numpy \
    python -B scripts/mini100_full.py "$1" "$4" "$3" "$2/full.json"
  exit
fi
for mode in compile replay; do
  export TRITON_INTERPRET=0
  if [[ "$mode" == replay ]]; then export TRITON_INTERPRET=1; fi
  uv run --offline --no-project --with triton==3.9.0 --with numpy \
    python -B scripts/mini100_offline.py "$1" "$2/$mode" "$3"
done
