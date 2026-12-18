#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export HF_HUB_OFFLINE=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export TRITON_CACHE_DIR="$PWD/$1/triton"
for mode in 0 1; do
  TRITON_INTERPRET=$mode uv run --offline --no-project --with triton==3.9.0 --with numpy \
    python -B scripts/mini_wave64_offline.py "$1/sites" "$1" "$2"
done
