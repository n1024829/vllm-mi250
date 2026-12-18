#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export HF_HUB_OFFLINE=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
mkdir "$2"
export TRITON_CACHE_DIR="$PWD/$2/triton"
for mode in 0 1; do
  TRITON_INTERPRET=$mode uv run --offline --no-project --with triton==3.9.0 --with numpy python -B scripts/prefill_four.py "$1" "$2/$mode" staging/mini-fcd43a4 --tiles "${3:-4}" | tee "$2/$mode.log"
done
