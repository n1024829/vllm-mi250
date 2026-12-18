#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export HF_HUB_OFFLINE=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export TRITON_CACHE_DIR="$PWD/$2/triton"
mkdir -p "$2"
if [[ "${3:-}" == boundary ]]; then
  export TRITON_INTERPRET=1
  exec uv run --offline --no-project --with triton==3.9.0 --with numpy python -B scripts/reader_boundary.py "$1" "$2/boundary.json"
fi
for mode in compile replay; do
  export TRITON_INTERPRET=0
  if [[ "$mode" == replay ]]; then export TRITON_INTERPRET=1; fi
  uv run --offline --no-project --with triton==3.9.0 --with numpy python -B scripts/reader_offline.py "$1" "$2/$mode" | tee "$2/$mode.log"
done
