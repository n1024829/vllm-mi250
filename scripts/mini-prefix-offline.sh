#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export HF_HUB_OFFLINE=1 UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:scripts
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export TRITON_CACHE_DIR="$PWD/$2/triton"
mkdir -p "$2"
case "${3:-}" in ''|compile|replay|long) ;; *) exit 2 ;; esac
for mode in compile replay long; do
  if [[ -n "${3:-}" && "$3" != "$mode" ]]; then continue; fi
  export TRITON_INTERPRET=0
  opts=()
  if [[ "$mode" != compile ]]; then export TRITON_INTERPRET=1; fi
  if [[ "$mode" == long ]]; then opts+=(--long); fi
  uv run --offline --no-project --with triton==3.9.0 --with numpy python -B scripts/mini_prefix_offline.py "$1" "$2/$mode" "${opts[@]}" | tee "$2/$mode.log"
done
