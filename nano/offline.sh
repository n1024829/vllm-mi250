#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" UV_OFFLINE=1 HF_HUB_OFFLINE=1 UV_PYTHON_DOWNLOADS=never
export CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=.:nano:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
r="${1:-runs/nano-port}"
mkdir -p "$r"
export TRITON_CACHE_DIR="$PWD/$r/cache"
r=$(mktemp -d "$r/run.XXXXXXXX")
echo "$r"
py=(uv run --offline --no-project --python 3.11 --with triton==3.9.0 --with numpy==2.4.6 python -B)
for mode in compile interpret; do
    flag=0
    if [[ $mode == interpret ]]; then flag=1; fi
    TRITON_INTERPRET=$flag "${py[@]}" nano/offline.py "$mode" "$r"
done
