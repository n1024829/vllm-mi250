#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH" UV_OFFLINE=1 HF_HUB_OFFLINE=1 UV_PYTHON_DOWNLOADS=never
export CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=.:scripts OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
builds=${1:?pass the directory containing the Mini attention builds}
out=$(mktemp -d "$builds/run.XXXXXXXX")
echo "$out"
export TRITON_CACHE_DIR="$PWD/$out/cache"
py=(uv run --offline --no-project --python 3.11 --with triton==3.9.0 --with numpy==2.4.6 python -B)
TRITON_INTERPRET=0 "${py[@]}" scripts/mini_attn_offline.py "$builds" "$out/compile"
TRITON_INTERPRET=1 "${py[@]}" scripts/mini_attn_offline.py "$builds" "$out/interpret"
