#!/usr/bin/env bash
# Run on a Linux staging host. Only the official digest and a Python wheel are needed.
set -euo pipefail
source "$(dirname "$0")/runtime.sh"
cd "$root"
base=$(lock_value stock_image)
python3 -m cdna2.stage "$@"
docker pull "$base"
docker run --rm --network none --entrypoint python3 "$base" -c \
  'import importlib.metadata as m,sys; v=m.version("vllm"); print(v); sys.exit(v.split("+")[0]!=sys.argv[1])' \
  "$(lock_value vllm)"
