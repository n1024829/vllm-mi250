#!/usr/bin/env bash
# Explicit execution only, on an already authorised single-device host.
set -euo pipefail
cd "$(dirname "$0")/.."
action=${1:---dry-run}
case "$action" in
    --dry-run) ;;
    --execute)
        : "${INKLING2_MINI_CHECKPOINT:?missing target}"
        : "${INKLING2_DSPARK_CHECKPOINT:?missing Mini MTP directory}"
        : "${INKLING2_DFLASH2_CHECKPOINT:?missing Inco draft directory}"
        : "${CDNA2_PLUGIN_SITE:?missing plugin site}"
        : "${CDNA2_RESULTS:?missing fresh results path}"
        : "${ROCR_VISIBLE_DEVICES:?select exactly one MI210}"
        [[ "$ROCR_VISIBLE_DEVICES" =~ ^[0-9]+$ && ! -e "$CDNA2_RESULTS" ]]
        mkdir -p "$CDNA2_RESULTS"
        python3 - "$CDNA2_PLUGIN_SITE" <<'PY'
import sys
from pathlib import Path
from cdna2.io import read, sha
from cdna2.runtime import verified_site
site = Path(sys.argv[1]).resolve()
print(verified_site(site))
build = read(site.parent / "build.json")
if (build["mini_expert_warps"], build["mini_projection"], build["mini_linear"], build["mini_decode_waves"]) != (
        2, "lut-32x128+lut-32x64", read("scripts/mini-mi210-linear.json"), 3):
    raise ValueError("Different Mini launch settings")
for path in Path("cdna2").rglob("*"):
    if path.suffix in (".py", ".json") and sha(path) != sha(site / path):
        raise ValueError(f"Controller and packaged source differ at {path}")
PY
        ;;
    *) echo "Expected --dry-run or --execute" >&2; exit 2 ;;
esac
step() {
    local name=$1
    shift
    if [[ "$action" == --dry-run ]]; then
        printf '%q ' "$@"
        printf '\n'
    else
        "$@" 2>&1 | tee "$CDNA2_RESULTS/$name.log"
    fi
}
site=${CDNA2_PLUGIN_SITE:-staging/dspark-a/site}
step parser bash scripts/smoke-stock.sh "$site"
step runtime bash scripts/rocm-python.sh --cpu -m pytest --tier runtime_cpu \
    tests/tiers/runtime_cpu/test_dspark.py tests/tiers/runtime_cpu/test_dflash.py
step register bash scripts/smoke-stock.sh "$site" --gfx90a
step kernels bash scripts/rocm-python.sh -m pytest --tier gpu \
    tests/tiers/gpu/test_dspark.py tests/tiers/gpu/test_dflash.py
step smoke bash scripts/rocm-python.sh -m cdna2.spec_bench --method dspark --mode eager --smoke --output /results/smoke
step eager bash scripts/rocm-python.sh -m cdna2.spec_bench --method all --mode eager --output /results/eager
step graph bash scripts/rocm-python.sh -m cdna2.spec_bench --method all --mode decode-graph \
    --eager-results /results/eager --output /results/graph
