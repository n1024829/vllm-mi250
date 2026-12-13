#!/usr/bin/env bash
# One manually admitted local job on an already authorised, protected MI210.
# No provider client, downloads, remote login or queue. Never used by dry runs.
set -euo pipefail
cd "$(dirname "$0")/.."
pair=${1:?pair A or B}
arm=${2:?control or candidate letter}
job=${3:?gates, profile, start0 or start1}
[[ $pair == A || $pair == B ]] && [[ $arm == control || $arm == "$pair" ]] || exit 2
case $job in gates|profile|start0|start1) ;; *) exit 2 ;; esac
: "${FUSION_BUILDS:?}" "${FUSION_RESULTS:?}" "${FUSION_CACHE:?}" "${INKLING2_MINI_CHECKPOINT:?}"
: "${CDNA2_REFERENCE_SCORES:?}" "${CDNA2_REFERENCE_SHA256:?}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 ROCR_VISIBLE_DEVICES=0
unset CDNA2_DIAGNOSTIC_SCORES INKLING2_DSPARK_CHECKPOINT INKLING2_DFLASH2_CHECKPOINT INKLING2_CHECKPOINT
root=$FUSION_RESULTS/$pair
dest=$root/$arm
export CDNA2_PLUGIN_SITE="$FUSION_BUILDS/$arm/site"
export CDNA2_KERNEL_CACHE="$FUSION_CACHE/$pair/$arm"
audit=(python3 scripts/fusion_bench.py "$FUSION_BUILDS" "$pair")
"${audit[@]}" check "$root" "$CDNA2_REFERENCE_SCORES"
rocm() { bash scripts/rocm-python.sh "$@"; }

suite() {
    local tier=$1
    shift
    local cpu=()
    if [[ $tier == runtime_cpu ]]; then cpu=(--cpu); fi
    rocm "${cpu[@]}" -m pytest --tier "$tier" -q --mini-collection="/results/$tier.collection.json" \
        --junitxml="/results/$tier.xml" "$@"
}

export CDNA2_RESULTS="$dest"
case $job in
gates)
    [[ ! -e $dest && ! -e $CDNA2_KERNEL_CACHE ]] || exit 2
    mkdir -p "$dest" "$CDNA2_KERNEL_CACHE"
    suite runtime_cpu tests/tiers/runtime_cpu/test_{compiler,inkling_parser,inkling_renderer,loop_config,processing}.py
    bash scripts/smoke-stock.sh "$CDNA2_PLUGIN_SITE" --gfx90a
    suite gpu tests/tiers/gpu/test_{device,nv_quantize,review_gpu}.py
    suite architecture tests/tiers/architecture/test_{attention,cdna2,cdna2_prodshape,core_ops,m_independent,moe,tiny_model}.py
    rocm -m cdna2.fusion_probe "$arm" --checkpoint /model --output /results/probe
    for mode in eager decode-graph; do
        export CDNA2_RESULTS="$dest/$mode"
        suite model tests/tiers/model/test_serving.py --mini-mode "$mode" --tp 1 --checkpoint /model
    done
    touch "$dest/gates-completed"
    ;;
profile)
    test -f "$dest/gates-completed"
    rocm -m cdna2.profile run --checkpoint /model --output /results/profile --mode decode-graph \
        --input-tokens 1024 --output-tokens 128 --requests 5 --phase-counters
    ;;
start0|start1)
    "${audit[@]}" prerequisites "$root" "$CDNA2_REFERENCE_SCORES"
    engine=${job#start}
    file=$dest/hbm-$engine.jsonl
    [[ ! -e $file ]] || exit 2
    python3 -u -c 'import time,json
from cdna2.telemetry import snapshot
while True:
    print(json.dumps(dict(t=time.time(),clock=time.perf_counter(),**snapshot())))
    time.sleep(1)' > "$file" &
    sampler=$!
    trap 'kill "$sampler" 2>/dev/null || true' EXIT
    rocm -m cdna2.bench run --checkpoint /model --output /results/timing --mode decode-graph \
        --full-matrix --serial-only --engine "$engine"
    kill -0 "$sampler"
    ;;
esac
