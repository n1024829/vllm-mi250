#!/usr/bin/env bash
# A single already-authorised local MI210 job. No VM, provider or queue operations.
set -euo pipefail
[[ ${1:-} == --local-mi210 && $# == 3 ]] || exit 2
cd "$(dirname "$0")/.."
arm=$2
job=$3
case "$arm:$job" in
    pair:screen|pair:components|control:linear) ;;
    control:gates|pair:gates|control:profile|pair:profile) ;;
    control:start[01]|pair:start[01]) ;;
    *) exit 2 ;;
esac
: "${PREFILL_BUILDS:?}" "${PREFILL_RESULTS:?}" "${PREFILL_CACHE:?}" "${INKLING2_MINI_CHECKPOINT:?}"
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 ROCR_VISIBLE_DEVICES=0
unset CDNA2_DIAGNOSTIC_SCORES INKLING2_DSPARK_CHECKPOINT INKLING2_DFLASH2_CHECKPOINT INKLING2_CHECKPOINT
export CDNA2_PLUGIN_SITE="$PREFILL_BUILDS/$arm/site"
root=$PREFILL_RESULTS
dest=$root/$arm
export CDNA2_RESULTS="$dest" CDNA2_KERNEL_CACHE="$PREFILL_CACHE/$arm"
rocm() { bash scripts/rocm-python.sh "$@"; }
helper() { rocm tests/inkling_helpers/prefill_device.py --local-mi210 "$job"; }
suite() {
    local tier=$1
    shift
    local cpu=()
    if [[ $tier == runtime_cpu ]]; then cpu=(--cpu); fi
    rocm "${cpu[@]}" -m pytest --tier "$tier" -q --mini-collection="/results/$tier.collection.json" \
        --junitxml="/results/$tier.xml" "$@"
}
case "$job" in
    screen|linear)
        # Standalone operations can run before ordinary model qualification.
        python3 scripts/prefill_stage.py "$PREFILL_BUILDS" --verify
        export CDNA2_RESULTS="$root/$job-only" CDNA2_KERNEL_CACHE="$PREFILL_CACHE/$job-only"
        [[ ! -e $CDNA2_RESULTS && ! -e $CDNA2_KERNEL_CACHE ]] || exit 2
        helper
        exit ;;
esac
: "${CDNA2_REFERENCE_SCORES:?}" "${CDNA2_REFERENCE_SHA256:?}"
audit() { python3 scripts/prefill_bench.py "$PREFILL_BUILDS" "$1" "$root" "$CDNA2_REFERENCE_SCORES"; }
audit check
case "$job" in
    components)
        [[ ! -e $dest && ! -e $CDNA2_KERNEL_CACHE ]] || exit 2
        helper ;;
    gates)
        audit components
        [[ ! -e $dest/runtime_cpu.xml && ! -e $dest/gates-completed ]] || exit 2
        if [[ $arm == control ]]; then [[ ! -e $dest && ! -e $CDNA2_KERNEL_CACHE ]] || exit 2; fi
        suite runtime_cpu tests/tiers/runtime_cpu/test_{compiler,inkling_parser,inkling_renderer,loop_config,processing}.py
        bash scripts/smoke-stock.sh "$CDNA2_PLUGIN_SITE" --gfx90a
        suite gpu tests/tiers/gpu/test_{device,nv_quantize,review_gpu}.py
        suite architecture tests/tiers/architecture/test_{attention,cdna2,cdna2_prodshape,core_ops,m_independent,moe,tiny_model}.py
        for mode in eager decode-graph; do
            export CDNA2_RESULTS="$dest/$mode"
            suite model tests/tiers/model/test_serving.py --mini-mode "$mode" --tp 1 --checkpoint /model
        done
        touch "$dest/gates-completed" ;;
    profile)
        test -f "$dest/gates-completed"
        rocm -m cdna2.profile run --checkpoint /model --output /results/profile --mode decode-graph \
            --input-tokens 1024 --output-tokens 128 --requests 5 --phase-counters ;;
    start0|start1)
        audit prerequisites
        case "$arm:$job" in
            pair:start0) test -f "$root/control/start0/complete" ;;
            pair:start1) test -f "$root/pair/start0/complete" ;;
            control:start1) test -f "$root/pair/start1/complete" ;;
        esac
        file=$dest/hbm-${job#start}.jsonl
        [[ ! -e $file && ! -e $dest/$job ]] || exit 2
        python3 -u -c 'import time,json
from cdna2.telemetry import snapshot
while True:
    print(json.dumps(dict(t=time.time(),clock=time.perf_counter(),**snapshot())))
    time.sleep(1)' > "$file" &
        sampler=$!
        trap 'kill "$sampler" 2>/dev/null || true' EXIT
        helper
        kill -0 "$sampler"
        touch "$dest/$job/complete" ;;
esac
