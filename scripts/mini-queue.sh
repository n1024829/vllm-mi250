#!/usr/bin/env bash
# One invocation per sequential tranche. All paths except the model are relative
# to the extracted build. No pulls, credential forwarding or networked engines.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MI210_EXPECTED_HOST:?set the authorised short hostname}"
test "$(hostname -s)" = "$MI210_EXPECTED_HOST"
: "${WORK_END_UTC:?set absolute UTC cutoff before the export reserve}"
: "${INKLING2_MINI_CHECKPOINT:?point to verified local Mini directory}"
end=$(date -u -d "$WORK_END_UTC" +%s)
mkdir -p data cache
exec 9>"$HOME/.mi210-mini.lock"
flock -n 9 || exit 3
test -z "$(docker ps -q)"
export ROCR_VISIBLE_DEVICES=0
export CDNA2_KERNEL_CACHE="$PWD/cache"
for entry in "$@"; do
    IFS=: read -r build job label <<< "$entry"
    test -n "$label"
    export CDNA2_PLUGIN_SITE="$PWD/staging/$build/site"
    export CDNA2_RESULTS="$PWD/data/$label"
    unset CDNA2_DIAGNOSTIC_SCORES
    common=(--checkpoint /model --output /results)
    testargs=(-m pytest -p no:cacheprovider -v --junitxml=/results/test-results.xml)
    cmd=(bash scripts/rocm-python.sh -u)
    limit=900
    case "$job" in
        smoke) cmd=(bash scripts/smoke-stock.sh "$CDNA2_PLUGIN_SITE" --gfx90a) ;;
        profile) cmd+=(-m cdna2.profile run "${common[@]}" --mode decode-graph --input-tokens 1024 --output-tokens 9 --requests 3) ;;
        sweep) cmd+=(-m cdna2.expert_timing "${common[@]}" --single) ;;
        packed) cmd+=(-m cdna2.packed_timing "${common[@]}") ;;
        schedule) cmd+=(-m cdna2.packed_timing "${common[@]}" --schedule) ;;
        linear) cmd+=(-m cdna2.linear_timing --output /results) ;;
        reference) cmd+=(-m cdna2.hf_reference --checkpoint /model --output /results/score.json) ;;
        layers) cmd+=(-m cdna2.layer_probe "${common[@]}") ;;
        unsplit) cmd+=(-m cdna2.layer_probe "${common[@]}" --unsplit) ;;
        checks)
            cmd+=("${testargs[@]}" --tier architecture tests/tiers/architecture/test_cdna2.py
                tests/tiers/architecture/test_cdna2_prodshape.py tests/tiers/architecture/test_m_independent.py
                tests/tiers/architecture/test_moe.py)
            limit=1800 ;;
        gpu|architecture)
            cmd+=("${testargs[@]}" --tier "$job")
            limit=1800 ;;
        model)
            export CDNA2_DIAGNOSTIC_SCORES="${MINI_SCORES:-$PWD/data/reference/score.json}"
            cmd+=("${testargs[@]}" --tier model --mini-mode decode-graph --probe-context-limit)
            limit=3600 ;;
        start0|start1)
            cmd+=(-m cdna2.bench run "${common[@]}" --mode decode-graph --full-matrix --engine "${job: -1}")
            limit=3300 ;;
        *) exit 2 ;;
    esac
    if (( $(date -u +%s) + limit + 90 >= end )); then
        echo "Insufficient time before $WORK_END_UTC for $entry"
        exit 4
    fi
    test "$(df -PB1 . | awk 'END{print $4}')" -gt 21474836480
    test ! -e "data/$label-$job.log"
    if [[ "$job" == start1 ]]; then
        test -s "$CDNA2_RESULTS/engine-0/metrics.json"
    else
        mkdir "$CDNA2_RESULTS"
    fi
    echo "$(date -u -Iseconds) BEGIN $entry"
    printf '%q ' timeout --signal=INT -k 75 "$limit" "${cmd[@]}" >"data/$label-$job.command"
    printf '\n' >>"data/$label-$job.command"
    python3 -u -m cdna2.mini_monitor "data/$label-$job.jsonl" 9>&- &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true' EXIT
    rc=0
    timeout --signal=INT -k 75 "$limit" "${cmd[@]}" >"data/$label-$job.log" 2>&1 || rc=$?
    kill "$monitor" || true
    wait "$monitor" || true
    trap - EXIT
    echo "$(date -u -Iseconds) END $entry exit=$rc"
    test -z "$(docker ps -q)"
    if (( rc != 0 )); then
        case "$job" in
            profile|layers|unsplit|model|sweep|packed) echo "Retaining diagnostic failure for inspection" ;;
            *) exit "$rc" ;;
        esac
    fi
done
