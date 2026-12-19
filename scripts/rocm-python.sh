#!/usr/bin/env bash
# Run pytest or cdna2.profile in the staged stock image and current checkout.
set -euo pipefail
source "$(dirname "$0")/runtime.sh"
cd "$root"
site=$(realpath -e "${CDNA2_PLUGIN_SITE:-staging/plugin/site}")
python3 -c 'from pathlib import Path; from cdna2.runtime import verified_site; import sys; print(verified_site(Path(sys.argv[1])))' "$site"
mkdir -p "${CDNA2_RESULTS:-runs/hardware}"
out=$(realpath -e "${CDNA2_RESULTS:-runs/hardware}")
results="type=bind,src=$out,dst=/results"
study=
capture=
verifier=
tail_study=
intuit=
pythonpath=/workspace:/opt/cdna2
sensitivity=
if [[ ${1:-} == --expert-sensitivity ]]; then
    shift
    [[ ${MI_JOB:-} == expert-sensitivity && -n ${INKLING2_MINI_CHECKPOINT:-} &&
       -z ${INKLING2_DSPARK_CHECKPOINT:-} && $# == 0 ]] || exit 2
    set -- -u -m scripts.mini_sensitivity_device --checkpoint /model --output /results
    sensitivity=1
elif [[ ${1:-} == --conv-tail-study ]]; then
    shift
    [[ $# == 3 && "$*" == "-m scripts.conv_tail_study --execute" && -f $out/job.json &&
       -n ${INKLING2_MINI_CHECKPOINT:-} ]] || exit 2
    tail_study=1
    pythonpath=/workspace:/workspace/tests:/opt/cdna2
elif [[ ${1:-} == --verifier-study || ${1:-} == --mini-width-study ]]; then
    module=scripts.verifier_study
    if [[ $1 == --mini-width-study ]]; then module=scripts.mini_width_study; fi
    shift
    [[ $# == 3 && "$*" == "-m $module --execute" && -f $out/job.json ]] || exit 2
    [[ -n ${INKLING2_DSPARK_CHECKPOINT:-} && -n ${INKLING2_MINI_CHECKPOINT:-} ]] || exit 2
    verifier=$(realpath -e "${CDNA2_VERIFIER_CONTROLS:?missing fixed gates}")
    baseline=$(realpath -e "${CDNA2_VERIFIER_BASE:?missing parity build}")
    inputs=$(realpath -e "${CDNA2_NATIVE_INPUTS:?missing native inputs}")
    [[ -f $inputs && -f $verifier/status.json && -f $baseline/build.json ]] || exit 2
    pythonpath=/workspace:/workspace/tests:/opt/cdna2
elif [[ ${1:-} == --intuit-study || ${1:-} == --mini-screen ]]; then
    module=scripts.intuit_study
    if [[ $1 == --mini-screen ]]; then
        module=scripts.mini_screen
        [[ ${MI_JOB:-} =~ ^mini-(screen|final-r[35]-c[12]|routes-c[12])$ ]] || exit 2
        [[ -z ${INKLING2_INTUIT_CHECKPOINT:-} ]] || exit 2
    else
        [[ ${MI_JOB:-} =~ ^intuit-r[35]-c[12]$ ]] || exit 2
    fi
    shift
    [[ $# == 5 && $1 == -m && $2 == "$module" && $3 == --job && $4 == "$MI_JOB" && $5 == --execute ]] || exit 2
    [[ -n ${INKLING2_DSPARK_CHECKPOINT:-} && -n ${INKLING2_MINI_CHECKPOINT:-} ]] || exit 2
    inputs=$(realpath -e "${CDNA2_NATIVE_INPUTS:?missing native inputs}")
    [[ -f $inputs ]] || exit 2
    if [[ $module == scripts.intuit_study ]]; then
        intuit=$(realpath -e "${INKLING2_INTUIT_CHECKPOINT:?missing Intuit MTP}")
        [[ -d $intuit && $intuit != "$(realpath -e "$INKLING2_DSPARK_CHECKPOINT")" ]] || exit 2
    fi
    study=$out/$MI_JOB
    mkdir "$study"
    results+=,readonly
    pythonpath=/workspace:/workspace/tests:/opt/cdna2
elif [[ ${1:-} == --native-study ]]; then
    shift
    [[ ${MI_JOB:-} =~ ^(native-r([35])-c([12]))-(eager|graph)$ ]] || exit 2
    study=$out/${BASH_REMATCH[1]}
    phase=${BASH_REMATCH[4]}
    expected=(-m scripts.dspark_device --execute --inputs /native-inputs.json --controls /results
              --repeats "${BASH_REMATCH[2]}" --concurrency "${BASH_REMATCH[3]}")
    mode=eager
    if [[ $phase == graph ]]; then mode=decode-graph; fi
    expected+=(--mode "$mode")
    received=("$@")
    graph_only=0
    if [[ $phase == graph && ${received[${#expected[@]}]:-} == --graph-only ]]; then
        graph_only=1
        expected+=(--graph-only)
    fi
    expected+=(--output "/native/$mode")
    # Bind the job name, execution mode and writable output before creating it.
    [[ $# == ${#expected[@]} ]] || exit 2
    for i in "${!expected[@]}"; do
        [[ ${received[i]} == "${expected[i]}" ]] || exit 2
    done
    inputs=$(realpath -e "${CDNA2_NATIVE_INPUTS:?missing native inputs}")
    [[ -f $inputs && ! -L $study && -n ${INKLING2_DSPARK_CHECKPOINT:-} ]] || exit 2
    if [[ $phase == eager || $graph_only == 1 ]]; then
        mkdir "$study"
    else
        [[ -f $study/eager/result.json && ! -L $study/eager && ! -L $study/eager/result.json
           && ! -e $study/decode-graph && ! -L $study/decode-graph ]] || exit 2
    fi
    results+=,readonly
    pythonpath=/workspace:/workspace/tests:/opt/cdna2
elif [[ ${1:-} == --decode-profile ]]; then
    shift
    case "${MI_JOB:-}" in
        profile-ordinary) method=none; [[ -z ${INKLING2_DSPARK_CHECKPOINT:-} ]] || exit 2 ;;
        profile-dspark) method=dspark; [[ -n ${INKLING2_DSPARK_CHECKPOINT:-} ]] || exit 2 ;;
        *) exit 2 ;;
    esac
    [[ $# == 5 && "$*" == "-m scripts.mi210.decode_profile --execute --method $method" ]] || exit 2
    capture=$out/$MI_JOB
    mkdir "$capture"
    results="type=bind,src=$capture,dst=/capture"
    pythonpath=/workspace:/workspace/tests:/opt/cdna2
fi
args=(--rm --init --pull never --network none --shm-size 8g -w /workspace
      --mount "type=bind,src=$root/cdna2,dst=/workspace/cdna2,readonly"
      --mount "type=bind,src=$root/tests,dst=/workspace/tests,readonly"
      --mount "type=bind,src=$root/pyproject.toml,dst=/workspace/pyproject.toml,readonly"
      --mount "type=bind,src=$site,dst=/opt/cdna2,readonly"
      --mount "$results"
      -e "PYTHONPATH=$pythonpath" -e PYTHONDONTWRITEBYTECODE=1 -e CDNA2_TEST_RESULTS=/results
      -e HF_HUB_OFFLINE=1 -e VLLM_USE_RUST_FRONTEND=0 -e VLLM_NO_USAGE_STATS=1)
if [[ -n $study || -n $capture || -n $verifier || -n $tail_study || -n $sensitivity ]]; then
    args+=(--mount "type=bind,src=$root/scripts,dst=/workspace/scripts,readonly")
fi
if [[ -n $verifier ]]; then
    args+=(--mount "type=bind,src=$inputs,dst=/native-inputs.json,readonly"
           --mount "type=bind,src=$verifier,dst=/controls,readonly"
           --mount "type=bind,src=$baseline,dst=/control,readonly")
fi
if [[ -n $study ]]; then
    args+=(--mount "type=bind,src=$inputs,dst=/native-inputs.json,readonly"
           --mount "type=bind,src=$study,dst=/native")
    if [[ -n $intuit ]]; then
        args+=(--mount "type=bind,src=$intuit,dst=/intuit,readonly")
    elif [[ ${module:-} == scripts.mini_screen ]]; then
        args+=(--mount "type=bind,src=$root/configs/dspark-workloads.json,dst=/workspace/configs/dspark-workloads.json,readonly")
    elif [[ $phase == graph && $graph_only == 0 ]]; then
        args+=(--mount "type=bind,src=$study/eager,dst=/native/eager,readonly")
    fi
fi
if [[ ${1:-} == --mini-response-policy ]]; then
    [[ ${2:-} == reserve64 || ${2:-} == reserve64-zero ]] || { echo 'Unsupported Mini response policy' >&2; exit 2; }
    args+=(-e "CDNA2_MINI_RESPONSE_POLICY=$2")
    shift 2
fi
if [[ ${1:-} == --cpu ]]; then
    shift
    if [[ -f $root/configs/mini-4k.yaml ]]; then
        args+=(--mount "type=bind,src=$root/configs/mini-4k.yaml,dst=/workspace/configs/mini-4k.yaml,readonly")
    fi
else
    args+=(--device /dev/kfd --device /dev/dri -e "ROCR_VISIBLE_DEVICES=${ROCR_VISIBLE_DEVICES:-0}"
           -e VLLM_PLUGINS=cdna2 -e CDNA2_INKLING=1 -e VLLM_ROCM_USE_AITER=0)
fi
if [[ -n ${CDNA2_TP2_P2P_DISABLE+x} ]]; then
    [[ " $* " == *" --tp 2 "* || " $* " == *" --tp=2 "* || " $* " == *" -m cdna2.topology --smoke "* ]] ||
        { echo 'Transport override requires --tp 2 or the two-rank smoke' >&2; exit 2; }
    [[ $CDNA2_TP2_P2P_DISABLE =~ ^[01]$ && ${ROCR_VISIBLE_DEVICES:-0} =~ ^[0-9]+,[0-9]+$ ]] ||
        { echo 'Require two ROCr indices and CDNA2_TP2_P2P_DISABLE=0 or 1' >&2; exit 2; }
    [[ ${NCCL_P2P_DISABLE-$CDNA2_TP2_P2P_DISABLE} == "$CDNA2_TP2_P2P_DISABLE" ]] ||
        { echo 'Conflicting transport settings' >&2; exit 2; }
    args+=(-e "NCCL_P2P_DISABLE=$CDNA2_TP2_P2P_DISABLE")
fi
if [[ ${ROCR_VISIBLE_DEVICES:-0} == *,* ]]; then args+=(-e NCCL_DEBUG=INFO); fi
if [[ -n ${INKLING2_MINI_CHECKPOINT:-} ]]; then
    model=$(realpath -e "$INKLING2_MINI_CHECKPOINT")
    args+=(--mount "type=bind,src=$model,dst=/model,readonly" -e INKLING2_MINI_CHECKPOINT=/model)
fi
if [[ -n ${INKLING2_DFLASH2_CHECKPOINT:-} ]]; then
    draft=$(realpath -e "$INKLING2_DFLASH2_CHECKPOINT")
    args+=(--mount "type=bind,src=$draft,dst=/draft,readonly")
fi
if [[ -n ${INKLING2_DSPARK_CHECKPOINT:-} ]]; then
    mtp=$(realpath -e "$INKLING2_DSPARK_CHECKPOINT")
    args+=(--mount "type=bind,src=$mtp,dst=/mtp,readonly" -e INKLING2_DSPARK_CHECKPOINT=/mtp)
fi
if [[ -z $study && -z $capture && -n ${CDNA2_KERNEL_CACHE:-} ]]; then
    # Reuse compilation artefacts only between trusted runs of this same build.
    cache=$(realpath -e "$CDNA2_KERNEL_CACHE")
    args+=(--mount "type=bind,src=$cache,dst=/kernel-cache"
           -e TRITON_CACHE_DIR=/kernel-cache/triton -e VLLM_CACHE_ROOT=/kernel-cache/vllm
           -e TORCHINDUCTOR_CACHE_DIR=/kernel-cache/inductor)
fi
if [[ -n ${CDNA2_REFERENCE_SCORES:-} ]]; then
    scores=$(realpath -e "$CDNA2_REFERENCE_SCORES")
    [[ -f $scores && ${CDNA2_REFERENCE_SHA256:-} =~ ^[a-f0-9]{64}$ ]] || exit 2
    args+=(--mount "type=bind,src=$scores,dst=/reference.json,readonly"
           -e CDNA2_REFERENCE_SCORES=/reference.json -e "CDNA2_REFERENCE_SHA256=$CDNA2_REFERENCE_SHA256")
fi
if [[ -n ${CDNA2_DIAGNOSTIC_SCORES:-} ]]; then
    scores=$(realpath -e "$CDNA2_DIAGNOSTIC_SCORES")
    test -f "$scores"
    args+=(--mount "type=bind,src=$scores,dst=/diagnostic-scores.json,readonly"
           -e CDNA2_DIAGNOSTIC_SCORES=/diagnostic-scores.json)
fi
if [[ -n ${INKLING2_CHECKPOINT:-} ]]; then
    small=$(realpath -e "$INKLING2_CHECKPOINT")
    args+=(--mount "type=bind,src=$small,dst=/small,readonly" -e INKLING2_CHECKPOINT=/small)
fi
if [[ -n ${CDNA2_TEST_WHEELS:-} ]]; then
    wheels=$(realpath -e "$CDNA2_TEST_WHEELS")
    args+=(--mount "type=bind,src=$wheels,dst=/test-wheels,readonly" --entrypoint bash)
    exec docker run "${args[@]}" "$(lock_value stock_image)" -ec '
        python3 -m pip install --no-index --find-links=/test-wheels --target=/tmp/test-deps \
            "pytest>=8,<10" "jsonschema>=4.18,<5"
        export PYTHONPATH="$PYTHONPATH:/tmp/test-deps"
        exec python3 "$@"
    ' bash "$@"
fi
exec docker run "${args[@]}" --entrypoint python3 "$(lock_value stock_image)" "$@"
