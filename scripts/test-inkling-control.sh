#!/usr/bin/env bash
# Replay the original gates from the frozen image built by build-inkling.sh.
set -euo pipefail
: "${3:?Usage: test-inkling-control.sh STAGING t0|t1|t2|t3|small|extended NEW_RESULT_DIR}"
stage=$(realpath -e "$1")
image=$(cat "$stage/inkling-image-id")
[[ $image =~ ^sha256:[a-f0-9]{64}$ ]]
mkdir -p "$(dirname "$3")"
mkdir "$3"
out=$(realpath -e "$3")
args=(--rm --init --pull never --network none --entrypoint bash
      -e RESULT_DIR=/results --mount "type=bind,src=$out,dst=/results")
case "$2" in
    t0) run=(/usr/local/bin/inkling-verify);;
    t1) run=(/tests/t1-cpu.sh);;
    t2|t3|small|extended)
        args+=(--device /dev/kfd --device /dev/dri --shm-size 8g)
        if [[ -n ${ROCR_VISIBLE_DEVICES:-} ]]; then args+=(-e ROCR_VISIBLE_DEVICES); fi
        case "$2" in
            t2) run=(/tests/t2-gfx90a.sh);;
            t3)
                model=$(realpath -e "${INKLING2_MINI_CHECKPOINT:?Supply the local Mini snapshot}")
                args+=(--mount "type=bind,src=$model,dst=/model,readonly" -e INKLING2_MINI_CHECKPOINT=/model
                       -e "GPU_COUNT=${GPU_COUNT:-1}" -e RUN_FULL_VALIDATION=1)
                run=(/tests/t3-serve-smoke.sh);;
            small)
                model=$(realpath -e "${INKLING2_CHECKPOINT:?Supply the local Small snapshot}")
                args+=(--mount "type=bind,src=$model,dst=/model,readonly" -e INKLING2_CHECKPOINT=/model -w /opt/vllm)
                run=(-ec 'exec python3 -m pytest -q -p no:cacheprovider --junitxml=/results/small.xml tests/models/inkling2/test_cdna2.py -k real_checkpoint');;
            extended)
                args+=(-w /opt/vllm)
                run=(-ec 'exec python3 -m pytest -ra -p no:cacheprovider --junitxml=/results/extended.xml "$@"'
                     bash tests/models/inkling2/{test_allreduce,test_dspark,test_vision,test_processing,test_model}.py
                     -k 'not tiny_looped');;
        esac;;
    *) echo "Unknown Inkling control gate: $2" >&2; exit 2;;
esac
docker run "${args[@]}" "$image" "${run[@]}" 2>&1 | tee "$out/gate.log"
if [[ $2 == small ]]; then
    python3 - "$out/small.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

cases = ET.parse(sys.argv[1]).findall(".//testcase")
if len(cases) != 1 or cases[0].find("skipped") is not None:
    raise SystemExit("Small checkpoint gate requires one executed eight-die test")
PY
fi
