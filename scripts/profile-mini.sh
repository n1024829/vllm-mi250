#!/usr/bin/env bash
# Usage: bash scripts/profile-mini.sh /path/to/pinned/Mini /new/evidence/directory [profile options]
set -euo pipefail
: "${2:?Supply a local Mini checkpoint and a new output directory}"
export INKLING2_MINI_CHECKPOINT
INKLING2_MINI_CHECKPOINT=$(realpath -e "$1")
output=$(realpath -m "$2")
if [[ -e $output ]]; then echo "Choose a new output directory: $output" >&2; exit 2; fi
mkdir -p "$(dirname "$output")"
mkdir "$output"
export CDNA2_RESULTS="$output"
shift 2
exec bash "$(dirname "$0")/rocm-python.sh" -m cdna2.profile run \
    --checkpoint /model --output /results "$@"
