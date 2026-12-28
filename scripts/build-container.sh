#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
  echo "usage: $0 [--docker|--apptainer|--all]" >&2
  exit 2
}

mode=docker
if (($# > 1)); then usage; fi
case ${1:-} in
  ""|--docker) mode=docker ;;
  --apptainer) mode=apptainer ;;
  --all) mode=all ;;
  -h|--help) usage ;;
  *) usage ;;
esac

version=$(sed -n 's/^version = "\([^"]*\)"/\1/p' pyproject.toml | head -n 1)
base=$(sed -n 's/.*"stock_image": "\([^"]*\)".*/\1/p' src/vllm_cdna2/data/runtime.lock.json | head -n 1)
test -n "$version" && test -n "$base"
grep -Fq "$base" deploy/docker/Dockerfile || { echo "Image differs from runtime lock" >&2; exit 1; }
grep -Fq "From: $base" deploy/apptainer/apptainer.def || { echo "Image differs from runtime lock" >&2; exit 1; }

if [[ $mode == docker || $mode == all ]]; then
  # Archive only tracked recipe inputs, plus the Dockerfile resolved by -f.
  inputs=(
    pyproject.toml README.md LICENSE NOTICE THIRD_PARTY.md
    src configs scripts/smoke.py scripts/install_mooncake.py scripts/mooncake_smoke.py
    deploy/docker/Dockerfile
  )
  git ls-files -z -- "${inputs[@]}" |
    tar --null -T - -cf - |
    docker build -f deploy/docker/Dockerfile --build-arg "VERSION=$version" -t "vllm-cdna2:$version" -
fi

if [[ $mode == apptainer || $mode == all ]]; then
  command -v apptainer >/dev/null || { echo "Load an Apptainer module first" >&2; exit 1; }
  sif=${VLLM_CDNA2_SIF:-vllm-cdna2-$version.sif}
  opts=(--force --build-arg "VERSION=$version")
  if [[ $(id -u) -ne 0 ]]; then opts+=(--fakeroot); fi
  apptainer build "${opts[@]}" "$sif" deploy/apptainer/apptainer.def
fi
