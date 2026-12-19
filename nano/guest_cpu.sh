#!/usr/bin/env bash
# Run the CPU differential using the two runtime layers of the locked vLLM image.
# Use bash nano/guest_cpu.sh LAYERS RUNTIME MODEL PLAN REFERENCE OUT --sha256 HASH
set -euo pipefail
layers=$(realpath "$1")
runtime=$(realpath -m "$2")
shift 2
export PATH="$HOME/.local/bin:$PATH" PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 HF_HUB_OFFLINE=1
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES=''
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 UV_PYTHON_DOWNLOADS=never
pkg="$runtime/usr/local/lib/python3.14/dist-packages"
if [[ ! -e "$runtime" ]]; then
  # These OCI blobs are zstd-compressed despite the local .tgz filenames.
  (
    cd "$layers"
    sha256sum --check <<'SUMS'
6dfd89e7ccdf9169f6a57ac38332da844b37b920f32e5a0ee62f14162fd840f3  layer-7.tgz
b1beb192c4727606425335261d6f353b4c0ef9425803953814630b572dbd7020  layer-8.tgz
SUMS
  )
  mkdir -m 700 "$runtime"
  for i in 7 8; do
    tar -I zstd -xf "$layers/layer-$i.tgz" -C "$runtime" --no-same-owner usr/local/lib/python3.14/dist-packages
  done
  uv venv --python /usr/bin/python3.14 "$runtime/venv"
  uv pip install --python "$runtime/venv/bin/python" --link-mode copy safetensors==0.8.0
fi
(
  cd "$pkg"
  sha256sum --check <<'SUMS'
12f4149a238e3bfdc254f0e9b3b3480362c87fada9d4679a31af430edc801fc2  torch/lib/libtorch_cpu.so
9cece27317b59d70fc6737185757f2c1d0eb76f6fa01bafd7cbc40a064d0839a  _rocm_sdk_core/lib/host-math/lib/librocm-openblas.so.0
SUMS
)
export PYTHONPATH="$pkg:.:nano:scripts"
export LD_LIBRARY_PATH="$pkg/_rocm_sdk_devel/lib:$pkg/_rocm_sdk_devel/lib/rocm_sysdeps/lib:$pkg/_rocm_sdk_core/lib:$pkg/_rocm_sdk_core/lib/rocm_sysdeps/lib"
case ${1:-} in
  --ordered-replay) shift; exec "$runtime/venv/bin/python" -B -u nano/ordered_replay.py "$@" ;;
  --rounding-followup) shift; exec "$runtime/venv/bin/python" -B -u nano/rounding_followup.py "$@" ;;
esac
if [[ ${1:-} == --layer0 ]]; then
  shift
  [[ ${1:-} == prepare || ${1:-} == rehearse ]] || { echo 'Expected prepare or rehearse' >&2; exit 2; }
  exec "$runtime/venv/bin/python" -B -u nano/layer0_study.py "$@"
fi
exec "$runtime/venv/bin/python" -B -u nano/guest_cpu.py "$@"
