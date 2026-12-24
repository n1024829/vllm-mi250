# R1.23 · Match the installed runtime CPU package

The [wheel check](../../.github/check_wheel.py) checks package membership
at build time. [Runtime testing](../guides/testing.md) can involve a
different image and installation. A stale module in the interpreter's
selected package or a source checkout shadowing it can invalidate the
result even if the wheel digest matches. This is a validation risk, not
an attribution of the failure in [job 12081](https://github.com/n1024829/vllm-mi250/pull/50#issuecomment-8034133172).

Use the [optional checker](../../scripts/runtime_wheel.py) on an approved
private CPU runner only. Start a fresh pinned container without network,
GPU devices, checkpoint mounts or user site packages. Independently verify
the image, clean read-only checkout, checker revision, build provenance
and expected wheel digest. Use the target checkout as working directory.
Install its offline test dependencies first. Use a fresh temporary directory
for `SITE` and an absolute path for the reviewed `CHECKER`.

```sh
set -eu
export VLLM_TARGET_DEVICE=cpu VLLM_CDNA2_ENABLE=0 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
python -B -m pip install --no-compile --no-deps --no-index --target "$SITE" "$WHEEL"
PYTHONPATH="$SITE" python -B "$CHECKER" "$WHEEL" "$EXPECTED_WHEEL_SHA256"
```

Require byte-identical package file sets across checkout, wheel and
installation. Use clean directories: bytecode, extra modules, duplicate
members and symlinks are rejected. The same interpreter then runs the
full runtime CPU tier. Require a successful exit, normal test counts, no
skips and the final matching digest. Preserve the source and image IDs
with the private receipt. A matching package alone cannot verify those
IDs, dependencies, other interpreters or device behavior. This tool
assumes trusted inputs and does not isolate arbitrary code.

Discard the temporary installation to roll back. No controller change,
model execution or GPU claim. Keep the existing test and release gates.
