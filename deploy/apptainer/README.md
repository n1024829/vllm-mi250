# Apptainer

Build the SIF directly from the [Apptainer recipe](apptainer.def). The recipe uses the same pinned base image, environment, version, Mooncake lock and installed paths as the [Dockerfile](../docker/Dockerfile); the [hygiene check](../../.github/hygiene.py) keeps them in sync. The project wheel is built and installed inside the container, and the pinned Mooncake ROCm wheel is downloaded, hash-verified and installed before the build runs the Mooncake smoke check.

Run from the checkout root because `%files` paths are relative to the working directory. For large builds, point `APPTAINER_TMPDIR` at disk-backed storage and use Apptainer 1.5 or later.

~~~sh
module load apptainer/1.5.0
bash scripts/build-container.sh --apptainer
# Direct build
apptainer build --fakeroot --build-arg VERSION=0.2.0 vllm-cdna2-0.2.0.sif deploy/apptainer/apptainer.def
~~~

## Local CPU checks

The [local validation](../../docs/research/2026-12-20-container-validation.md) used disk-backed `APPTAINER_TMPDIR` and Zstandard compression. For the smoke check and stock CLI, select the CPU per invocation and omit `--rocm`.

~~~sh
apptainer exec --cleanenv --env VLLM_TARGET_DEVICE=cpu,VLLM_CDNA2_ENABLE=0 vllm-cdna2-0.2.0.sif python /opt/cdna2/smoke.py
apptainer exec --cleanenv --env VLLM_TARGET_DEVICE=cpu,VLLM_CDNA2_ENABLE=0 vllm-cdna2-0.2.0.sif vllm --help
apptainer exec --cleanenv vllm-cdna2-0.2.0.sif \
  python /opt/cdna2/mooncake_smoke.py /opt/cdna2/mooncake.lock.json
~~~

The Mooncake smoke check verifies the installed wheel version, Store and Transfer Engine imports and construction, `mooncake_master --help`, HIP runtime loading and shared-library resolution without requiring a GPU or RDMA device.

## GPU serving

Set WEIGHTS to the checkpoint directory and SCRATCH to a private writable directory on the compute node. Run inside an allocated AMD Slurm job ([GPU access](../../CONTRIBUTING.md#gpu-access)). Confirm host ROCm access and use a fresh job cache.

~~~sh
mkdir -p "$SCRATCH"
export TRITON_CACHE_DIR=/scratch/triton TORCHINDUCTOR_CACHE_DIR=/scratch/inductor
export VLLM_CACHE_ROOT=/scratch/vllm HF_HOME=/scratch/hf
apptainer exec --rocm --bind "$WEIGHTS:/models:ro,$SCRATCH:/scratch" vllm-cdna2-0.2.0.sif \
  vllm serve /models --config /opt/cdna2/configs/mini-4k.yaml
~~~

Use --env VLLM_CDNA2_ENABLE=0 before the SIF name for the stock comparison. Confirm group access to /dev/kfd and /dev/dri on the host.
