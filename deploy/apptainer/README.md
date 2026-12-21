# Apptainer

Convert the Docker build on a host with the daemon, or transfer a Docker save archive and build from it on a daemonless host. See the [Apptainer image guide](https://apptainer.org/docs/user/latest/docker_and_oci.html).

~~~sh
apptainer build cdna2.sif docker-daemon://vllm-cdna2:0.2.0
# Alternative archive workflow
docker save -o cdna2.tar vllm-cdna2:0.2.0
apptainer build cdna2-offline.sif docker-archive://cdna2.tar
~~~

## Local CPU checks

Use either SIF. The [local validation](../../docs/research/2026-12-20-container-validation.md) used disk-backed `APPTAINER_TMPDIR` and Zstandard compression. For the smoke check and stock CLI, select the CPU per invocation and omit `--rocm`.

~~~sh
apptainer exec --cleanenv --env VLLM_TARGET_DEVICE=cpu,VLLM_CDNA2_ENABLE=0 cdna2.sif python /opt/cdna2/smoke.py
apptainer exec --cleanenv --env VLLM_TARGET_DEVICE=cpu,VLLM_CDNA2_ENABLE=0 cdna2.sif vllm --help
~~~

## GPU serving

Set WEIGHTS to the checkpoint directory and SCRATCH to a private writable directory on the compute node. For AMD Slurm batch jobs, [standing approval](../../CONTRIBUTING.md#gpu-access) covers GPU use inside the allocation. Confirm host ROCm access and use a fresh job cache.

~~~sh
mkdir -p "$SCRATCH"
export TRITON_CACHE_DIR=/scratch/triton TORCHINDUCTOR_CACHE_DIR=/scratch/inductor
export VLLM_CACHE_ROOT=/scratch/vllm HF_HOME=/scratch/hf
apptainer exec --rocm --bind "$WEIGHTS:/models:ro,$SCRATCH:/scratch" cdna2.sif \
  vllm serve /models --config /opt/cdna2/configs/mini-4k.yaml
~~~

Use --env VLLM_CDNA2_ENABLE=0 before the SIF name for the stock comparison. Confirm group access to /dev/kfd and /dev/dri on the host.
