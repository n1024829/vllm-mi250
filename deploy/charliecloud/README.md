# Charliecloud

Use [ch-convert](https://charliecloud.io/latest/ch-convert) to unpack the Docker image into a new directory. For a flattened tarball use docker export on a created container and ch-convert -i tar -o dir rootfs.tar cdna2-root. A Docker save archive has a different layout.

~~~sh
ch-convert -i docker -o dir vllm-cdna2:0.2.0 cdna2-root
~~~

## Local CPU checks

Load the image environment first, then select the CPU and disable plugin registration. For a flattened tarball, save the environment before export with `docker image inspect vllm-cdna2:0.2.0 --format '{{range .Config.Env}}{{println .}}{{end}}' > docker-env` and substitute `docker-env` for `cdna2-root/ch/environment` as in the [local validation](../../docs/research/2026-12-20-container-validation.md).

~~~sh
ch-run --set-env=cdna2-root/ch/environment --set-env=VLLM_TARGET_DEVICE=cpu --set-env=VLLM_CDNA2_ENABLE=0 ./cdna2-root -- python /opt/cdna2/smoke.py
ch-run --set-env=cdna2-root/ch/environment --set-env=VLLM_TARGET_DEVICE=cpu --set-env=VLLM_CDNA2_ENABLE=0 ./cdna2-root -- vllm --help
~~~

## GPU serving

Set WEIGHTS to a read-only checkpoint directory and SCRATCH to private writable storage. The [ch-run mount rules](https://charliecloud.io/latest/ch-run) expose host devices through /dev. Confirm that the job can access /dev/kfd and /dev/dri before starting. Run inside an allocated AMD Slurm job ([GPU access](../../CONTRIBUTING.md#gpu-access)) or another approved device allocation.

~~~sh
mkdir -p "$SCRATCH"
export TRITON_CACHE_DIR=/scratch/triton TORCHINDUCTOR_CACHE_DIR=/scratch/inductor
export VLLM_CACHE_ROOT=/scratch/vllm HF_HOME=/scratch/hf
export VLLM_USE_RUST_FRONTEND=0 VLLM_ROCM_USE_AITER=0 VLLM_NO_USAGE_STATS=1
export VLLM_CDNA2_ENABLE=1 VLLM_CDNA2_PROFILE=default
ch-run --bind "$WEIGHTS:/models" --bind "$SCRATCH:/scratch" ./cdna2-root -- \
  vllm serve /models --config /opt/cdna2/configs/mini-4k.yaml
~~~

Set VLLM_CDNA2_ENABLE=0 to disable plugin registration. Run the deployment smoke check before attempting a benchmark.
