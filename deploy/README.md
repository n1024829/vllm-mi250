# Deployment

Build the [Docker image](docker/Dockerfile) from the project root with `bash scripts/build-container.sh`. The [deployment guide](../docs/guides/deployment.md) covers CPU smoke checks, stock controls and device access.

The [20 December 2026 Docker validation](../docs/research/2026-12-20-container-validation.md) passed on CPU with `VLLM_TARGET_DEVICE=cpu`. GPU validation and the [Apptainer](apptainer/README.md) and [Charliecloud](charliecloud/README.md) conversions remain unverified.
