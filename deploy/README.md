# Deployment

Build the [Docker image](docker/Dockerfile) from the project root with bash scripts/build-container.sh. The [deployment guide](../docs/guides/deployment.md) covers CPU smoke checks, stock controls and device access. Convert the resulting image for [Apptainer](apptainer/README.md) or [Charliecloud](charliecloud/README.md). These recipes await a container host and an authorised device check.
