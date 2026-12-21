# Deployment

Build the [Docker image](docker/Dockerfile) from the project root with `bash scripts/build-container.sh`. The [deployment guide](../docs/guides/deployment.md) covers CPU smoke checks, stock controls and device access.

The build helper passes the project version to Docker and sends only that wheel. For a direct Docker build, build the current wheel first with `uv build --wheel`. The Dockerfile selects the exact wheel by version and fails if it is missing. Keep its default `ARG VERSION` in sync with `pyproject.toml` when releasing.

The [20 December 2026 CPU checks](../docs/research/2026-12-20-container-validation.md) passed in Docker and both conversion paths for [Apptainer](apptainer/README.md) and [Charliecloud](charliecloud/README.md). For large conversions, point `TMPDIR` at disk-backed storage and set `APPTAINER_TMPDIR` to the same directory. GPU validation remains pending.
