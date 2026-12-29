# Deployment

Build the images from the project root with `bash scripts/build-container.sh`:

- `--docker` (default) builds the Docker image `vllm-cdna2:0.2.0` from the [Dockerfile](docker/Dockerfile).
- `--apptainer` builds `vllm-cdna2-0.2.0.sif` from the [Apptainer recipe](apptainer/apptainer.def).
- `--all` builds both.

Both recipes compile the project wheel inside the build container from the checkout source using the base image's setuptools, then install only that wheel; the wheel build queries no package index. Each recipe also downloads the pinned `mooncake-transfer-engine-rocm` wheel from its locked HTTPS URL, verifies its SHA-256 and installs it without dependencies or a package index; the base image supplies the locked dependencies. Both recipes use the same pinned base digest, version, environment variables, configs, Mooncake lock, smoke helpers and installed paths, and run the Mooncake smoke check during the build. The [hygiene check](../.github/hygiene.py) fails if the recipes or Mooncake lock drift. For direct recipe builds, pass a `VERSION` matching `pyproject.toml` and keep the Dockerfile defaults in sync. For Apptainer, run from the checkout root because `%files` paths are relative to the working directory, and point `APPTAINER_TMPDIR` at disk-backed storage for large builds. Use `VLLM_CDNA2_SIF` to choose another SIF output path.

The [deployment guide](../docs/guides/deployment.md) covers CPU smoke checks, stock controls, local weights and device access. The [20 December 2026 CPU checks](../docs/research/2026-12-20-container-validation.md) passed in Docker, Apptainer and Charliecloud.
