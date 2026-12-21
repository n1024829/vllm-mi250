# CPU validation of Docker, Apptainer and Charliecloud

On 20 December 2026, `vllm-cdna2:0.2.0` passed **232 of 232 runtime tests** with zero skips on each of five deployment paths. Two independent builds used [d516372](https://github.com/n1024829/vllm-mi250/commit/d51637210eb3a4bb78c8c34a2f7e90591c1a9e99) on Ubuntu under WSL 2 with Docker 29.1.3. The first Docker-only check passed in 45 seconds with 17 warnings. The table records the separate cross-runtime build.

| Runtime and input | Stock CLI help | Tests passed | Warnings | Pytest time |
|---|---|---:|---:|---:|
| Docker, local image | Pass | 232 | 19 | 49.45 s |
| Apptainer 1.4.5, Docker daemon | Pass | 232 | 17 | 75.40 s |
| Apptainer 1.4.5, Docker save archive | Pass | 232 | 17 | 63.69 s |
| Charliecloud 0.43, Docker image | Pass | 232 | 17 | 75.76 s |
| Charliecloud 0.43, flattened Docker export | Pass | 232 | 17 | 40.56 s |

These are repeated runs of the same suite. Times exclude image conversion and do not measure inference speed. The host checks on `d516372` passed 528 CPU tests, 409 draft CPU tests, Ruff, wheel and import checks, and the pinned API checks against 3,745 Python files.

## Device selection

With automatic device detection, 229 tests passed. The Mini parser cases for 4K, shared 256K and independent 256K histories failed with `Failed to infer device type`. Stock `vllm --help` failed for the same reason.

Setting `VLLM_TARGET_DEVICE=cpu` on each invocation fixed all four failures. The image and tests stayed unchanged. Both Docker runs used `VLLM_CDNA2_ENABLE=0` to disable plugin registration. Follow the [CPU smoke checks](../guides/deployment.md#cpu-smoke-checks) and [offline runtime test instructions](../guides/testing.md#pinned-runtime) to repeat the checks.

The follow-up change for D1.1 sets both variables in the `--cpu` wrapper and before `runtime_cpu` collection. With neither variable supplied by the Docker command, the revised pytest setup passed all 232 tests in the cross-runtime image. The updated host suite passed 534 CPU tests including six new checks, plus 409 draft CPU tests.

## Conversion checks

The [Apptainer builds](../../deploy/apptainer/README.md) used disk-backed temporary storage and `--mksquashfs-args "-processors 6 -mem 1024M -comp zstd -Xcompression-level 3"`. Both SIF files ran without `--rocm`. The [Charliecloud checks](../../deploy/charliecloud/README.md) loaded the image environment from `ch/environment` or a separate copy for the flattened export.

Each route reproduced the installed plugin hash, both profile settings, the smoke script and all three YAML files. A marker under `/models` and a write to `/scratch` verified the mounts. Docker ran pytest without networking. Both HPC runtimes installed test dependencies from local wheels into writable scratch space and used Hugging Face offline mode.

## Checks and limits

- The [Dockerfile](../../deploy/docker/Dockerfile) built against the [pinned base](../../src/vllm_cdna2/data/runtime.lock.json). Installed Python, JSON and text files, all three YAML configs and the smoke script matched the checkout.
- The CPU helper matched the direct default smoke output. The default and untuned profiles selected the expected settings. `vllm-cdna2 doctor` succeeded.
- The offline suite covered the Mini configurations, parser, renderer, Triton compiler and interpreter. Stock CLI help exited successfully despite warnings about missing KFD topology and the `vllm._C_AVX2` extension.
- No model was served. GPU registration, parity and performance remain unverified. No GPU was booked or used.

## Build identity

| Component | Validated value |
|---|---|
| Python | 3.14.10 |
| vLLM | `0.35.0+rocm101` |
| PyTorch | `2.13.0+rocm10.1.0` |
| Base image digest | `sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7` |
| Docker-only image ID | `sha256:bd2b1cc2d90ec0d054f2f42ed0ad32d3334fc8a38dfba8f10755d5d98a303720` |
| Docker-only wheel SHA-256 | `d0c624125c84b51520ed9f643f076d649d87662d790d4b84c9818b220f4477b6` |
| Cross-runtime image ID | `sha256:625f96325f49afc6f4830cbe3d3fc9f5f92a5447952200d606131798c9385150` |
| Cross-runtime wheel SHA-256 | `ee70cda21ebde9bca37c09bb106ef9b89d3abc7ac1f7541d3b531a5a4d77ef40` |
| Installed plugin site hash | `3d60273ff1bb69fc483650cf8f40b8b53367d531f248ac856860a1974b953576` |

The temporary Docker-only image was removed after validation. Its logs are in `runs/container-d516372/`. The cross-runtime build retained the Docker image, save archive, primary SIF and Charliecloud directory locally. All raw evidence stays outside Git.
