# CPU validation of the unified Docker image

On 20 December 2026, `vllm-cdna2:0.2.0` passed **232 of 232 runtime tests** in 45 seconds with zero skips and 17 dependency warnings. The run used a clean export of [d516372](https://github.com/n1024829/vllm-mi250/commit/d51637210eb3a4bb78c8c34a2f7e90591c1a9e99) on Ubuntu under WSL2 with Docker 29.1.3. No GPU devices were visible inside the container.

## Device selection

With automatic device detection, 229 tests passed. The Mini parser cases for 4K, shared 256K and independent 256K histories failed with `Failed to infer device type`. Stock `vllm --help` failed for the same reason.

Setting `VLLM_TARGET_DEVICE=cpu` on each invocation fixed all four failures. The image and tests stayed unchanged. Both runs used `VLLM_CDNA2_ENABLE=0` to disable plugin registration. Follow the [CPU smoke checks](../guides/deployment.md#cpu-smoke-checks) and [offline runtime test instructions](../guides/testing.md#pinned-runtime) to repeat the checks.

## Checks and limits

- The [Dockerfile](../../deploy/docker/Dockerfile) built against the [pinned base](../../src/vllm_cdna2/data/runtime.lock.json). Installed Python, JSON and text files, all three YAML configs and the smoke script matched the checkout.
- The CPU helper matched the direct default smoke output. The default and untuned profiles selected the expected settings. `vllm-cdna2 doctor` succeeded.
- The offline suite covered the Mini configurations, parser, renderer, Triton compiler and interpreter. Stock CLI help exited successfully despite warnings about missing KFD topology and the `vllm._C_AVX2` extension.
- No model was served. GPU registration, parity and performance remain unverified, as do Apptainer and Charliecloud conversions. No GPU was booked or used.

## Build identity

| Component | Validated value |
|---|---|
| Python | 3.14.10 |
| vLLM | `0.35.0+rocm101` |
| PyTorch | `2.13.0+rocm10.1.0` |
| Base image digest | `sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7` |
| Local image ID | `sha256:bd2b1cc2d90ec0d054f2f42ed0ad32d3334fc8a38dfba8f10755d5d98a303720` |
| Project wheel SHA-256 | `d0c624125c84b51520ed9f643f076d649d87662d790d4b84c9818b220f4477b6` |

The temporary image was removed after validation. The local build and test logs are in `runs/container-d516372/` outside Git.
