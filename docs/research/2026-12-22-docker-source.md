# D1.2 · Docker source build on 22 December 2026

The [R1.7 source build](https://github.com/n1024829/vllm-mi250/commit/0f12a6130d2663e6a59254768aaa08475bc6ebcb) worked on Ubuntu under WSL 2 with Docker Engine 29.1.3. This closes the Docker build gap in the Apptainer report. The [earlier check](2026-12-20-container-validation.md) used a host-built wheel.

## What ran

From a fresh clone of `0f12a6130d2663e6a59254768aaa08475bc6ebcb` without a dist directory, run the [Docker build, CPU smoke and stock CLI commands](../guides/deployment.md#cpu-smoke-checks). Save the previous tag first if it exists.

~~~sh
docker tag vllm-cdna2:0.2.0 vllm-cdna2:previous
bash scripts/build-container.sh --docker
export ATEN_CPU_CAPABILITY=avx2
bash scripts/container-run.sh --cpu /opt/cdna2/smoke.py
docker run --rm --network none -e VLLM_TARGET_DEVICE=cpu -e VLLM_CDNA2_ENABLE=0 \
  -e ATEN_CPU_CAPABILITY vllm-cdna2:0.2.0 --help
~~~

BuildKit ran the wheel build and install stages. The base matched the [runtime lock](../../src/vllm_cdna2/data/runtime.lock.json). The in-container wheel was `vllm_cdna2-0.2.0-py3-none-any.whl` with SHA-256 `b240b8eadcf8735a3690a70abcf8d8fa90daab7481db53678631ae6ff0117bc1`. The linux/amd64 image manifest digest was `sha256:5cf24bcd05e013143bdac76651db5d8ccd4720e6072d246fa3db1dd61cbc9d60`. These identify this build only.

Installed metadata reported 0.2.0. The smoke response reported vLLM 0.35.0, the locked stock digest and the default profile with no fusion. All four YAML configs and the smoke helper had mode 0644. Stock CLI help exited successfully with warnings about GPU discovery and the missing optional vLLM AVX2 extension. This check exercises CLI parsing only.

## Offline tests

Use the [pinned runtime instructions](../guides/testing.md#pinned-runtime) with each tier. The test container used five CPUs, 2 GiB shared memory, two OpenMP and MKL threads, a temporary copy of the test tree, the installed package and offline pytest and jsonschema wheels. No GPU devices or weights were mounted.

| Tier | Passed | Warnings |
|---|---:|---:|
| cpu | 739 | 1 |
| draft_cpu | 460 | 3 |
| runtime_cpu | 267 | 21 |

Restore the previous image with `docker tag vllm-cdna2:previous vllm-cdna2:0.2.0` if needed. No device or serving qualification is implied.
