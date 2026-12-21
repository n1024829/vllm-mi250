# Deployment on gfx90a

Use Linux with the pinned [upstream image](../../src/vllm_cdna2/data/runtime.lock.json). Run the [build helper](../../scripts/build-container.sh) from a checkout. For an offline build, pre-load that digest in Docker and populate the uv build cache before setting UV_OFFLINE=1. The image installs only the project wheel. No weights or private run files enter the build context.

## CPU smoke checks

The `--cpu` wrapper runs Python with `VLLM_TARGET_DEVICE=cpu` and `VLLM_CDNA2_ENABLE=0`. The smoke script reads the runtime lock and profile. Check stock `vllm --help` separately with the same settings to exercise the CLI parser. Automatic device detection can fail on a CPU host even when the smoke script succeeds.

~~~sh
bash scripts/build-container.sh
bash scripts/container-run.sh --cpu /opt/cdna2/smoke.py
docker run --rm --network none -e VLLM_CDNA2_ENABLE=0 -e VLLM_TARGET_DEVICE=cpu vllm-cdna2:0.2.0 --help
~~~

See the [runtime test command](testing.md#pinned-runtime) and [CPU validation results](../research/2026-12-20-container-validation.md). Omit the CPU override for GPU serving.

## GPU access

[Standing approval](../../CONTRIBUTING.md#gpu-access) covers all AMD Slurm batch jobs, including retries. Run the GPU commands below inside the assigned compute allocation. Other GPU runs need individual approval.

## Weight-free GPU checks

On gfx90a, both modes use Python with the GPU devices attached and leave the serving port closed. Smoke checks ignore WEIGHTS. Python diagnostics mount it read-only when set.

~~~sh
bash scripts/container-run.sh --smoke-gpu
VLLM_CDNA2_PROFILE=untuned bash scripts/container-run.sh --smoke-gpu
bash scripts/container-run.sh --python -c 'from vllm_cdna2 import runtime; print(runtime.profile())'
~~~

For the GPU tier, select a matching test image with pytest and the test dependencies installed via `VLLM_CDNA2_IMAGE`. The wrapper mounts the checkout's tests and pyproject.toml read-only for `--python -m pytest`. Use the same revision as the installed wheel.

~~~sh
bash scripts/container-run.sh --python -m pytest -p no:cacheprovider --tier gpu
~~~

## Mini

Use a complete verified snapshot with the original bundled MTP file for speculative decoding. The container user needs permission on /dev/kfd and the assigned /dev/dri render nodes. Export WEIGHTS as the absolute checkpoint directory. Choose one command at a time.

~~~sh
bash scripts/container-run.sh serve /models --host 0.0.0.0 --config /opt/cdna2/configs/mini-4k.yaml
bash scripts/container-run.sh serve /models --host 0.0.0.0 --config /opt/cdna2/configs/mini-256k.yaml
bash scripts/container-run.sh serve /models --host 0.0.0.0 --config /opt/cdna2/configs/mini-shared-256k.yaml
~~~

The 4K file is a plain target baseline. The two 256K profiles use probabilistic DSpark and require the sampling settings in their YAML. Use independent chats for two distinct histories and the shared profile for four readers at a common branch point. The measurements predate this image. Confirm parity before timing.

Set VLLM_CDNA2_PROFILE=untuned for grouped control. VLLM_CDNA2_ENABLE=0 skips registration entirely. Use an upstream-supported model and stock flags for this comparison. Stock vLLM may reject plugin-specific architectures and quantisation. Compare identical workloads in both launch orders.

## Other models

The [Nano 4K qualification guide](../research/2026-12-20-nano-4k.md) describes the experimental TP1 profile, offline checks and the time-limited launcher. The same [GPU access policy](#gpu-access) applies to Nano.

Nano is opt-in via VLLM_CDNA2_NANO=1 and still requires independent rollback evidence. Flash, Small and Ergo have no qualified serving command. See the [roadmap](../../ROADMAP.md) before requesting hardware. Use the [Apptainer](../../deploy/apptainer/README.md) or [Charliecloud](../../deploy/charliecloud/README.md) instructions on read-only hosts.
