# Deployment on gfx90a

Use Linux with the pinned [upstream image](../../src/vllm_cdna2/data/runtime.lock.json). Run the [build helper](../../scripts/build-container.sh) from a checkout. It builds the project wheel inside the container from source, then installs only that wheel in the runtime stage. The Docker and Apptainer recipes use the same pinned digest, version, environment, configs, smoke helper and installed paths; [hygiene](../../.github/hygiene.py) keeps them in sync. No weights or private run files enter the build context.

~~~sh
bash scripts/build-container.sh              # Docker
bash scripts/build-container.sh --apptainer  # Apptainer SIF
bash scripts/build-container.sh --all        # both
~~~

The builder resolves the Python packaging backend from the package index unless it is already available in the base image or a local cache. See [deploy](../../deploy/README.md) for direct recipe builds and temporary storage options.

## CPU smoke checks

The `--cpu` wrapper runs Python with `VLLM_TARGET_DEVICE=cpu` and `VLLM_CDNA2_ENABLE=0`. The smoke script reads the runtime lock and profile. Check stock `vllm --help` separately with the same settings to exercise the CLI parser. Automatic device detection can fail on a CPU host even when the smoke script succeeds.

~~~sh
bash scripts/container-run.sh --cpu /opt/cdna2/smoke.py
docker run --rm --network none -e VLLM_CDNA2_ENABLE=0 -e VLLM_TARGET_DEVICE=cpu vllm-cdna2:0.2.0 --help
apptainer exec --cleanenv --env VLLM_TARGET_DEVICE=cpu,VLLM_CDNA2_ENABLE=0 vllm-cdna2-0.2.0.sif python /opt/cdna2/smoke.py
apptainer exec --cleanenv --env VLLM_TARGET_DEVICE=cpu,VLLM_CDNA2_ENABLE=0 vllm-cdna2-0.2.0.sif vllm --help
~~~

See the [runtime test command](testing.md#pinned-runtime) and [CPU validation results](../research/2026-12-20-container-validation.md). Omit the CPU override for GPU serving.

## GPU access

Project GPU jobs on the AMD Slurm cluster need no per-run approval ([GPU access](../../CONTRIBUTING.md#gpu-access)). Run the commands below inside the assigned allocation; other GPU runs need individual approval.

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

## Local weights

Keep checkpoints outside Git, for example under `~/models/mistral5-nano` and `~/models/inkling2-mini`, and point `WEIGHTS` at the snapshot directory. Mount it read-only at `/models`. The locked revisions and file inventories are in [models.lock.json](../../src/vllm_cdna2/data/models.lock.json).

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

Nano is opt-in via VLLM_CDNA2_NANO=1 and still requires independent rollback evidence. Flash, Small and Ergo have no qualified serving command. See the [roadmap](../../ROADMAP.md) for current priorities. Use the [Apptainer](../../deploy/apptainer/README.md) or [Charliecloud](../../deploy/charliecloud/README.md) instructions when Docker is unavailable.
