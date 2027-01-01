# Deployment on gfx90a

For your first Slurm job, follow the [HPC quick start](hpc-quickstart.md) to check one MI210 with Apptainer. If you have the Mini checkpoint, you can also send an offline request.

Use Linux with the pinned [upstream image](../../src/vllm_cdna2/data/runtime.lock.json). Run the [build helper](../../scripts/build-container.sh) from a checkout. It builds the project wheel inside the container from source, then installs that wheel and the pinned Mooncake ROCm wheel in the runtime stage. The [Mooncake lock](../../src/vllm_cdna2/data/mooncake.lock.json) pins `mooncake-transfer-engine-rocm` version, filename, URL, SHA-256 and tested vLLM/Python/ROCm combination. The Docker and Apptainer recipes use the same pinned digest, version, environment, configs, Mooncake lock, smoke helpers and installed paths; [hygiene](../../.github/hygiene.py) keeps them in sync. No weights or private run files enter the build context.

~~~sh
bash scripts/build-container.sh              # Docker
bash scripts/build-container.sh --apptainer  # Apptainer SIF
bash scripts/build-container.sh --all        # both
~~~

Both recipes build the project wheel from source offline using the setuptools already in the pinned base image; no package index is queried. The Mooncake wheel is fetched from its locked HTTPS URL on `files.pythonhosted.org`, verified against the locked SHA-256 and installed with `--no-deps --no-index`; the pinned base image provides its locked dependencies. See [deploy](../../deploy/README.md) for direct recipe builds and temporary storage options.

## CPU smoke checks

The `--cpu` wrapper runs Python with `VLLM_TARGET_DEVICE=cpu` and `VLLM_CDNA2_ENABLE=0`. The smoke script reads the runtime lock and profile. Check stock `vllm --help` separately with the same settings to exercise the CLI parser. Automatic device detection can fail on a CPU host even when the smoke script succeeds.

~~~sh
bash scripts/container-run.sh --cpu /opt/cdna2/smoke.py
docker run --rm --network none -e VLLM_CDNA2_ENABLE=0 -e VLLM_TARGET_DEVICE=cpu vllm-cdna2:0.2.0 --help
apptainer exec --cleanenv --env VLLM_TARGET_DEVICE=cpu,VLLM_CDNA2_ENABLE=0 vllm-cdna2-0.2.0.sif python /opt/cdna2/smoke.py
apptainer exec --cleanenv --env VLLM_TARGET_DEVICE=cpu,VLLM_CDNA2_ENABLE=0 vllm-cdna2-0.2.0.sif vllm --help
~~~

See the [runtime test command](testing.md#pinned-runtime) and [CPU validation results](../research/2026-12-20-container-validation.md). Omit the CPU override for GPU serving.

## Mooncake runtime smoke checks

Both recipes install the pinned Mooncake ROCm wheel and run `/opt/cdna2/mooncake_smoke.py` during the build. Re-run the CPU-side linkage check in a fresh image:

~~~sh
docker run --rm --network none --entrypoint python vllm-cdna2:0.2.0 \
  /opt/cdna2/mooncake_smoke.py /opt/cdna2/mooncake.lock.json
apptainer exec --cleanenv vllm-cdna2-0.2.0.sif \
  python /opt/cdna2/mooncake_smoke.py /opt/cdna2/mooncake.lock.json
~~~

The check verifies Store and Transfer Engine imports and construction, `mooncake_master --help`, HIP runtime loading and shared-library resolution. It does not require a GPU, RDMA device, model or network. The [Mooncake runtime note](../research/2026-12-28-mooncake-runtime-image.md) records the tested combination, hashes and remaining limits.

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

## Nano native MTP check

Use an isolated offline worker for the [short greedy comparison](../models/mistral5-nano.md#official-mtp-for-short-prompts). Keep the serving configuration target-only. Start with a clean environment and the [pinned image and fixtures](../research/2026-12-29-nano-target-baseline.md#configuration). Use vLLM 0.35.0+rocm101 and the [verified checkpoint and tokenizer mounts](../../src/vllm_cdna2/models/mistral5_nano/qualification.py). Before importing PyTorch set

~~~sh
export ATEN_CPU_CAPABILITY=avx2 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_PLUGINS=vllm_cdna2 VLLM_ROCM_USE_AITER=0 VLLM_USE_RUST_FRONTEND=0
export VLLM_CDNA2_ENABLE=1 VLLM_CDNA2_PROFILE=default VLLM_CDNA2_NANO=1
export VLLM_CDNA2_NANO_4K=1 VLLM_CDNA2_NANO_INDEX=scalar
export VLLM_CDNA2_NANO_PREFILL_4K=0 VLLM_CDNA2_NANO_GRAPH_4K=0
export VLLM_CDNA2_NANO_MTP_GRAPH=1 VLLM_CDNA2_NANO_MTP_BATCH_GDP=1
~~~

1. Verify the complete snapshot with `qualification.inputs(kit, model, verify=True)`, check the tokenizer mount and verify the MI210 runtime. Use [the benchmark helper](../../scripts/nano_short_baseline.py) from the current checkout. Pass `native_settings(model)` unchanged to `LLM`. It rejects extra CDNA2 switches, including short replay, cached vocabulary and target fusions. It selects `method="cdna2_nano_mtp"` and `num_speculative_tokens=1`, eager BF16, TP1, PP1, two slots, 4,096 context, 512 chunk budget, memory fraction 0.94, seed 121818 and no prefix cache.
2. Run the five sealed controls before and after the two fixtures. Use `nano_full.clear_state(engine, target, draft=draft_layer)` and require 73 cleared cache tensors before each request. For each of `english` and `code`, use the prompt and sampling parameters returned by `native_request(engine, target, runner, case)` with the pinned [#91 runner](https://github.com/n1024829/vllm-mi250/blob/27d3e5a/scripts/nano_profiling.py). This checks an idle worker, the resolved native draft and two-row verification graph, then supplies one greedy sequence with EOS enabled, a 64-token cap and two logprobs. These guards apply to this benchmark only.
3. Require exact IDs and stops and at most 0.10 nat chosen-score error against the sealed reference. Repeat with the [step observer](../../src/vllm_cdna2/models/mistral5_nano/step_cost.py) outside timing. Require unchanged scores and top two, the [recorded](../research/2026-12-30-nano-native-short.md#depth-one-progress) draft calls, graph replays and committed progress. Stop on any mismatch or fallback and retain the failing receipt.
4. For rollback, discard the worker and its caches. Launch a fresh [target-only worker](../models/mistral5-nano.md#opt-in-short-graph) with both MTP switches unset and `qualification.settings(model, 0)`. Require zero speculative tokens and no draft cache. Repeat the controls and both histories before using any target timings. Keep production on its existing route.

## Other models

The [Nano 4K qualification guide](../research/2026-12-20-nano-4k.md) describes the experimental TP1 profile, offline checks and the time-limited launcher. The same [GPU access policy](#gpu-access) applies to Nano.

Nano is opt-in via VLLM_CDNA2_NANO=1. Deployment rollback remains unverified. Flash, Small and Ergo have no qualified serving command. See the [roadmap](../../ROADMAP.md) for current priorities. Use the [Apptainer](../../deploy/apptainer/README.md) or [Charliecloud](../../deploy/charliecloud/README.md) instructions when Docker is unavailable.
