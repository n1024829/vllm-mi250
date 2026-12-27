# Testing

For Nano 4K fixtures, the Mini diagnostic and paired expert probes, see [reproducing the qualification work](../research/2026-12-22-qualification-inputs.md).

Run from a checkout with Python 3.11 or newer. Always select a tier before collection. Marker filtering alone can import incompatible device modules. The CPU tier needs only the test extra.

~~~sh
python -m pip install -e '.[test]'
python -m pytest --tier cpu
python docs/research/2026-12-19-mi210-records/verify.py
~~~

For numerical tests, install CPU PyTorch before the optional extras.

~~~sh
python -m pip install 'torch>=2.10,<3' --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e '.[test,draft,mistral5]'
python -m pytest --tier draft_cpu
~~~

[GPU access](../../CONTRIBUTING.md#gpu-access) covers all device tiers. Project AMD Slurm jobs need no per-run approval; other GPU runs need approval for each run.

| Tier | What it exercises | Prerequisites |
|---|---|---|
| cpu | Controller, locks, API contracts and profile selection | pytest and jsonschema |
| draft_cpu | Tensor oracles, packing, Nano replay and draft caches | CPU PyTorch and reference dependencies |
| runtime_cpu | Renderer, parser, offline compiler and interpreter | Pinned image, no GPU |
| gpu | Kernels, registration, dummy models and geometry | Allocated gfx90a job |
| model | Checkpoint-backed serving | Verified local weights and allocated gfx90a job |

### Coverage from the pinned Inkling repository

The original T0 image and API checks now run during build and compatibility testing. T1 parser and renderer cases belong to runtime_cpu. T2 geometry is part of gpu and can be selected with --tier gpu -m architecture. T3 Mini uses --tier model --checkpoint /models/mini. The Small checkpoint comparison needs INKLING2_CHECKPOINT and --tier model --tp 8 -m multi_gpu. A skipped case fails a selected non-CPU tier.

## Pinned runtime

Build the [image](deployment.md#cpu-smoke-checks) first. Set `VLLM_CDNA2_TEST_WHEELS` to the absolute path of a directory containing compatible offline pytest and jsonschema wheels and their dependencies. Run from the checkout root.

The `runtime_cpu` tier sets `VLLM_TARGET_DEVICE=cpu` and `VLLM_CDNA2_ENABLE=0` before collecting tests. Pass both settings at container startup as well for tools that import vLLM before pytest runs. Keep them local to CPU commands. The [20 December 2026 checks](../research/2026-12-20-container-validation.md) passed the same 232 tests in Docker, Apptainer and Charliecloud.

~~~sh
docker run --rm --network none --entrypoint bash \
  -e VLLM_CDNA2_ENABLE=0 -e VLLM_TARGET_DEVICE=cpu \
  -v "$PWD:/work:ro" -v "$VLLM_CDNA2_TEST_WHEELS:/wheels:ro" -w /work vllm-cdna2:0.2.0 \
  -c 'python -m pip install --no-index --find-links /wheels pytest jsonschema && python -m pytest -p no:cacheprovider --tier runtime_cpu'
~~~

For the CPU-side Mooncake packaging check, run `python /opt/cdna2/mooncake_smoke.py /opt/cdna2/mooncake.lock.json` in the built image; it verifies the pinned Store, Transfer Engine, `mooncake_master` and HIP linkage without needing a GPU.

On allocated GPUs, run `python /opt/cdna2/smoke.py --gpu` in a fresh container for each profile before timing. Verify the plugin and model identities, then run the matching gpu and model tests. Keep the previous image available for rollback.
