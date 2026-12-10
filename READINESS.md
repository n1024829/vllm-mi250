# Phase A readiness

## What the preparation produced

| Task | Local evidence | Remaining hardware work |
|---|---|---|
| A1 | [Official model locks](cdna2/data/models.lock.json), [bounded range manifests](cdna2/data/samples.json) and [verified safetensors headers](cdna2/data/headers.lock.json). CPU decoding succeeded for ten expert projection prefixes across five checkpoint and format profiles | Stage the Mini snapshot and verify its hashes on the server |
| A2 | [Stock digest](cdna2/data/runtime.lock.json), [staging script](scripts/stage-stock.sh) and locally built pure-Python wheel. The v0.35.0 source passed the static import and API checks | Pull and verify the image on Linux. The optional legacy image remains unbuilt |
| A3 | Opt-in model and quantisation plugins, cache adapter, worker evidence and format checks. The publisher metadata validated for Mini (20 NVFP4 and 4 MXFP8 layers), Small (40 and 8), and Small-MXFP8 (48 MXFP8) | Resolve both classes with vLLM on gfx90a, execute the two packed projection checks and verify each Mini rank |
| A4 | Scalar fixture decoders, fixed Mini prompts and checksummed official prefixes. Regression and optional independent teacher-forced comparison support | Generate an independent Mini oracle with matching activation rounding and loop behaviour |
| A5 | Loopback streaming client, Mini correctness probes, T2/T3 and R/G/K wrappers, GPU projection benchmarks and ROCm trace command | Validate server response fields, graph replay, GPU traces and the broader isolation matrix on one MI210 |
| A6 | Separate eager and graph profiles plus selectable packed FP4/FP8 and BF16 Triton projection screening | Compile and measure kernels on gfx90a. Expert routing, projection and RMS primitives have fixture tests. A full fused MoE adapter and Petit integration remain follow-up experiments |
| A7 | Detached supervisor, timeouts, watchdog, retry, append-only history, JSONL/HTML/CSV/Markdown analysis and verified export | Verify Docker, VRAM telemetry and mounted export on the actual rental |
| A8 | 23 CPU tests passed on Windows and Ubuntu WSL. The tests cover a detached supervisor, resume, timeout, duplicate lock, missing checkpoint, one and two simulated devices and checksum export. | Qualify the real ROCm stack and model before performance claims |

The local Ubuntu WSL installation has Python and Bash. It has no Docker, Podman or `/dev/kfd`. Two independent local builds produced byte-identical wheels. The scripts were prepared for a separate Linux staging host with a container engine. The host-side tests use the Python standard library. GPU checks, stock container imports, applied Inkling build and full Mini quality checks are unverified.

## Available CPU commands

Use the checkout as the working directory. Windows can use a normal Python installation or `& "$env:USERPROFILE\.venv\Scripts\python.exe"` for the interpreter available during preparation. Linux uses `python3`.

~~~sh
python -m unittest discover -s tests -v
python -m cdna2 doctor
python -m cdna2 prepare
python -m cdna2 prepare --verify-samples staging/official-prefixes --cap-bytes 5242880
python -m cdna2 plan --dry-run --rehearsal --gpus 1 --seconds 180 --run-dir runs/replay-one
python -m cdna2 run --run-dir runs/replay-one
python -m cdna2 status --run-dir runs/replay-one
python -m cdna2 analyse --run-dir runs/replay-one
python -m cdna2 export --run-dir runs/replay-one --output runs/replay-one.zip
~~~

Use a fresh campaign directory for a new rehearsal. Run the same `plan` command with `--gpus 2` and a different directory to enable the simulated TP2 arm. `start` submits the queue in the background. After the submitter exits, the supervisor continues to update evidence and the watchdog enforces the working cutoff.

The sample reader verified HTTP 206 and exact byte offsets at the pinned publishers. The local `staging/official-prefixes` directory contains the sample manifest and content-addressed prefixes. The verified cap was 5 MiB including headers. A 4 MiB pass stopped before collecting its final scale. The runtime campaign consumes staged data. To reproduce the optional bounded retrieval, use `python -m cdna2 prepare --cap-bytes 5242880 --output staging/official-prefixes`.

## Stage the Linux runtime before a paid run

Use Python 3.10+, Git, uv or pip, and Docker on the Linux staging host. The controller requires only the Python standard library. The stock path needs no vLLM checkout or ROCm compiler. The ROCm image has about 9.47 GB of compressed layers for Linux amd64. Allow space for unpacked layers and caches. Stage the 19,526,019,168-byte Mini safetensors file and its configuration separately. MTP is unused.

~~~sh
bash scripts/stage-stock.sh
# Verify the external Mini snapshot before planning.
python3 -m cdna2 doctor --checkpoint /absolute/path/to/staged-mini --verify-sha
~~~

The default script builds the wheel and pulls the exact stock image digest. It checks the installed vLLM version without starting an engine. Copy `staging/plugin/site` and its sibling `build.json` to the rental along with the same controller checkout. The extracted wheel includes entry-point metadata for vLLM subprocesses. It is mounted read-only. Set `plugin_directory` to the absolute site directory if it lives elsewhere. The planner fingerprints the site, and execution rejects changes or a different controller. Use a fresh output directory for a changed build.

For a standalone install, use `python3 -m pip install --no-deps staging/plugin/*.whl` inside an environment with the locked ROCm build. A plain checkout install omits the generated AMD backend. The wheel remains inactive until explicitly enabled. Run this smoke check on a gfx90a host before launching a server with a local checkpoint.

~~~sh
CDNA2_INKLING=1 VLLM_PLUGINS=cdna2 VLLM_ROCM_USE_AITER=0 python3 -c 'from cdna2.plugin import probe; print(probe())'
~~~

The campaign sets these variables automatically for plugin trials. It also disables extensible KV through a serving flag. The standalone probe checks registration and imports. The campaign runs the two GPU projection tests separately.

### Local build and upgrade checks

These commands also work without Docker or a GPU. The first build downloads four SHA-256-pinned AMD source diffs and Python build dependencies. With cached inputs use `--offline`. Supply a local source checkout or an extracted archive for the second command. The source tree is inspected without executing its code.

~~~sh
python -m cdna2.stage
python -m cdna2.compat staging/vllm-0.35.0 --registry --metadata
~~~

The second command checks plugin discovery metadata, imported names, cache and quantisation hooks, CLI flags, the Docker Hub digest and the three small publisher precision sidecars. Omit `--registry` and `--metadata` for offline use. Use `--output staging/next` for staging and `--site staging/next/site` for checking a candidate. The [CI workflow](.github/workflows/compatibility.yml) repeats these checks against the pinned release and checks API drift on a weekly schedule. A source check cannot validate binary imports, dispatch or accuracy.

### Optional patched control

Only for comparing the original branch, run `bash scripts/stage-inkling.sh staging` and then `bash scripts/build-inkling.sh staging`. This separate path downloads the old base, source archive and four pinned wheels. Allow roughly 100 GB for its layers and build cache. Set `inkling_image_id` to the ID written to `staging/inkling-image-id`, and `inkling_source` to the absolute path to `staging/inkling` for its diagnostics. The default queue has no dependency on this build.

For the staging host use existing registry authentication if needed. The pinned checkpoints are public. The rental uses the existing SSH key or agent and an authorised host. Keep any `HF_TOKEN` or registry credentials in their configured credential store. For rootless or restricted rentals, build the image elsewhere and verify whether the provider can expose `/dev/kfd` and `/dev/dri` to its container runtime. The runner currently targets Docker on Linux.

## Launch on the authorised rental

Copy [the rental configuration template](configs/rental.example.json) to `rental.private.json`. Set the exact hostname, provider's actual UTC cutoff, GPU IDs, Mini checkpoint and existing mounted results destination. Leave the legacy image and source fields null for the default campaign. If available, set `sample_directory` and a 5 MiB cap within the transfer allowance. The sample pack is optional.

~~~sh
python3 -m cdna2 plan --config rental.private.json --run-dir runs/mi210-first-session
python3 -m cdna2 start --run-dir runs/mi210-first-session
python3 -m cdna2 status --run-dir runs/mi210-first-session
~~~

The stock image first checks gfx90a devices. The plugin probe resolves the model and quantisation classes and runs signed NVFP4 and MXFP8 projections. A missing plugin or failed probe blocks plugin Mini trials while stock component checks remain independent. Mini must complete TP1 eager checks before graph, trace or TP2 work. Verify `worker-<rank>.json` and `dispatch.json` alongside the test results. Use a fresh run directory after changing the code, inputs or plugin. The queue exports to `<export_directory>/<run-directory-name>/latest.zip` with a SHA-256 sidecar. Confirm the independent provider stop time.

### Independent Mini scores

An optional JSON file at `reference_scores` in the private config can hold publisher-compatible teacher-forced evidence. Give it `revision`, `implementation` and `cases` keys. Each case contains `id`, `token_ids` and `target_logprobs` for every token after the first. Tokenization, loop count and activation quantisation must match the pinned checkpoint. The runner evaluates target logprobs, NLL change and perplexity. The same vLLM runtime is suitable for regression checks only. No independently generated full-model Mini scores are staged.

## Completion criteria for the first rental

1. The built image passes hardware smoke on one MI210, with the selected kernels and device identity recorded.
2. Mini starts on the plugin, confirms the AMD model and mixed precision in every worker and records isolation results. Preserve the original T3 results separately when the legacy control is enabled.
3. Small and Ergo results include projection accuracy, latency and exact source provenance. Synthetic kernel results and CPU prefix checks establish their respective coverage.
4. A provisional timing can inform the next experiment. Qualification requires independent accuracy evidence, verified graph replay where applicable and matched confirmation across fresh starts.
5. The archive is present at the mounted destination and its checksum matches. Rental billing status is recorded separately.
