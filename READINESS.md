# Phase A readiness

## What the preparation produced

| Task | Local evidence | Remaining hardware work |
|---|---|---|
| A1 | [Official model locks](cdna2/data/models.lock.json), [bounded range manifests](cdna2/data/samples.json) and [verified safetensors headers](cdna2/data/headers.lock.json). CPU decoding succeeded for ten expert projection prefixes across five checkpoint and format profiles | Stage the Mini snapshot and verify its hashes on the server |
| A2 | [Pinned runtimes](cdna2/data/runtime.lock.json), [staging script](scripts/stage-inkling.sh) and [offline image build script](scripts/build-inkling.sh) | Build and stage the Inkling image on Linux; run its T0/T1 CPU gates and record its built image ID |
| A3 | Versioned model profiles and gfx90a device/dispatch checks. The optional vLLM entry point initializes diagnostics | Verify worker loading against the pinned and stock images. Candidate kernels currently run in the benchmark worker. vLLM kernel selection integration is pending profiling |
| A4 | Scalar fixture decoders, fixed Mini prompts and checksummed official prefixes. Regression and optional independent teacher-forced comparison support | Generate an independent Mini oracle with matching activation rounding and loop behaviour |
| A5 | Loopback streaming client, Mini correctness probes, T2/T3 and R/G/K wrappers, GPU projection benchmarks and ROCm trace command | Validate server response fields, graph replay, GPU traces and the broader isolation matrix on one MI210 |
| A6 | Separate eager and graph profiles plus selectable packed FP4/FP8 and BF16 Triton projection screening | Compile and measure kernels on gfx90a. Expert routing, projection and RMS primitives have fixture tests. A full fused MoE adapter and Petit integration remain follow-up experiments |
| A7 | Detached supervisor, timeouts, watchdog, retry, append-only history, JSONL/HTML/CSV/Markdown analysis and verified export | Verify Docker, VRAM telemetry and mounted export on the actual rental |
| A8 | 13 CPU tests passed on Windows and Ubuntu WSL. The tests cover a detached supervisor, resume, timeout, duplicate lock, missing checkpoint, one and two simulated devices and checksum export. | Qualify the real ROCm stack and model before performance claims |

The local Ubuntu WSL installation has Python and Bash. It has no Docker, Podman or `/dev/kfd`. The scripts were prepared for a separate Linux staging host with a container engine. The host-side tests use the Python standard library. GPU checks, stock container imports, applied Inkling build and full Mini quality checks are unverified.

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

These are the intended Linux build and launch commands. The pinned source and build instructions have been inspected. The Docker build and launch require a host with the engine installed.

~~~sh
bash scripts/stage-inkling.sh staging
bash scripts/build-inkling.sh staging
python3 -m cdna2 doctor --checkpoint /absolute/path/to/staged-mini --verify-sha
~~~

The scripts stage the stock ROCm image by digest, the 51,317,115-byte upstream source archive and four hashed wheels. The pinned port is `0.34.0+inkling.16` and the expected patched source tree is `eb05188bff97034ab99f8368341b102393b1f3ee`. The GitLab pin file documents an earlier derived image of around 37.3 GB. Record actual network transfer and storage on the staging host. As a starting estimate, allow about 100 GB of free space for Docker layers and build cache, then add separately staged weights. Mini's main safetensors file is 19,526,019,168 bytes. The optional MTP file increases total weight storage to 20,161,820,584 bytes. The test plan uses no speculation. The larger official checkpoints are represented by prefixes and synthetic fixtures.

For the staging host use existing registry authentication if needed. The pinned checkpoints are public. The rental uses the existing SSH key or agent and an authorised host. Keep any `HF_TOKEN` or registry credentials in their configured credential store. For rootless or restricted rentals, build the image elsewhere and verify whether the provider can expose `/dev/kfd` and `/dev/dri` to its container runtime. The runner currently targets Docker on Linux.

## Launch on the authorised rental

Copy [the rental configuration template](configs/rental.example.json) to `rental.private.json`. Use the machine's exact hostname and the provider's actual UTC cutoff. Pin the Inkling image to the ID written by the build script. Point to the read-only Mini snapshot and the pinned GitLab source checkout, and set an existing mounted results destination. If the official sample pack is staged, set `sample_directory` and give it a 5 MiB cap within the total transfer allowance. Leave unavailable paths empty. The queue records blocked Mini work and can still screen reference kernels in the stock image. The sample pack is optional.

~~~sh
python3 -m cdna2 plan --config rental.private.json --run-dir runs/mi210-first-session
python3 -m cdna2 start --run-dir runs/mi210-first-session
python3 -m cdna2 status --run-dir runs/mi210-first-session
~~~

The first real arm checks selected gfx90a devices. On one MI210, the smallest runnable set is the stock-image device smoke and synthetic component cases. The first useful full-model set additionally needs the built Inkling image and Mini snapshot for T2, T3 and the TP1 timing run. Each campaign has an immutable queue and a fixed export reserve. Change code or workloads in a new campaign directory. The run exports to `<export_directory>/<run-directory-name>/latest.zip` with a SHA-256 sidecar. Confirm the independent provider stop time.

### Independent Mini scores

An optional JSON file at `reference_scores` in the private config can hold publisher-compatible teacher-forced evidence. Give it `revision`, `implementation` and `cases` keys. Each case contains `id`, `token_ids` and `target_logprobs` for every token after the first. Tokenization, loop count and activation quantisation must match the pinned checkpoint. The runner evaluates target logprobs, NLL change and perplexity. The same vLLM runtime is suitable for regression checks only. No independently generated full-model Mini scores are staged.

## Completion criteria for the first rental

1. The built image passes hardware smoke on one MI210, with the selected kernels and device identity recorded.
2. Mini starts and the original T3 isolation result is saved. If it fails, the dedicated diagnoses and matched timing records remain available.
3. Small and Ergo results include projection accuracy, latency and exact source provenance. Synthetic kernel results and CPU prefix checks establish their respective coverage.
4. A provisional timing can inform the next experiment. Qualification requires independent accuracy evidence, verified graph replay where applicable and matched confirmation across fresh starts.
5. The archive is present at the mounted destination and its checksum matches. Rental billing status is recorded separately.
