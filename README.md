# vLLM on AMD Instinct MI210 and MI250

Run **stock vLLM 0.35.0 on ROCm 10.1** with an experimental plugin for AMD CDNA 2 (`gfx90a`). The plugin adds Inkling 2 model and quantisation support without rebuilding vLLM. The first hardware target is isolated, single-request generation with Inkling 2 Mini on one MI210.

[Open work](TASKS.md) · [Review results](REVIEW.md) · [Runbook](REVIEW-RUNBOOK.md) · [Setup and verification](READINESS.md) · [Runtime lock](cdna2/data/runtime.lock.json) · [Patch policy](#runtime-and-patch-policy) · [Test protocol](TESTING.md) · [Compatibility checks](https://github.com/n1024829/vllm-mi250/actions/workflows/compatibility.yml)

> [!IMPORTANT]
> **Inkling 2 Mini reached 37.66 decode tokens/s on one MI210** with the [opt-in expert and BF16 settings](TESTING.md#compare-mini-packed-weight-loading-on-a-single-mi210). The two-warp control reproduced 21.68 tokens/s. All measured output IDs matched. The original long-context recall and numerical checks still fail, so [these results](READINESS.md#single-request-mini-results) remain diagnostic. Production use and MI250 remain unqualified.

**Ordinary decoding remains the default.** [DSpark for Mini](TESTING.md#mini-dspark) is the primary opt-in experiment. Select `dspark` with the separately staged Mini MTP, `dflash2` with the [Inco draft](TESTING.md#mini-dflash2), or `none` with the target alone. Both drafts use seven proposals, greedy decoding, TP1 and BF16 KV with prefix caching off. All MI210 results above used conventional decoding.

**[Next MI210 session](prompts/mi210-next.md)** · [Mini attention and DSpark procedure](prompts/mi210-parity.md) · [13 December results](READINESS.md#mini-and-dspark-on-13-december). An earlier experimental build matched all 2,048 eager token IDs. Graph performance remains unverified. The new `mini-parity` build needs device testing. Its 17-job plan covers ordinary Mini and DSpark only.

## Quick start

From a checkout with Python 3.10 or later, run the CPU tests and inspect the pinned runtime. These commands require no GPU or model weights.

```sh
python -m pip install ".[test]"
python -m pytest --tier cpu
python -m cdna2 doctor
```

Build the plugin wheel from the [22 local AMD modules](vendor/cdna2_inkling) with uv or pip. The build needs no Git checkout, GitLab access or patch cache. Add `--offline` when the Python build tools are available locally. The wheel, manifest and extracted site go to `staging/plugin/` by default. If you have an older build, choose a fresh `--output` directory and set `plugin_directory` to its `site` subdirectory.

```sh
python -m cdna2.stage
```

On a Linux Docker host, [stage the official image and Mini checkpoint](READINESS.md#stage-the-linux-runtime-before-a-paid-run). The [campaign guide](prompts/rental.md) covers running the queue and collecting results.

Run the [pytest tiers](TESTING.md#run-the-pytest-tiers) to progress from CPU checks to an actual serving test. To rank kernels by GPU time for prefill and decode, use the [Mini profiling script](TESTING.md#profile-prefill-and-decode).

## What has been verified

| Check | Result |
|---|---|
| CPU tests | See the [dated review](REVIEW.md) for offline coverage and the [current procedure](TESTING.md#mini-parity-and-dspark) for the scoped Mini checks |
| Plugin packaging | Offline builds from the checkout and source archive matched for stock, graph-control and measured. See the [backend hashes](cdna2/data/backend.lock.json) and [source history](vendor/upstream.json) |
| vLLM 0.35.0 | Checked the locked fingerprint for 3,745 source files, 80 imported names, plugin hooks and serving options. The new CLI profiles still need the installed runtime |
| Checkpoint metadata | Verified the precision layouts for Mini and native Small |
| GPU execution | MI210, 11–12 December 2026. All 91 overnight component checks and 8 plugin checks passed. In the follow-up, each mode passed 581 isolation checks across two fresh engines and 10 of 11 application prompts. See [measurements](READINESS.md#single-request-mini-results) and [reproduction steps](TESTING.md#diagnose-mini-recall-and-compare-decode-modes) |

The [Small and Ergo checks](READINESS.md#small-and-ergo-before-rental) cover 174 real projection rows and 12 full-width synthetic CPU cases. Use `python -m cdna2.expert_fixture` for the CPU matrix and `python -m cdna2.expert_plan residency` for an offload estimate. These commands use no network or GPU.

The [Small 256K runbook](SMALL-256K.md) covers the tiny non-looped checkpoint, CPU cache simulations and a two-replica experiment for four to eight users on eight physical MI250s. Hardware validation is pending.

The separate [Tiny Ergo CPU reference](TINY-ERGO.md) checks a pinned four-layer random MXFP4 checkpoint against eager Transformers, including mixed batches and sliding-window eviction. It saves layer outputs for a later MI210 expert comparison.

## Scope and evidence

| Official checkpoint | Purpose | First experiment |
|---|---|---|
| [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | Primary workload. Looped MoE with NVFP4 and MXFP8 routed experts | Verify plugin dispatch on TP1, test isolation, profile one-token decode |
| [thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) | Native release with 40 NVFP4 and 8 MXFP8 expert layers | Test routing and grouped projections for both layer formats |
| [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo) | MXFP4 release | Validate top-8 routing, the shared expert and expert output normalisation |
| [mistralai/Mistral-Large-4-1T-A52B-NVFP4](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4) | Watchlist only. NVFP4 experts and FP8 linear layers | Track upstream support and metadata changes only. No default downloads of weights or rental jobs |

**Target the FP4 releases.** Keep MXFP8 support for the layers that use it in Mini and native Small. Read the publisher’s tensor groups and scales, including [Mini’s mixed-precision metadata](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/hf_quant_config.json). Preserve E4M3 decoding wherever these formats require it. Standalone NVIDIA ModelOpt FP8, AWQ, GPTQ and community requantisations are outside the campaign. Keep publisher weights immutable. Allow lossless, checksummed repacks separately. Record activation and KV precision independently.

### What fits on the rental

- **Mini** has about [20 GB of files](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/main). It is the full-model target. Measure actual peak memory, including workspaces and KV cache.
- **Small** lists [at least 500 GB of aggregate VRAM for NVFP4](https://huggingface.co/thinkingmachines/Inkling-2-Small). **Ergo** lists [626 GB of MXFP4 weights](https://huggingface.co/Amazon-FMR/Ergo). Two 64 GB MI210s cannot hold these releases in GPU memory. Active parameters per token do not determine storage requirements.
- For Small and Ergo, prepare bounded samples from official tensor ranges when permitted, plus deterministic fixtures using the published shapes. Run these even if Mini works. Report actual checkpoint samples and synthetic inputs separately. Assess host offload costs from available RAM and measured transfer rates before considering a later full-model campaign. No automatic full downloads or offload runs.

## Runtime and patch policy

[Current upstream Ergo registration](https://github.com/vllm-project/vllm/blob/main/vllm/models/ergo/__init__.py) selects an NVIDIA implementation. The pinned v0.35.0 registry has no Ergo entry. Keep Ergo as standalone gfx90a component tests. The upgrade check flags new registration for review. Reuse the public model hook only after a compatible platform implementation passes the same layout, routing, normalisation and shared-branch tests.

The [0.35.0 model registry](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/models/inkling2/__init__.py) resolves both Inkling 2 architectures to NVIDIA implementations. The [general plugin](cdna2/plugin.py) registers lazy AMD models and a dedicated quantisation method through vLLM's extension APIs. The stock image runs device and component checks without the plugin. Mini runs on that same digest with the plugin enabled. No source changes to installed vLLM are required by this design.

| Dependency | Current treatment | When to retire it |
|---|---|---|
| Original model, parsers, registration and checkpoint plumbing | Use the stock release plus public model and quantisation registration hooks. No backport of the original model patch | Remove the custom registration after native gfx90a Mini and Small pass equivalent checks |
| ROCm, CDNA 2, looped Mini and attention | [Staging](cdna2/stage.py) checks the [vendored backend](vendor/cdna2_inkling) against the [source hashes](cdna2/data/backend.lock.json) before tuning a private copy. The [source map](vendor/NOTICE.txt) records upstream origins and local changes. | Compare native support against the same mixed-format, loop and isolation fixtures before switching |
| Interface differences | The isolated backend imports stock configs and processing, uses [the cache adapter](cdna2/cache.py), drops an obsolete encoder padding callback and reads [the publisher sidecar](cdna2/quant.py) | Review these boundaries on upgrades. Document a minimal upstream patch only if a required hook is missing |
| VMM and RCCL workarounds | Disable extensible KV by CLI for this campaign. Use the [per-run TP2 fallback](REVIEW-RUNBOOK.md#two-dies-and-mi250) only after testing the default on the actual interconnect | Recheck the driver before enabling extensible KV |
| Original patched image | Optional frozen regression control only. Setting `inkling_image_id` in `scope=full` appends its own gates and timings. Legacy results stay separate | Keep for reproducibility while investigating discrepancies |

**Upgrade procedure.** Change the release, ROCm version and image digest together in the lock. Build a fresh plugin directory. Run the [compatibility workflow](.github/workflows/compatibility.yml) or its [local equivalent](READINESS.md). The weekly job checks the latest release for API changes without promoting it. Before promotion, reproduce plugin dispatch, signed projection checks and real Mini isolation on gfx90a. Review newly available upstream AMD implementations first. Do not carry forward a workaround that passes the same tests without it.

The primary plugin includes the upstream fix for batch-dependent Mini convolution taps. The first rental profile runs eager TP1 with speculation off. Qualification still requires real Mini isolation on gfx90a, including the multi-chunk prefill comparison. [Upstream fix](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/commit/7225b02d9290c09bf448a460b3baac72bdbaa2eb) · [Test procedure](TESTING.md#mini-isolation-regression)

**Petit is a dense candidate.** Its [FP4 binding](https://github.com/causalflow-ai/petit-kernel/blob/d6f5289987ac01234830682840b65bad8256f1b0/lib/pybind/fp4.cc) handles gfx90a precision constraints. Its [fused MoE binding](https://github.com/causalflow-ai/petit-kernel/blob/d6f5289987ac01234830682840b65bad8256f1b0/lib/pybind/moe.cc#L37-L55) excludes gfx90a. Do not remove the architecture check. Verify alignment, scale signs, negative zero and subnormal behaviour per the [Petit documentation](https://github.com/causalflow-ai/petit-kernel). A fast dense result is not evidence of faster Mini experts.

## Phase A — finish before renting

Complete these in dependency order. Build infrastructure and independent reference calculations first. Prepare at least one baseline and a switchable candidate that can go straight to GPU tests.

| ID | Work | Completion evidence |
|---|---|---|
| A1 | Lock Mini, native Small and MXFP4 Ergo. Inspect licences, tokenizer, templates, tensor indexes, scales, expert shapes and storage. Keep Mistral metadata-only. | Versioned revision locks, Mini transfer estimate and byte-bounded sample manifests for Small and Ergo, with no credentials |
| A2 | Stage the locked stock ROCm image and the separate CDNA 2 wheel. Prepare the frozen control only for a requested comparison. | Immutable image and wheel hashes, import checks and clean rebuild instructions |
| A3 | Build a small Python package with model profiles, capability checks and one adapter per vLLM interface. Log requested and selected kernel, fallback reason, executed activation precision and weight bytes. | CPU tests for known and unknown formats, mixed layers, plugin registration in workers and unsupported backends. Preserve an unmodified control |
| A4 | Implement independent CPU reference decoders, packed NVFP4, MXFP4 and MXFP8 fixtures, exact repacking tests and a fixed prompt corpus. Prepare a trusted teacher-forced reference path that does not call candidate kernels. | Versioned golden fixtures for scale boundaries, subnormals, odd shapes, router ties, token order and model-specific loop or shared-expert behaviour. Document gaps in reference coverage |
| A5 | Implement the [test protocol](TESTING.md), GPU microbenchmarks, generation client, latency instrumentation, resource sampler and trace capture. Port or wrap the branch's T2/T3 and R/G/K diagnostics after reviewing them. | CPU replay of pass, drift, contamination, unsupported, crash, timeout, OOM and interrupted-run cases. Automated tests reject false passes |
| A6 | Prepare selectable experiments below. Make every change reversible by profile and test unsupported shapes before dispatch. | Individual candidate IDs, input fixtures, predicted bottleneck, control, fallback and a GPU test for each. Mark unlaunched GPU code experimental |
| A7 | Implement a restartable queue, deadline watchdog, artifact collection and offline analyser. | One local command launches the campaign. Killing the driver and resuming preserves completed results. A simulated deadline still produces a readable report |
| A8 | Rehearse from a clean checkout, including a one-GPU simulation, unavailable model, two-GPU simulation, stalled process and lost SSH connection. | A readiness report listing exact commands, missing items, expected disk footprint and the smallest runnable subset |

### Candidate queue to prepare in A6

| Priority | Testable change | How to decide |
|---|---|---|
| P0 | Check each candidate upstream release with the same plugin and fixtures | Record compatibility and retire redundant workarounds after a passing comparison |
| P0 | Mini eager versus verified graph replay, with identical cache and prompt settings | First establish whether graph replay is correct and actually captured |
| P0 | Replay single and mixed requests in fresh engines. Capture per-request positions, slots, sequence boundaries and repeated-step buffer state | On failure, isolate the first diverging stage before changing kernels |
| P1 | [Mini KV storage](TESTING.md#mini-kv-precision) with BF16 as the reference and INT8 converted to BF16 inside attention | Preserve the 4K baseline and require cached 256K turns for production. Compare accuracy, decode speed, cached first-token latency and memory. Run 1M where MI210 VRAM permits |
| P1 | A one-token BF16 projection variant that avoids unnecessary split-K partial writes, with the original path for larger inputs | Run when the trace shows non-expert projections dominate |
| P1 | Mini and Small NVFP4/MXFP8 expert microbenchmarks at real routed shapes. Prepare a small-token grouped Triton variant and original fallback | Always run Small component checks. Tune only if profiling supports it. Preserve each release’s activation rules |
| P1 | Ergo MXFP4 routed and shared-expert fixtures using its [published configuration](https://huggingface.co/Amazon-FMR/Ergo/blob/main/config.json) | Check scale layout, routing, normalisation and combine before timing. Report transferability by operation |
| P2 | Optional Petit dense FP4 comparison where supported | Compare matched dense operations only. Never substitute this for a grouped MoE result |
| P2 | Run the optional legacy control | Preserve its branch-specific qualification evidence separately |

If an implementation changes the activation quantisation, label it an alternative precision mode and evaluate quality separately. Do not silently claim checkpoint-equivalent arithmetic.

### Rental readiness

- [ ] The essential build artifacts exist on a compatible Linux host or approved staging store. Record transfer rates and provider constraints. A Windows-only dry run does not establish Linux build readiness.
- [ ] The pinned Mini snapshot is accessible, with complete file sizes and hashes. Verify the Small and Ergo fixture packs, their provenance and enforced transfer caps. Cache weights outside expendable compute where available. Never assume two cards provide one contiguous 128 GB allocation.
- [ ] The remote environment can expose one or two MI210s, ROCm devices and sufficient host RAM, disk and shared memory. Provide a prepared virtual environment if nested Docker is unavailable.
- [ ] Authentication, allowed storage destination, non-interactive access, run deadline, download cap and provider auto-stop are settled before paid work. Verify what actually ends billing.
- [ ] The job can run under a remote supervisor without a live chat or open SSH connection. The controller can retrieve progress and final results. A second invocation resumes safely.
- [ ] A1–A8 evidence distinguishes passed, untested and blocked tasks. If Mini is unavailable, retain Small and Ergo component tests. If a sample is unavailable, mark its real-weight test blocked and run the synthetic equivalent.

## Phase B — on the rented MI210 server

Start with the [first-session procedure](READINESS.md#launch-on-the-authorised-rental). The template selects `scope=first`. It screens five synthetic model/format combinations, runs eager TP1 twice, then checks the optional real prefixes. A recorded isolation failure unlocks two plugin diagnostics. Use a new plan with `scope=full` for boundary and mixed lengths, graph and cache experiments, broader components, the three grouped expert trials, trace or TP2. Keep the first screen provisional.

The following **four-hour example** is a scheduling proposal, not a spending authorisation. Use the actual remaining time. Reserve the last 10% or 15 minutes, whichever is greater, for export. Cap the reserve at the time remaining. Never schedule a job whose estimated duration plus cleanup would exceed the working deadline.

| Elapsed in example | Tasks in order | Result to preserve immediately |
|---|---|---|
| 0–15 min | B1. Check ROCm, GPU IDs, clocks, memory, storage, permissions and topology. Verify software locks and staged weights. Run a BF16 smoke test and bounded device-to-device/RCCL checks if two GPUs exist. | Machine manifest, available profiles and actual transfer costs |
| 15–40 min | B2. Run plugin registration and kernel checks, packed NVFP4, MXFP4 and MXFP8 smoke checks and at least one Small and one Ergo component case. Keep each backend isolated. | Evidence by checkpoint, format and fixture source. Preserve partial results even if Mini fails |
| 40–85 min | B3. Start Mini TP1, eager, BF16 KV, text only, 4096 context, 512 batched tokens, no speculation. Check worker evidence, fixed-token accuracy and isolation. Reserve original T3 for the optional control. | Clean baseline or minimal failure reproducer, raw logprobs and diagnostics |
| 85–125 min | B4. Compare verified graph mode with eager. Record concurrency and separate traces for decode and prefill. If isolation fails, preserve the failing requests and worker logs. Use R/G/K probes only for the legacy control. | Bottleneck ranking, first-token latency, decode speed and observed memory |
| 125–180 min | B5. Test the most promising prepared variant against a matched control. Fix one demonstrated defect at a time. Repeat accuracy checks and timings after every change. | Candidate patch, raw before/after trials, accepted or rejected decision |
| 180–216 min | B6. Confirm Mini on held-out prompts and complete Small and Ergo component comparisons. With spare time compare TP2 and two TP1 Mini replicas or check another vLLM version. | Separate model and layer results, per-GPU and total throughput, upgrade status |
| 216–240 min | B7. Stop new trials, summarise, copy results to the agreed persistent destination, verify checksums, clean up owned processes and report billing state. | Verified archive, recommendation, remaining risks and next queue |

These are time boxes, not predicted runtimes. If a phase completes early, advance. If time is short, prioritise B1, B2 smoke including Small and Ergo, B3, a single matched B4 comparison and B7. Do not consume the session compiling the entire stack. If a second GPU is available, use it for independent screening when useful, then stop competing work for confirmation timings.

## Phase C — after rental

Reanalyse raw results locally. Keep negative results and minimal reproductions. Promote only qualified profiles, pin the winning environment and prepare the next focused experiment. Add new releases by inspecting model metadata and mapping operations to existing profiles first. Run CPU compatibility checks on each proposed upgrade, then reuse the same GPU suite during the next authorised session. MI210 results establish MI210 compatibility only. MI250 topology and performance remain unverified.
