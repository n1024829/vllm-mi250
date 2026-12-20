# MI210 readiness and first run

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

**Production serving remains unqualified.** The [16–17 December Mini report](MI210-RESULTS-1216.md) records 18 mandatory passes on the original build and separate paired diagnostics on the same MI210. WiLine confirmed Stopped. See [next work](prompts/mi210-next.md) and the [Mini parity procedure](prompts/mi210-parity.md).

## Mini and DSpark on 13 December

The [same-workload repeat](prompts/mi210-diagnostics.md#short-graph-comparison) reproduced the historical 37.66 tokens/s at 37.61 tokens/s. The Mini parity candidate reached 35.54 tokens/s at the same settings and passed all 11 low-effort application prompts. The [cached 256K measurements](prompts/mi210-diagnostics.md#long-context) use a different workload.

The original measured build E failed 12 of 370 architecture cases at live attention split boundaries. A temporary tile-order correction T passed all 370. In each of eager and decode-graph mode, T passed 10 of 14 model tests. Scores failed at positions 2 and 6 with absolute gaps of 0.16452 and 0.05476 against the strict 0.02 limit. The named tool finish reason, the no-tool response and low-effort recall also failed. The unchanged recall request had 1,710 input tokens and a 256-token output limit.

On T, an isolated eager comparison matched 2,048 of 2,048 output IDs across ten measured pairs and six warmup pairs. Median decode rates were 4.179 tokens/s ordinary and 23.210 tokens/s with DSpark. The median paired ratio was 5.477× and median time to first token rose by 242 ms. DSpark accepted 1,085 of 1,470 proposals. This comparison used a slow eager control. It establishes no gain over the earlier 37.66 tokens/s graph result. The incomplete graph comparison remains failed. Two eager calls in the partial trace were later attributed to startup.

The [Mini parity device checks](prompts/mi210-diagnostics.md#device-results-on-13-december-2026) extend the correction to teacher prefill and decode. All 16 short winners agreed and the worst score gap fell to 0.00000775. Each mode passed 11 of 14 model tests. The same JSON request hit its output limit with caching off and on, and one tool-choice-none request exhausted its budget. These failures blocked the new DSpark comparisons. The verifier separates startup, recovery, warmups and measured proposals, and checks FULL target replay independently. See [the evidence requirements](TESTING.md#mini-parity-and-dspark). The earlier local reports are `runs/wiline-mi210-20261212T2209Z-overnight/REPORT.md` and `runs/mi210-local-20261213-parity/REPORT.md`. Raw evidence stays outside Git.

## December review

The [review checklist](REVIEW.md) records 212 passing CPU tests on Windows and Ubuntu WSL, 33 draft CPU tests, six matching builds in three pairs, 80 import checks and offline compilation. The [runbook](REVIEW-RUNBOOK.md) covers the remaining device and calibration steps. The [open work index](TASKS.md) supersedes earlier readiness counts. Historical hashes and measurements below refer to the builds tested then. Use a fresh site with the current controller.

## DSpark offline results

On 12 December 2026 the controller suite rose from 143 to 179 passing tests on Windows. The final Ubuntu WSL run also passed 179. The Windows PyTorch draft suite rose from 18 to 31, including DFlash2 regressions. The [reproduction commands](TESTING.md#reproduce-the-offline-checks) use fresh output directories. The local log index is `runs/dspark/checklist.md`.

| Model | What the checks establish | Next dependency |
|---|---|---|
| Inkling 2 Mini | All 54 BF16 MTP tensors verified. Three draft layers at width 2,304 use raw visits 5, 23, 41 and final norm 48. An eight-position block carries one anchor and seven proposals. | Pinned runtime, then MI210 kernel checks and eager comparison |
| Native Inkling 2 Small | Stock config, full-shape metadata for 84 tensors, reduced synthetic AMD weight loading and reference math. Five layers at width 4,608 use 5, 11, 17, 23, 29, 35, 41 and 48. Seven proposals. | Real weights and a separately validated parallel serving profile |
| Amazon Ergo | [Published draft config](https://huggingface.co/Amazon-FMR/Ergo-dspark/blob/dd6ea892381880c614a3b6167efb37ebd6dc781f/config.json) and [local lock](cdna2/data/ergo-dspark.lock.json) pair eight proposals with target `6c3135eb42c8ef2ae46eb693e1a503f57432ff26`. Stock vLLM rewrites the Qwen3 `DSparkDraftModel` to `Qwen3DSparkModel`. The raw registry key refers to DeepSeek V4. | Serving disabled. The pinned registry lacks `ErgoForCausalLM`. No Small or Ergo weights were fetched. |

**Source and imports.** The compatibility check fingerprinted 3,745 Python files at vLLM `4cc0dd4cb95e7cbe783e2532778520cfda95b914`, checked 77 imported names, public plugin hooks and CLI flags. The packaged inactive entry point and frozen Inkling config module loaded on CPU. Isolated stock auxiliary-ID and loader methods preserved the raw visits and selected only the intended shard even with both files present. The AMD loop returned three distinct captured tensors and the final norm marker last. The installed vLLM frontend, active plugin registration and full engine remain untested on this build. Neither the pinned image nor a usable installed vLLM runtime was cached locally.

**Numerical evidence.** PyTorch 2.15.0+cpu and Transformers 5.25.1 ran the verified packed target with a CPU expert adapter. The staged AMD draft classes used their loader, shared embedding, learned norm and head with CPU replacements for vLLM layers and device operations. A separate PyTorch calculation used unmerged matrices, an explicit attention mask and a recurrent Markov head. Both selected the same 42 proposals over two consecutive steps per prompt. Raw hidden-state maximum absolute differences reached 0.125, 0.25 and 0.5 respectively. This is token agreement, with differences in intermediate rounding.

The committed IDs matched both a new causal pass over the committed prefix and a separate target-only process generating one token per forward from its own previous outputs. The latter reproduced **27/27 IDs**. See `runs/dspark/replay-final/` and `runs/dspark/greedy/`.

| Short Mini input | Accepted out of 14 | IDs matching both target replays |
|---|---:|---:|
| Counting | 14 | 17/17 |
| Prose | 1 | 4/4 |
| Code | 3 | 6/6 |

The CPU replay recomputes prefixes without live paged KV. Synthetic tests cover all accepted lengths 0–7, corrections, bonus tokens, discarded suffixes, mixed requests, window boundaries, padded vocabulary and BF16 rounding. These short cases cannot predict sustained acceptance or establish target correctness. The [earlier recall and numerical failures](#correctness-limits) remain open, including the original `low` request and positions 2 and 6 beyond 0.02. The local Transformers reference previously disagreed with MI210. Keep the original thresholds and require a fresh same-build control. The historical 37.66 tokens/s is diagnostic context only.

**Implementation and cache layout.** The plugin registers AMD `Inkling2DSparkModel` through the public model registry. Stock DSpark owns scheduling, verification and KV management. The explicit MTP directory prevents the default draft from inheriting target quantisation. The target retains ModelOpt sidecar validation, 20 NVFP4 and four MXFP8 expert layers, and all three loop passes. The dense BF16 draft has no expert quantiser. DFlash2 alone converts capture IDs by adding one.

The draft uses Triton attention for cache ownership and writes. Its BF16 page layout is `[pages, KV heads, page length, 2 × head dimension]`. Transposing the middle axes and splitting the last gives the AMD kernel its K and V views. Accepted context and the complete non-causal query block use separate slot mappings. Layers one and three see 1,024 context tokens plus the full block. The middle layer sees all context. The adapter removes the FlashAttention dependency and uses explicit FP32 inputs for the Markov matrix products. Live cache updates, rejection recovery and aliasing of all three target modules still require worker evidence.

**Interpreter and compilation.** Triton 3.9.0 on WSL interpreted FP32 feature mixing (maximum absolute error 4.77e-7), eight mixed prefix pairs, padding, rejected slot disposal and FP32 cache writes. The offline gfx90a compiler emitted these 22 code objects, with constants and hashes in `runs/dspark/gfx90a.json`. No device code ran.

| Kernel | Variants |
|---|---:|
| `_mix_rmsnorm_kernel`, `_silu_and_mul_kernel`, `_markov_gate_kernel`, `_add_softcap_kernel`, `_prepare_dflash_inputs_kernel` | 1 each |
| `_qk_norm_rope_kernel`, `reshape_and_cache_kernel_flash`, `_split_combine_kernel` | 2 each |
| `_rms_norm_kernel` | 3 |
| `_rel_attention_kernel` | 8 covering 16/64-token pages, local/full and split/unsplit |

The DFlash2 regression compiled `_dflash2_grouped_conv_kernel`, `_dflash2_score_edges_kernel` and `_selector_walk_kernel` separately. Mocked parser tests and synthetic benchmark runs exercised the control, both drafts, eager and graph gates. An injected final-token mismatch suppressed speed ratios. No timing or HBM value from that rehearsal is a measurement.

### DSpark artifacts

These historical Windows builds both used the seven locked AMD diffs at `1977034556e71d16fbaa3d9d849c908f9ac7f185`, two expert warps, `lut-32x128+lut-32x64`, [the MI210 linear plan](scripts/mini-mi210-linear.json) and three decode waves. The manifests and wheels matched byte for byte. All 90 members matched the two installed trees. Transfer one complete build directory including the wheel, manifest and site.

| Artifact | Bytes | SHA-256 or site fingerprint |
|---|---:|---|
| `staging/dspark-a/mi210_campaign-0.1.0-py3-none-any.whl` | 236,720 | `80e0a25f41f659d0f5e90669bf8d0aa5c62cb833872bd6c56aab010dc59c10e1` |
| `site/` without bytecode | 724,615 | `cca17142ea60b6743905993488b27baf9f77392d6ad359faa678ef3ddd5d8ce8` |
| `build.json` | 3,534 | `e9d68dd89c54731affd09fea693382b1bd9c89e00a00f13dc19029d2f2df170f` |
| Mini `mtp.safetensors` | 635,801,416 | `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2` |
| Inco `model.safetensors` | 989,975,616 | `217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee` |

Keep Mini revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` in its own directory (19,555,785,477 bytes). The MTP directory includes the same 2,722-byte config. The Inco directory includes its own 1,311-byte config. Together these directories require **21,181,566,542 bytes**, or **1,625,781,065 additional bytes** when the target is already staged. Add the source bundle, any offline test wheels and the [pinned stock image](cdna2/data/runtime.lock.json) if absent, about 9.47 GB compressed. Allow the [base storage budget](#stage-the-linux-runtime-before-a-paid-run) plus both drafts and space for caches, logs and exports. Count only missing artifacts toward transfer. No images or weights are part of the plugin wheel.

## Single-request Mini results

### Optimised two-warp decode on one MI210

On 12 December 2026 the [opt-in builds](TESTING.md#compare-mini-packed-weight-loading-on-a-single-mi210) used the same pinned Mini weights, quantisation, three loop passes and stock vLLM 0.35.0 with ROCm 10.1. With one client, 1,024 input tokens, 128 output tokens and prefix caching off, the fastest build improved median paired decode throughput by **73.74%** over the fresh control. The 95% paired bootstrap interval was 73.25–74.27%. Peak HBM sampled once per second was 60.76 GiB for both.

| Build | Decode tokens/s | First token | Total time | Gain over paired control |
|---|---:|---:|---:|---:|
| Original two-warp graph control | 21.68 | 1.948 s | 7.809 s | Baseline |
| Packed expert loads and lookup conversion | 34.21 | 0.665 s | 4.378 s | 57.85% over 21.68 |
| Add one-row BF16 launch plan | 35.42 | 0.666 s | 4.252 s | 4.07% over a fresh 34.03 |
| Add three-wave occupancy hint for one token | 37.66 | 0.665 s | 4.037 s | 5.89% over a fresh 35.57 |

Each comparison alternated the order of two fresh starts per build, with three warmups and five timed streams per start. The second start used held-out text. The interval uses 2,000 resamples of ten paired request blocks. Only two prompts were tested. Separate traces showed eight graph launches in eight decode steps and none in prefill. Grouped expert time fell from 24.75 to 6.82 ms per traced decode token.

All 1,280 timed and 768 warmup output token IDs matched. All 581 isolation cases passed. The control and optimised builds passed the same eight of eleven detailed tests. The [correctness limits](#correctness-limits) below still apply. The first decode versus prefill difference appeared in layer 0 attention on loop pass 0. Using prefill attention during decode cleared position 2, but position 6 still differed by 0.04408, first at layer 5 attention convolution. This diagnostic was excluded from performance runs.

### Earlier comparison of execution modes

On 12 December 2026, one 64 GiB MI210 ran stock vLLM 0.35.0 with ROCm 10.1 and the corrected CDNA 2 plugin. Mini revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` passed full file verification. That wheel retained the BF16 helper in `ops/dspark.py`. The no-pull CLI and plugin probes both used the selected GPU. That build had 21 backend files and the stock source check covered 63 imported names.

| Mode | Decode tokens/s | First token | Wall time per request | Matched tokens | Application passes |
|---|---:|---:|---:|---:|---:|
| Eager | 4.21 | 2.389 s | 32.55 s | Baseline | 10/11 |
| Decode graph | 18.94 | 2.391 s | 9.10 s | 1,280/1,280 | 10/11 |
| Decode graph with two warps | 21.65 | 1.950 s | 7.81 s | 1,280/1,280 | 10/11 |

Medians cover ten serial requests per mode at 1,024 input and 128 generated tokens with prefix caching disabled. Each mode used two fresh engines, three warmups and five measurements per engine. The second engine used a held-out prompt. The median paired decode gain was **4.50×** (individual pairs 4.39–4.64×). Eager ran first. This is a repeated comparison on one device with two prompts. It gives no estimate for other contexts, concurrent load or MI250. Time to first token was effectively unchanged. Both graph engines logged FULL replay for serial decode. Capture sizes were one and two, with prefill left in eager execution.

The [optional two-warp build](TESTING.md#compare-mini-expert-launches) ran last. The two-warp launch was faster than four in all 16 projection cases and produced bitwise-identical outputs for those fixtures. Full-model graph decode improved by another 14.3% and paired first-token latency fell by 18.5%. Across both changes the median paired decode speedup was **5.14×**. The two-warp build remains opt-in. The detailed model-tier score and cache checks below used the standard four-warp backend.

Each configuration passed 576 teacher-forced comparisons across 16 geometries and five greedy checks, including a first-request order change on a fresh engine. All three failed the original long-context key request with 254 reasoning tokens out of 256 and no visible answer. Extending eager generation to 1,024 also exhausted the limit. Setting reasoning effort to `none` returned the exact key in 230 tokens including 219 reasoning tokens. The prompt length changed from 1,710 to 1,708. This is a separate diagnostic.

In a separate eager profile with 512 input tokens and six output tokens, `_grouped_mm.kd` accounted for 89.0% of summed GPU kernel duration during prefill and 58.5% during decode. Gaps between recorded GPU kernels occupied 82.6% of the traced decode span. Profiling can itself add gaps. The speed comparison above uses untraced requests.

### Correctness limits

* The original `low` prompt also failed in graph mode with the full remaining 2,386-token budget. It used 2,384 reasoning tokens and gave no visible answer. With effort `none` all 11 tasks passed in each of four trials covering eager and graph modes with prefix caching off and on. This changes the request and cannot clear the original gate.
* Live chat, JSON, tool requests, tokenizer framing and chunked prefill passed in both modes. The cache reset and suffix cases passed at 130, 1,023, 1,024 and 1,025 input tokens. Mini uses 16- and 64-token groups here. The effective hit boundary was 64 tokens. A test that assumed the local block size alone initially expected 1,008 cached tokens at length 1,023. The corrected test derived 960 independently from the engine configuration and confirmed it on replay.
* Streaming and non-streaming returned identical 16-token sequences. All 16 teacher top choices agreed. Positions 2 and 6 exceeded the per-token 0.02 log probability limit with differences of 0.16452 and 0.05476. The eager and graph scores were identical. The tiny model passed this check.
* A separate Transformers 5.25.1 run with a local packed-expert adapter disagreed with both modes. Mean negative log likelihood increased by 0.01189 and 0.08512 on two four-token cases. One of two greedy continuations diverged at token one. This small, uncalibrated reference cannot establish which implementation is correct. Publisher scores and a wider calibration set remain open.
* The locked runtime passed 224 renderer and other runtime checks after restoring a missing fixture constant. The MI210 passed seven GPU tests and 339 architecture tests. The original four renderer failures and the model failures remain in the evidence.

## DFlash2 on the desktop

The [opt-in Mini experiment](TESTING.md#mini-dflash2) uses the [pinned Inco DFlash2 checkpoint](cdna2/data/dflash2.lock.json). The [worker](cdna2/dflash_worker.py) subclasses stock vLLM 0.35's DFlash2 speculator. After the loader shares the target embedding and output tables, the adapter applies Mini's learned embedding norm to the anchor and mask tokens. It limits candidate ranking to the 200,058 real tokens and applies the cap of 30 after the selector adds its correction. The raw visit IDs 5, 23, 41 and 48 must resolve to 6, 24, 42 and 49. The last feature comes from the final norm. Default profiles leave speculation off.

On 12 December 2026, the Windows CPU run used PyTorch 2.15.0+cpu and Transformers 5.25.1. Both local checkpoints passed full verification. The diagnostic loaded the 24-layer packed target and checked the order of all 48 visits. All 81 BF16 draft tensors were finite.

| CPU probe | Result |
|---|---|
| Four overlapping prefixes of the same counting sequence | The normalised draft matched 7/7 greedy tokens in each window. The raw lookup missed the first token in all four. The 17-token prefix reproduced the [upstream probe](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/blob/1977034556e71d16fbaa3d9d849c908f9ac7f185/vllm_0.34.0_inkling/tests/qualification/2026-12-03-r20-dflash2-probe.md) |
| Counting, two verification steps | Accepted 7 then 4 proposals. All 14 emitted tokens matched a fresh greedy replay, including the bonus and correction |
| Short prose, three verification steps | Accepted 2, 0 and 0 proposals. All six emitted tokens matched a fresh greedy replay |

These are short, prompt-dependent CPU checks. The replay recomputed the target over committed tokens without reusing rejected rows. It used the same Transformers reference, which has known numerical differences from the MI210 runs. The checks cannot establish live cache behaviour, representative acceptance or throughput.

Isolated checks against the pinned vLLM source matched 20/20 convolution sides using the CPU operation order. With real selector weights and synthetic inputs, 32/32 greedy walks matched an independent FP32 accumulation calculation. In one of these 32 cases, rounding the dot product to BF16 before the unary addition, as the stock CPU fallback does, changed the selected token. The [device test](tests/tiers/gpu/test_dflash.py) constructs a close pair to check the GPU kernel. WSL Triton 3.9.0 compiled the convolution, edge scoring and greedy walk kernels to gfx90a code objects offline. The pinned ROCm image, GPU execution, greedy parity, graph replay, sustained acceptance and matched timing remain to be tested for DFlash2.

## Original pre-rental checks

| Task | Verified evidence | Gate still open |
|---|---|---|
| A1 | [Model lock](cdna2/data/models.lock.json), [headers](cdna2/data/headers.lock.json), three pinned sample groups and 174 complete projection rows across six matrices. Registry and both Inkling precision sidecars verified | Stage the authorised Mini snapshot and hash every required file |
| A2 | Two matching builds per toolchain, 20 allowed generated AMD files, one entry point. Stock v0.35.0 commit `4cc0dd4cb95e7cbe783e2532778520cfda95b914` matches the archive and 3,745-file Python source fingerprint. Static check covered 62 imported names and the serving options | Import and parse in the locked Linux image. The legacy control is optional |
| A3 | WSL loaded the inactive entry point. CPU tests reject non-gfx90a activation, incorrect recipes, invalid cache owners and missing ranks | Resolve both architectures and the selected quantiser under ROCm. Confirm 24 layers and 48 separate KV and convolution visits on Mini |
| A4 | Exact packing, scales, activation rounding, routing, shard ownership, loop sequence, shared expert and independent logit scoring fixtures | Authorise and verify independent full-model evidence, calibrated numerical envelopes and free-running continuations |
| A5 | HTTP token accounting, failure replay and fresh-engine orchestration tested with fixtures. Separate in-process and slot diagnostics prepared | Test live co-batching, cache hits, graph replay, eager metadata and production shapes |
| A6 | Synthetic projections and routing, official prefix probes, grouped and single-row candidates and per-format reporting | Compile and profile on gfx90a. Kernel changes and Petit comparisons depend on measured bottlenecks and supported shapes |
| A7 | Deadline checks, locks, killed supervisor, failed transfer, retries, offline reconstruction and checksums exercised | Check the target mount, physical device allocation, runtime and provider stop |
| A8 | Windows and Ubuntu WSL CPU suites and both simulated device counts. Check the [hosted run](https://github.com/n1024829/vllm-mi250/actions/workflows/compatibility.yml) for the exact commit | Rehearse the handoff on the authorised Linux host |

WSL exposes an RX 9070 (`gfx1201`) through `/dev/dxg`. It has ROCm tools, with no Docker, Podman, `/dev/kfd`, `/dev/dri`, vLLM, PyTorch or Triton in the inspected environment. This excludes live CDNA 2 testing. No architecture gate was relaxed. MI250 requires separate topology, communication, memory, isolation and performance measurements.

## Available CPU commands

Use Python 3.10+ and a fresh output path. The controller and offline reports use the standard library. The CPU pytest tier passed 119 cases on each of Windows and Ubuntu WSL. The scripts passed Bash syntax checks on Ubuntu. Earlier rehearsals rebuilt all ten report files byte-for-byte and verified 97 and 103 checksummed members for one and two simulated devices. Hardware prerequisites, coverage from the frozen image and the standalone profiling commands are in the [test guide](TESTING.md#run-the-pytest-tiers).

~~~sh
python -m pip install ".[test]"
python -m pytest --tier cpu
python -m cdna2 doctor
python -m cdna2 prepare
python -m cdna2 prepare --verify-samples staging/official-prefixes --cap-bytes 2290984
python scripts/rehearse.py runs/local-rehearsal
for script in scripts/*.sh; do bash -n "$script"; done
~~~

The rehearsal plans and runs both simulated queues, resumes, analyses, exports, verifies the sidecar and all ZIP members and rebuilds each report from the redacted archive. Expect two deliberate failures, an OOM, a crash, a timeout, one successful retry, a missing model and unsupported capabilities. The faster contaminated and drifting profiles must lose. All simulated rates are fictitious.

The official pack requires 2,290,984 bytes including headers, of which 1,219,592 bytes are tensor prefixes. Verification checks the canonical manifest digest and each content hash. Older five-source packs have a different digest. With an approved transfer budget, stage the three current sources in a fresh directory using `python -m cdna2 prepare --cap-bytes 2290984 --output staging/official-prefixes`. A rejected or missing pack blocks only its real-prefix trials. The packed projection rows come from expert zero.

## Small and Ergo before rental

Run these offline checks from the repository root. A staged pack is needed only for the separate `prepare --verify-samples` command above. The CPU matrix emits JSON Lines with one digest per case. It tests the two expert formats in native Small and the MXFP4 experts in Ergo with 1, 2, 4 and 16 tokens.

~~~sh
python -m cdna2.expert_fixture
python -m cdna2.expert_plan ranges
python -m cdna2.expert_plan residency --gpus 1 --host-gib 512 --bandwidth-gbs 24 --hit-rate 0
python -m cdna2.expert_plan residency --gpus 2 --host-gib 512 --bandwidth-gbs 24 --hit-rate 0
~~~

| Official source | Complete up or gate/up rows | Complete down rows | Router coverage |
|---|---:|---:|---|
| Small layer 0 NVFP4 | 28 | 56 | 7 of 384 expert rows |
| Small layer 40 MXFP8 | 14 | 28 | 7 of 384 expert rows |
| Ergo layer 1 MXFP4 | 16 | 32 | 128 input coordinates across all 256 experts |

The [probe lock](cdna2/data/probes.lock.json) records regression fingerprints for all complete projection rows, all three bias vectors and the available router rows. Ergo additionally uses four rows from each shared projection, two routed RMS scale vectors and one shared RMS scale vector. Small has fewer than eight complete router rows. Only a zero-input bias check can select among all 384 experts with this sample. Ergo uses a sparse input with the unsampled coordinates set to zero. See [the test details](TESTING.md#grouped-expert-diagnostics).

### Additional samples

`ranges` prints an offline plan. The optional expanded sample uses **50 exact byte ranges totalling 15,717,400 bytes**. It includes complete routers, matched rows and scales for experts 191/192 or 127/128 on opposite sides of a two-way shard boundary, and applicable shared and normalisation data. Each request is at most 1 MiB. The existing pack remains separate. No campaign downloads the expanded pack.

Only with an approved transfer allowance, use `python -m cdna2.expert_plan fetch staging/expanded --cap-bytes 15717400`. Reserve the entire allowance before launch. Save the printed receipt hash independently, then run `python -m cdna2.expert_plan verify staging/expanded --receipt-sha256 HASH`. The receipt detects changes after acquisition. It does not independently authenticate the initial download. A failed attempt leaves a reservation in the new directory. Account for that reservation before authorising another attempt. The acquisition path has been exercised with mocked byte ranges only.

### Offload feasibility

The following model assumes 64 GiB HBM per device with 8 GiB reserved on each, perfectly balanced shards, fixed weights resident, no expert cache hits, and 24 GB/s aggregate host-to-device throughput. It estimates one decode token at batch size one. File sizes are a proxy for packed memory. Offloaded bytes are a lower bound on host storage, before CPU buffers, additional runtime copies or allocator overhead.

| Release | Packed GiB | Minimum offloaded GiB, 1 GPU | Minimum offloaded GiB, 2 GPUs | Expert GB per token | Transfer alone, ms |
|---|---:|---:|---:|---:|---:|
| Small mixed | 366.5 | 310.5 | 254.5 | 7.84 | 326.5 |
| Ergo MXFP4 | 583.1 | 527.1 | 471.1 | 17.98 | 749.4 |

Replace the assumptions with measured host bandwidth and cache reuse before considering an offload experiment. The capacity fraction estimates storage room only. It does not predict cache hits. Neither release fits fully in one or two MI210s. Keep the first session component-only for these models.

## Stage the Linux runtime before a paid run

Use the [runtime lock](cdna2/data/runtime.lock.json). The stock ROCm 10.1 image is `docker.io/vllm/vllm@sha256:6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7`. Budget about 9.47 GB compressed plus extraction and cache space. The required Mini files total **19,555,785,477 bytes**, including one 19,526,019,168-byte safetensors file. Keep MTP outside the target directory and [stage it separately for DSpark](#dspark-artifacts). Allow roughly 70–100 GB free for image expansion, model, caches, working files and results, then measure on the actual host. Add space for trace output in full mode. The optional legacy build needs roughly another 100 GB. Avoid double-counting pre-staged data as rental transfer. Measure transfer rate and storage before committing to time.

### Local build and upgrade checks

Use a clean checkout or unpacked source distribution containing the [local plugin](plugin/cdna2_inkling) and its [Mini parity profile](plugin/profiles/mini_parity). For an offline build, use uv with cached build dependencies or pip with setuptools and wheel installed. Omit `--offline` to fetch missing Python build tools. The separate compatibility check uses an extracted v0.35.0 tree containing `vllm/`. Use the upstream archive or an LF checkout.

~~~sh
python -m cdna2.stage --offline --output staging/rebuild-one
python -m cdna2.stage --offline --output staging/rebuild-two
python -m cdna2.compat staging/vllm-0.35.0 --site staging/rebuild-one/site --registry --metadata
~~~

Compare `wheel_sha256` and `site_hash` in both build manifests. Keep the wheel, site and manifest from the same build together. The compatibility check verifies their integrity. Omit the network switches for offline checks. Only `--drift` allows an unpinned source tree for a non-certifying API review.

| Local build | Wheel SHA-256 |
|---|---|
| Initial repaired rental wheel, Linux | `d7a67ead662cb169e7f4aef72521a2f5b603561f44fbeb40d247e3584f5a70b6` |
| Initial matched experiment, Windows, `staging/mi210-followup2/` | `c1f0cac9e073a7cb13399e7f63ae3344d7fb83bc32854511d27009aa09397288` |
| Model and score diagnostic, four warps, Windows, `staging/mi210-followup6/` | `aecd43a225e81b7c4517c7147e1bd46cf152eae484ae3ba6b3ce0fe53d9775f0` |
| Experimental Mini launch, two warps, Windows, `staging/mi210-followup8/` | `21d10b9475fb4d2303ec6749df64bf5f208d305340fa099d92457f3cc7b0e0b7` |

Copy the complete verified build directory for the rental. Set `plugin_directory` to its absolute `site` path on that host. The manifest binds the site and wheel to the current runtime lock. The earlier 21-file backend included the vision helper in `ops/dspark.py`. Rebuild with the [current assembler](cdna2/stage.py) for DSpark support. The current runtime lock rejects older manifests.

From the extracted project on the rental, with the stock image and Mini snapshot already staged, check both the parser and the plugin on the allocated device. Supply the actual snapshot and rebuilt plugin paths.

~~~sh
ROCR_VISIBLE_DEVICES=0 bash scripts/smoke-stock.sh staging/rebuild-one/site --gfx90a
python3 -m cdna2 doctor --checkpoint /absolute/path/to/staged-mini --verify-sha
~~~

The plugin reconstructs the base AMD files (0002), gfx90a code (0003), Mini loop (0004), target capture-ID validation (0010), FP32 division rounding (0016), batch-independent attention (0018) and dynamic convolution taps (0019). The separate `.16` pin preserves the original comparison image. [Runtime lock](cdna2/data/runtime.lock.json)

The subsequent upstream commit `0ebc52d` adds patch 0020 for an unquantized BF16 output head. The official Mini config at the locked revision inherits the FP32 head from stock vLLM 0.35.0. Patch 0020 leaves that code path unchanged. The architecture tier checks the instantiated Mini head dtype and compares the stock FP32 projection at the upstream batch sizes. The 130- and 512-row checks passed on the MI210. The standalone cost of the head remains open. [Upstream 0020](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/commit/0ebc52dba5f829e8f029db4073dfef3c239f9355) · [Stock Inkling config](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/inkling2/configs.py#L220)

**Speculative decoding.** Upstream reported 0% acceptance before the embedding fix. A single corrected seven-token draft matched the greedy continuation. The [desktop checks](#dflash2-on-the-desktop) extend that probe to the opt-in plugin and CPU reference. Keep speculation off in the baseline and run the [matched comparison](TESTING.md#mi210-comparison) separately. [Upstream serving status](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/blob/1977034556e71d16fbaa3d9d849c908f9ac7f185/docs/plan/TASKS.md) · [Probe and qualification gates](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/blob/1977034556e71d16fbaa3d9d849c908f9ac7f185/vllm_0.34.0_inkling/tests/qualification/2026-12-03-r20-dflash2-probe.md)

### Linux staging gate

Use a compatible Docker host with an existing approved image or a separately authorised pull. The following first command **pulls the image** and builds a new wheel. Skip it if the image and matching plugin are already staged. The second command never pulls, starts an engine or contacts a model registry. It imports stock vLLM and parses eager, cached and graph profiles. On a gfx90a host add `--gfx90a` after the site path for real registration and class resolution.

~~~sh
bash scripts/stage-stock.sh --output staging/linux-plugin
bash scripts/smoke-stock.sh staging/linux-plugin/site
python3 -m cdna2 doctor --checkpoint /absolute/path/to/staged-mini --verify-sha
~~~

Stage the directory for revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` externally. Keep the checkout and plugin code identical. The controller wheel alone omits the AMD package. Build the plugin from the checkout or source distribution. Copy the selected build directory and controller to the authorised host. Use an existing SSH key or agent, Docker authentication where required and the configured credential store for any HF_TOKEN. Never put secrets in a config, command, diff or log. If the host cannot provide Docker with ROCm devices, this supervisor cannot run there. Use a different authorised staging host.

### Optional patched control

Only for an explicit legacy comparison, use `bash scripts/stage-inkling.sh STAGING REPOSITORY` with a local Git mirror or explicit remote containing the [frozen revision](cdna2/data/runtime.lock.json). Omit `REPOSITORY` if `STAGING/inkling` already contains that checkout. The script still acquires the legacy vLLM archive, wheels and base image. Run `bash scripts/build-inkling.sh STAGING` to build the patched 0.34.0 image. The 0.35.0 plugin skips both scripts.

Budget separately for disk and transfer. Set the inspected immutable `inkling_image_id`, the pinned checkout `inkling_source` and `scope=full`. Preserve original T2/T3 and disposable R/G/K outputs separately. No claim is made for the legacy image here.

## Launch on the authorised rental

1. Verify the authorised machine, independent UTC cutoff, provider billing and auto-stop, SSH access, Docker image, `/dev/kfd`, `/dev/dri`, host RAM, disk, 8 GiB container shared memory setting and existing persistent export mount. Run `hostname`, `date -u`, `rocminfo`, `amd-smi topology --json`, `df -h` and the no-pull smoke above with `--gfx90a`. Require one selected MI210. Stop on an identity or staging mismatch.
2. Copy [the template](configs/rental.example.json) to `rental.private.json`. Use `scope=first`, one authorised ROCr index, exact host, UTC `stop_utc`, verified boolean `provider_auto_stop`, absolute `mini_checkpoint`, `plugin_directory` pointing to the chosen **site**, and existing `export_directory`. Set positive approved `storage_cap_bytes` for local evidence and `transfer_cap_bytes` for samples and cumulative ZIP transfers. For the optional sample pack, set `sample_cap_bytes` to at least 2,290,984. Leave the optional oracle, legacy, TP2 and trace fields off unless separately ready.
3. Allow at least the entire next trial timeout plus 30 seconds for cleanup before the working deadline. The reserve is the larger of 15 minutes, 10% of time at planning and the configured value. The eight normal first-screen jobs budget 2,280 seconds plus up to 240 seconds for cleanup, then at least 900 seconds for export. Allow additional time for planning, hashing and copies. Three optional prefix jobs add up to 360 seconds including cleanup. The deadline does not renew on resume.

~~~sh
python3 -m cdna2 plan --config rental.private.json --run-dir runs/mi210-first-session
python3 -m cdna2 start --run-dir runs/mi210-first-session
python3 -m cdna2 status --run-dir runs/mi210-first-session
~~~

4. Inspect `manifest.json`, `queue.jsonl`, `watchdog-ready.json`, `supervisor.json`, `heartbeat.json` and `events.jsonl`. The planner hashes the Mini snapshot. A missing or changed snapshot or plugin blocks dependent work. A failure of BF16/device smoke blocks device jobs. A failed plugin leaves stock components runnable. Require real registration, signed ±64 projections, exact rounded activation fixtures and correct formats on every rank. Worker records check the constructed projection tensors and model/cache configuration. Kernel execution and physical cache ownership still need live confirmation.
5. Inspect the five synthetic screens in order — Mini NVFP4 and MXFP8, native Small MXFP8 and NVFP4, then Ergo MXFP4. Preserve per-operation errors, source, latency and HBM. Require the eager Mini trial to complete two fresh starts, three 65-token matrices each, application checks, an untimed smoke, three warmups and five timed 1,024-in/128-out requests per start. A first difference at or above 0.10 nats stops timing. Inspect `engine-N/first-failure.json`, worker records, launch flags and server log. Reproduce with `python3 -m cdna2.isolation PATH/first-failure.json` against a fresh, identical loopback server. A partner failure enables separate eager slot and in-process probes subject to budget. Real prefix jobs follow. Never interpret a missing result as a pass.
6. After disconnect check status first. Reissue `start` only for a stopped supervisor under the same deadline. Use a new plan for changed inputs. A single reduced-memory OOM retry has a different ID and cannot pair. Quarantine unhealthy hardware. Do not reset devices or extend the rental. If time is insufficient, preserve the remaining queue and export early.

~~~sh
python3 -m cdna2 analyse --run-dir runs/mi210-first-session
python3 -m cdna2 verify-export /absolute/export/mi210-first-session/latest.zip
~~~

7. Check `finished.json`, its archive digest, the mounted copy and the sidecar. On transfer failure expect `export-failed.json` and no finished marker. Restore the mount and resume within budget. After expiry use an authorised offline copy via `python3 -m cdna2 export --run-dir runs/mi210-first-session --output /approved/path/rescue.zip`. Confirm provider shutdown and billing independently. Stopping a process does not end billing.

### Independent Mini scores

Use [the independent reference template](configs/oracle.example.json) with a verified publisher-compatible implementation outside the candidate. The supplied fixed token sequences contain **no scores**. Review its source hash, tokenizer, loop count and activation quantisation before setting `independent=true`. The validator checks declared provenance and consistency. It cannot establish independence from a string or a hash alone. A plain BF16 reconstruction is insufficient.

Write one JSONL row per target position in case order. Include `greedy_token_ids` in every case, preserve both historical token arrays and add a separate held-out sequence. Follow the [calibration and digest requirements](REVIEW-RUNBOOK.md#independent-reference) before building. Use the same prompt, temperature zero and EOS convention. The candidate fails on the first mismatching continuation token or length. Each logit row carries `id`, one-based `position`, the exact preceding token IDs in `prefix` and 200,058 finite unpadded `logits` in vocabulary order. Build and validate offline.

~~~sh
python3 -m cdna2.oracle oracle.private.json --logits raw.private.jsonl --output runs/reference.json
python3 -m cdna2.oracle runs/reference.json
~~~

Set `reference_scores` to the absolute reviewed file and `reference_sha256` to the printed SHA-256. Keep the reference inputs private. Neither synthetic scores nor the candidate's own outputs qualify.

## Promotion conditions

Use a new `scope=full` plan after eager success. It adds graph and cache-on experiments, mixed and boundary lengths, optional tracing, the wider kernel sweep and optional TP2 after a two-rank RCCL check. [TESTING.md](TESTING.md) defines the scoring and pairing criteria. The three grouped expert trials each budget 300 seconds plus cleanup, adding at most 16 minutes 30 seconds to the normal work queue. Use the [separate evidence review](REVIEW-RUNBOOK.md#profile-decision) for the measured profile. The present runs remain provisional until actual scheduling, independent accuracy, replay by shape, measured memory and interleaved held-out confirmation are verified. The profile trial records separate warm prefill and decode captures, verifies the scheduled token counts and ranks exact kernel symbols by summed GPU duration. It reports throughput from separate untraced requests. Older rocprof CSV captures retain their process-lifetime attribution.
