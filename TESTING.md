# MI210 test and analysis specification

This is the implementation contract for [Phase A](README.md). The primary measure is warm Inkling 2 Mini single-request decode tokens/s on one MI210 at fixed input and output lengths, subject to correctness and available memory. Report concurrent throughput separately. All numerical thresholds below are proposed starting values. Version and freeze the rules before candidate runs.

## 1. Build a repeatable experiment

Implement a Python CLI named `cdna2` with `doctor`, `prepare`, `plan`, `run`, `status`, `resume`, `analyse` and `export`. Provide CPU-only dry-run and replay modes. Make the queue independent of the chat session. A campaign manifest specifies an absolute UTC stop time, reserve, allowed GPU IDs, approved checkpoints, storage/transfer cap, artifact destination and maximum retries. Require a valid deadline for remote execution.

Each trial has an immutable input manifest and a stable ID derived from its full configuration, code, model, fixtures, hardware and repetition number. A retry has its own attempt number. Keep an append-only event journal and use atomic renames for completed artifacts. Lock GPUs and the campaign against duplicate launches. After interruption, reconcile process identity and artifact hashes before resuming.

Capture the exact image digest, source SHA, dirty diff, package versions, driver, device IDs, topology, GPU temperature and clocks, CPU, memory, filesystem headroom, environment allowlist, model/tokenizer revisions, prompts and token IDs, decoding flags, cache settings, graph replay evidence, active kernel classes and executed precision. Retain redacted command lines and stdout/stderr. Never log secrets, full environment dumps or model weights.

## 2. Accuracy ladder

### Coverage by model

| Model | Required coverage on MI210 | Reported metric |
|---|---|---|
| Inkling 2 Mini | Q0–Q5 on the official mixed NVFP4/MXFP8 checkpoint. Test transitions between expert formats and repeated loop passes | End-to-end quality, isolation, latency, tokens/s and memory |
| Inkling 2 Small | Q0–Q2 for the native NVFP4 and alternative MXFP8 profiles. Derive layouts per layer from each release. Include routed gate/up and down projections and combine | Error and latency per operation, routed rows/s and memory per shape |
| Amazon Ergo | Q0–Q2 for MXFP4 and MXFP8. Model 256 routed experts, 8 selected per token and one shared expert. Check routing weights, output RMS normalisation and merge order against the pinned implementation | Report per-stage and combined layer results only for the stages actually exercised |
| Mistral Large 4 | Metadata watchlist outside the default queue | No performance verdict |

Read pinned configs, tensor indexes and safetensors headers to construct each fixture. Keep only the required rows, blocks, scale tensors and matching expert IDs. Where authorised, fetch bounded byte ranges, verify range support before accepting the body and abort if a server sends a whole shard unexpectedly. Record source revision, offsets, shapes, byte counts and hashes. Enforce the cumulative transfer budget. Use separate fixture kinds for real weights and synthetic inputs. For synthetic routing preserve the full router dimension and distinguish sampled active experts from a complete layer. Never infer full-model accuracy, throughput or memory residency from a layer test.

### Test levels

| Level | Procedure | Failure action |
|---|---|---|
| Q0 — format | Exhaustively test E2M1 values, NVFP4 16-value blocks with E4M3 and global scales, and MXFP4/MXFP8 32-value blocks with E8M0 scales. Verify MXFP8 element encoding against metadata. Check scale direction, boundaries, subnormals, signs, non-finites, padding, packing order and sharding. | Disable only the failing format/layout. No silent clipping or scale substitution |
| Q1 — kernels | Compare CPU FP32/FP64 independent decode plus matmul with GPU output on small deterministic fixtures, then actual layer shapes. Use matching activation rounding. Record max absolute error, relative L2, cosine, non-finite counts and worst coordinates. | Reject unexpected non-finites, incorrect layout or violation of a predeclared dtype/shape error envelope |
| Q2 — layer | Check router choices including ties, gate/up, activation, down, weighted combine, each applicable expert format, loop passes or shared experts and attention boundary positions. Include repeated experts, skew, empty experts and TP shard boundaries. | Save the first divergent stage and smallest input. Never mask a failed stage with final-output similarity |
| Q3 — model | Score identical token sequences under teacher forcing. Gather target logprobs and top candidates, valid token counts, average negative log-likelihood and perplexity. Compare fixed greedy continuations, near-tie margins and first divergence. | A clean runtime control establishes regression parity only. Require independent reference evidence for an accuracy claim |
| Q4 — isolation | Run the Mini matrix below, then restart the engine and repeat. Test each execution mode separately. | Quarantine any suspect configuration. No serving recommendation while cross-request effects are unresolved |
| Q5 — application | Fixed short-answer, arithmetic, structured JSON, multi-turn, long retrieval and tool-format examples. Check parsability, answers, stop behaviour and reasoning boundaries without executing tool calls. | List failing case IDs and exact outputs. Keep a disjoint confirmation set |

**Reference construction.** Use an independent implementation of the publisher's checkpoint semantics for a small set of teacher-forced sequences. Prefer a verified publisher/Transformers path with matching scaling, activation rules, loop count and tokenizer. Where unavailable, implement explicit dequantisation and stage-wise reference operations on CPU, streaming layers if needed. Record which stages are independently covered. A BF16 reconstruction alone may omit activation quantisation. Do not call it ground truth for the original recipe. Never use the candidate as its own oracle.

**Initial qualification rules.** Require exact lossless packing and discrete invariants. Derive floating-point envelopes from known rounding operations and independent reference fixtures per format and shape, check them into the test suite and reject uncalibrated cases from qualification. Retain the branch's strict absolute logprob difference below 0.10 where its test applies. For equal-semantics candidate screening, flag mean target NLL deterioration above 0.01 nats/token, target logprob differences above 0.10, any new deterministic task failure or any unexplained high-margin top-1 change. These are additional screening limits, not proof of quality. Report raw distributions and coverage. Never widen thresholds in response to candidate failure.

### Mini isolation regression

1. On the stock image, require plugin resolution, signed NVFP4 and MXFP8 projections, and a worker record for each rank. Test the real Mini checkpoint with the loopback client. When comparing the optional legacy control, preserve the unmodified T3 result separately. Plugin checks and T3 are distinct tests.
2. In fresh engines compare A, B, AA, BB, AB and BA with equal 65-token lengths. Change partner content only. Compare the same request in the same slot using fixed target token IDs. Repeat at least three times, with cold and warm state, prefix cache off then on. Check repeated calls, reordered requests and mixed lengths around 512, 1024 and 2048 tokens.
3. Separate tiny numerical changes caused by batch geometry from partner-content dependence at constant geometry. Reproduce suspicious differences with the same seed, shape and process mode. Preserve both in-process and multiprocess behaviour. Do not label every top-1 tie a leak.
4. For a plugin failure, save the request pair, worker records, token scores and logs from that runtime. For a legacy failure use the pinned [diagnostic script](https://gitlab.com/mobotthebot/vllm-gfx90a-dockerfiles/-/blob/db9e2b9628f90a33655f3102c94108b59c0348cc/vllm_0.34.0_inkling/tests/qualification/diag_batch_isolation_tp1.py). Run R for metadata, slot ownership and stale buffers, G for partner content and K for production-shape quantisation. Use separate disposable processes for R and G. Keep intrusive probes outside timing runs. If a fix is found, rerun the original failing case and the full relevant matrix from clean engines.

## 3. Speed and memory

Apply the full request matrix to Mini. For Small and Ergo run the kernel rows for both official variants, with one-token decode and a batched case first. Measure routing, unpacking, gate/up, activation, down and combine separately from any fused path. Include warm-up, execution mode, shapes, active experts and tensor source. Compare variants of the same kernel against a matched baseline within the same release. Switching checkpoint precision is a separate experiment.

| Stage | Inputs and concurrency | Repetition |
|---|---|---|
| Smoke | 128 input tokens, 32 generated, concurrency 1 | One untimed sanity request |
| Primary | 1,024 input, 128 generated, concurrency 1, TP1 | Warm to stable replay, minimum 3 warm-ups and 5 timed runs per configuration |
| Curve | Same lengths at concurrency 2, 4, 8, 16 within capacity | Screen with 3 trials per point, confirm interesting points with 5 or more |
| Context | 128, 1,024 and 3,840 input, 128 generated, concurrency 1 and 4 | Fit within effective 4,096 context including special tokens. Count after templating |
| Kernels | Actual layer dimensions and shard sizes, token rows 1, 2, 4, 8, 16, 32, 128, 512 | Warm JIT separately, synchronise device events and repeat until stable |
| Confirmation | Matched baseline and best candidate, separate held-out prompts, same GPU | Aim for 10 or more paired trials across at least two fresh starts, interleaved AB/BA blocks |

Use a local streaming client and a monotonic clock. Fix seed, prompt token IDs, reasoning settings, sampling, concurrency, cache state, request schedule and output length. Use a supported fixed-length mode for speed only. Count actual output tokens including reasoning, exclude prompt tokens and log truncated completions. Never count SSE chunks as tokens. Disable prefix reuse for the main curve and test cached serving separately. Record cold load, JIT, graph capture and first request separately. Confirm actual graph use on each shape.

- **TTFT** is the interval from submission to first generated token. **TPOT** is the interval from first to last token divided by output count minus one. For fewer than two tokens TPOT is undefined. Decode tokens/s is its reciprocal.
- **Aggregate throughput** is all completed output tokens divided by elapsed wall time for a defined cohort. Include errors, timeouts and success fraction. Distinguish TP2 from two independent TP1 servers. Report per-device and total results.
- Measure peak and steady per-device HBM, packed weight bytes, temporary expansion, KV allocation and capacity, CPU RAM and utilisation. Use trace evidence or engine instrumentation for prefill time. TTFT includes other costs.
- Collect a short separate ROCm trace after warm-up. Attribute decode time to projections, routed experts, quantisation, routing/combine, attention, collectives and idle gaps. Report overlapping work explicitly. If tracing is unavailable use device events and label attribution partial.

## 4. Result store and analysis

The runner's evidence layout uses the following paths. Files appear when the underlying check produces evidence.

~~~text
runs/<campaign>/
  manifest.json       queue.jsonl         events.jsonl
  environment.json    checksums.sha256    changes.patch
  trials/<id>/<attempt>/
    config.json       status.json         command.json
    accuracy.jsonl    requests.jsonl      telemetry.jsonl
    dispatch.json     logs/               traces/
  report/
    summary.md        index.html          trials.csv
    comparisons.csv   failures.json       next-run.json   components.csv
~~~

Use versioned JSON schemas. Include model ID, revision, format, scope (kernel, layer or full model), fixture kind and coverage in all comparisons. A request row carries trial, attempt, prompt ID, repetition, timestamps, input/output token counts, TTFT, TPOT, completion status and error. An accuracy row carries reference ID, stage, case, position, expected and observed values, tolerance and verdict. Use null for missing values. Record unsupported, blocked, failed, timed out and incomplete distinctly. Never count them as passes or zero-speed measurements.

Rebuild the report entirely from raw files without a GPU or network. Group by identical checkpoint revision, input, output, device, precision, concurrency, TP, mode and software stack except the explicitly varied factor. Show a reason for unmatched trials. Keep alternative-precision comparisons separate. Give each candidate an accuracy verdict, speed effect, HBM effect and evidence links.

The HTML report should include a sortable compatibility table, decode speed versus concurrency, TTFT versus context, paired latency changes, memory use, accuracy drift and trace breakdown. Separate model serving from component results and give Small and Ergo their own per-format tables. Display untested model metrics as unavailable. The Markdown summary should start with the fastest qualified profile per workload or state that none qualified. Include the first failing test, reproduction command and next experiment. Show diagnostics even for failed configurations, outside recommendation tables.

**Decision rule.** Compare paired ratios on the same GPU. Report sample counts, medians, spread and a paired 95% bootstrap interval by independent trial block. Mark small samples provisional and avoid tail-percentile claims without enough requests. Use a proposed 5% median decode gain with interval above parity, no new correctness failures, no material memory expansion and no more than 5% median TTFT regression for the default interactive profile. Record trade-offs separately. If quality evidence, repeated starts or matched controls are missing, the result is provisional. Keep slower and failed experiments in the report.
