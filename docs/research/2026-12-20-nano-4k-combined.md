# M2.8 · Nano combined 4K qualification plan · 20 December 2026

**Prepared locally. A fresh GPU approval is required.** The [MI210 screen](2026-12-20-nano-screen-mi210.md) selected graph replay plus optimised prefill on short inputs. The [previous 4K pass](2026-12-20-nano-4k-mi210.md) used eager execution. Neither establishes combined 4K speed or stability. Production stays on Mini.

## One question for the next MI210 session

Can both optimisations sustain correct output and reduce latency at the 4,096-token limit, including after an engine restart? Use the [session procedure](2026-12-20-nano-performance-runner.md) with **`--campaign qualify-combined`**. Omission selects the legacy workflow. Keep MTP, graph-only, prefill-only and unrelated benchmarks out of this run.

Use the pinned stock vLLM 0.35.0 image, one gfx90a MI210, BF16 TP1, eager vLLM host, two request slots, 512 scheduled tokens, chunked prefill and no prefix caching. Keep `VLLM_CDNA2_NANO_4K=1`. Compare `VLLM_CDNA2_NANO_GRAPH_4K` and `VLLM_CDNA2_NANO_PREFILL_4K` both zero versus both one. Recheck host identity, image, disk, staged weights, the new manifest and the available time before launching. Use fresh evidence and a new run ID.

| Stage | Estimate (s) | What to inspect |
|---|---:|---|
| Verify | 278 | Weight and tokenizer identity, locked reference |
| eager-1 | 1,175 | Current eager scores, historical boundary IDs, first and warm requests |
| combined-1 | 775 | Matched outputs, prefill counts, new graph capture and reuse |
| combined HTTP | 404 | Completions, chat, 4,096 total tokens and HTTP 400 on 4,097 input tokens |
| combined-2 | 934 | Fresh process, same checks, plus a concurrent English request at 4K |
| eager-2 | 1,275 | Reverse-order control with the same mixed test |

Budget **120 minutes including boot and shutdown**. The 80.7-minute work estimate uses the previous four relevant screen workers, a second extended pass per engine, 35 seconds per engine for isolation and text, eight prior solo costs of 138 seconds, two mixed costs of 170 seconds and prior verification and HTTP times. It assumes no long-prompt speedup. First-use compilation, graph memory pressure or slower storage could increase it.

The controller requires 90 work minutes after reserving 440 seconds for cleanup and shutdown. Limits are 600 seconds for verification, 1,650 per direct qualification engine and 900 for HTTP, clipped to remaining work time. The final eager control needs at least 1,200 seconds to start. A simulated 115-minute cutoff with 270 seconds of startup leaves 103 minutes of work. The projected schedule and a 15% slowdown both fit. These simulations cannot guarantee completion. Arrange and verify the separately approved cutoff before work. Stop and confirm provider shutdown immediately after collection or on failure. The runner cannot stop billing.

## Evidence required

1. Each direct process must pass the original 40 decisions and two clean 320-decision passes on five prompts, plus both suffix replays. Require identical token IDs and stop reasons, finite scores within 0.10 nats of the locked references, and stable extended digests within a mode across launches. Check concurrent requests, cancellation, recovery, text and chat.
2. Clear caches between requests. Each engine runs the same 4,088-token prompt twice with eight generated tokens. Require the historical eager output digest, length finish and agreement with fresh eager scores within 0.10 nats. The previous eager solo, mixed and HTTP outputs agreed. This synthetic test detects regressions but cannot establish long-context quality.
3. First use of the 4K graph must capture once and replay six times after one warmup decode. The second request must replay seven times without capture. Each combined solo request requires exactly 320 optimised prefill calls across seven 512-row chunks and one 504-row chunk, with 32 recurrent and eight sparse layers each. Both eager counters must remain zero. A partial fallback invalidates the comparison.
4. On each second launch also require overlapping completions and per-request parity with a short peer. Two-row decode stays eager by design. Check aggregate replay and prefill activity for the full mixed request, including the remaining solo steps. Report it separately from solo timing. The separate HTTP process inherits the flags and verifies serving behaviour. Its internal dispatch counters are unavailable.
5. Report first-use and warm samples separately for both launch orders. Include TTFT, effective prompt tokens/s, post-first-token decode tokens/s, elapsed time, capture, load, peak allocation and free memory. The scored 4K request has only seven decode intervals. Report both observations plus median and range per mode and phase from `status.json` under `boundary_stats`. Keep the three repeated short trials per case and launch as a regression check. Only claim improvements that repeat against the paired eager control in both orders. Investigate any regression or unexplained growth in memory before promotion.

## Failure and release

Stop on a crash, timeout, missing evidence or uncertain device state. Only a classified rejection permits the [reviewed repair procedure](2026-12-20-nano-4k.md). Use at most one implementation-only replacement, preserving the tests, runner, references and profile. With separate permission, `--mini-boundaries` can run one target-only Mini job during review when 20 work minutes remain. It checks 511–513 and 767–769 tokens at budgets 512 and 1,024. The optional Mini draft is absent and unnecessary for this job.

A repair needs fresh verification and 90 remaining work minutes for full qualification. With 48–89 minutes the fallback is a paired short screen only. A late fix can therefore require a future session. Never combine different builds to declare success. Keep all raw evidence private.

Require complete direct and HTTP results and review before considering a change. Validate realistic long prompts, sustained load, memory headroom and a deployment rollback separately. Stop the test service, clear both optimisation flags and the Nano profile, restore the approved Mini image and route, then check health and a known completion. No routing or default changes are part of this plan.

## Local build

The model and kernel files match the [screened wheel](2026-12-20-nano-screen-integration.md) byte for byte. Only the performance runner, qualification worker, host session controller and distribution record differ. The plan, checkpoint revisions, profile, launcher and both oracle files are unchanged.

| Artifact | SHA256 |
|---|---|
| Wheel | `cc5208c38e2b4de4bc4b7e59397634a31638022fa6f6e193fa2c0011a83a894b` |
| Kit manifest | `9bffd7073a09b2d53e704193f1ddf0b7b280866d3659422ed7acf72007af6a2c` |
| Transfer archive | `4e767152f740e5fafaf2e439f7788ddf96b71e13cbd38bb15bc252278d798a98` |
| Extended reference | `da55a41563f9adb768714798f1aee46f91d88668985743f827cc311f51055317` |

Ruff, formatting, package notices, wheel and source build, bare imports and the pinned vLLM API check passed. A clean install in the disconnected stock image passed 660 CPU, 452 draft CPU and 255 runtime CPU tests. CPU routing tests used stand-in device kernels with real cache metadata and counters. They exercised the 504-row final solo chunk, a five-row mixed tail and slot reuse. Offline Triton compilation targets gfx90a. Hardware graph capture and numerical behaviour at 4K still require a device.

Both target inventories matched the previous full file hashes. The local stock image and backup runtime archive were verified. The transfer ZIP was extracted and verified against its manifest. Synthetic launches exercised normal completion, slower workers, repair during Mini, rejection without repair and insufficient time. A separate local receipt check replayed the previous eager results and rejected a deliberately corrupted synthetic score. The retained remote disk has not been checked during this preparation.

Both disconnected launcher checks passed. Nano reported both candidate declarations and verified the kit, renderer configurations, tokenizer mount, checkpoint and reference. Mini verified its target checkpoint and CLI. The ROCm image logged an unavailable CPU AVX2 extension during Mini preflight. No CPU inference or GPU execution was required for that check.
