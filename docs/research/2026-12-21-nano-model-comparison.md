# M2.16 · Prioritise Nano time to first token · 21 December 2026

## Why start with prefill

On [the refreshed #28 build](https://github.com/n1024829/vllm-mi250/blob/20f5148afbcb04ec3497e4d6b3d6cc10c19cc70a/docs/research/2026-12-21-mi210-qualification-results.md), 4,088 prompt tokens and eight output tokens took a warm median 48.701 s. The first token took 48.070 s (48.049–48.092), about 85 prompt tokens/s. The next seven took about 0.63 s at 11.105 tok/s. These two launches give little information about tail latency. A short English suffix took about 1.13 s with prefill enabled. Prompt length matters.

The [graph-only comparison](https://github.com/n1024829/vllm-mi250/blob/0474ed97671b15cfbc289010c85b7ca9be37a9af/docs/research/2026-12-21-mi210-followup-results.md) raised warm decode to 11.008 tok/s but left first-token latency at 134.033 s against eager's 131.920 s. The graph replays single-token work. Long prefill still runs eight sequential chunks, each with 32 recurrent and eight sparse attention layers plus projections and expert work. Batched prefill brought the combined result below 49 s. We lack component times for the remaining delay. A faster standalone kernel need not improve a whole request.

## Next supervised experiment

CPU preparation only. Use the #28 combined graph and prefill path in the same wheel as the control. Keep every additional switch off for control. Use fresh offline processes and caches, pinned checkpoint and image, the same reference digests and a single exclusive MI210. Run [synthetic prefill](2026-12-21-nano-diagnostics.md) first. Allow 10 minutes for each synthetic check. The estimates below include two launch orders and a separate profiling request per engine. Allow 90–120 minutes for admission to each model comparison.

| Sequence after synthetic prefill | Change against combined | Estimated minutes |
| --- | --- | ---: |
| `qualify-conv` | #14 convolution and SiLU | 50–75 |
| `qualify-rms` | #14 gated RMS readout | 50–75 |
| `qualify-softmax` | #15 repaired ordered softmax, including packed attention | 50–75 |
| Synthetic graph | #8 capture, slot and cache changes | 5–10 |
| `qualify-wave` | #17 original single-row wave64 recurrence | 50–75 |
| `qualify-stack` | Convolution, gated RMS and wave64 after separate passes on this build | 50–75 |
| [Mini diagnostic](2026-12-21-mini-diagnostic.md) | #20 untuned teacher discrepancy with stock controls | 25–40 |

Softmax is isolated because the standalone probe did not cover graph capture or the full model. The stack excludes softmax, the slower wave64 reload and the regressing expert variants. The wave64 change targets decode. Measure its effect on first-token time as a regression check.

## Acceptance and reporting

1. Verify identities and fixtures. Run control → candidate → candidate HTTP → candidate → control. Require two clean passes per fresh engine, exact IDs and stops, absolute log probability error at most 0.10 nat per committed token, identical pass digests across launches, isolation and recovery, chat, solo and mixed 4K checks and HTTP 4,088 + 8 with over-limit rejection. The long fixture is a regression guard. Independent long-context quality remains open.
2. Check actual dispatch before accepting timing. Expect 320 optimised prefill calls and six first-use or seven warm graph replays at 4K. For enabled kernels require 480 convolution, 480 RMS, 224 wave64 or 568 packed softmax calls on each solo boundary, zero when disabled. Replay credits the captured body's counts only after successful submission. HTTP inherits flags without in-process counter access.
3. Report both orders separately, cold and warm, then medians and min–max for TTFT, prompt rate, decode, elapsed time, memory and capture overhead. Require an improvement in both orders to claim a win on the target metric. Report tradeoffs. The first 4K TTFT milestone is 45 s, with 15 s a longer-term goal. Neither is a measured result here.
4. After clean timing, repeat 4,088 + 8 separately and recheck parity. Collect device events for seven 512-row chunks and one 504-row chunk. Inspect the whole target, GDP, recurrence, convolution, RMS, attention, sparse processing, routed experts and feed-forward calls. Child spans overlap their parents. Events include stream idle gaps and instrumentation costs and exclude work outside the wrapped calls. Compare with uninstrumented TTFT before attributing a bottleneck.
5. On an ordinary estimate overrun keep monitoring. At an orderly yield retain partial evidence, mark incomplete and advance. Quarantine a classified rejection and affected dependants. Continue independent work while preparing a published CPU-tested fix, with up to three rounds per cause. A repaired dependency needs a fresh integrated build before the stack. Stop on lost supervision, failed control, device fault, missing release, failed protection or a hard deadline.

For rollback remove all four kernel flags and start the combined control in a fresh process. Require zero additional dispatch, health and a known completion. To restore eager, also remove graph and prefill flags and restart. Keep Nano disabled for production, preserve the approved Mini route and leave speculation off. No new device result or deployment approval is implied.

## Device follow-up · 22 December 2026

The checkpoint-free synthetic graph and prefill diagnostics and the Mini teacher diagnostic were run on the merged branch wheel; results are in [the Nano diagnostics note](2026-12-21-nano-diagnostics.md#device-follow-up--22-december-2026) and [the Mini diagnostic note](2026-12-21-mini-diagnostic.md#device-follow-up--22-december-2026). The long model-comparison sequences (`qualify-conv`, `qualify-rms`, `qualify-softmax`, `qualify-wave`, `qualify-stack`) were not run: they require the sealed `nano-plan.json`, `original.json` and `reference.json` kit inputs, which are not available in this checkout. Keep those gates open until the kit is supplied and the model comparison can be prepared.

The [22 December handoff](2026-12-22-nano-kernel-handoff.md) now supplies those fixtures and records offline validation. Model comparisons remain open.
