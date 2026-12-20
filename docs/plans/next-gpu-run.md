# Next GPU run

**Draft · 20 December 2026 · One 64 GiB MI210 (gfx90a) · Awaiting CPU evidence and separate run approval**

First check whether the unified wheel reproduces the earlier [Mini](../research/2026-12-19-mi210-results.md) and [Nano](../research/2026-12-19-nano-ordered-mi210.md) results. Profile the official Nano checkpoint at its published precision. Measure which parts of Nano and Mini could benefit from splitting work across two MI250 dies. Those earlier measurements used a different build.

[Roadmap](../../ROADMAP.md) · [Testing](../guides/testing.md) · [Deployment](../guides/deployment.md) · [Review requirements](../../CONTRIBUTING.md)

## Before requesting GPU time

- [ ] Record the revision, wheel hash, pinned image digest, checkpoint identities, profile flags and rollback image. Stage the inputs and verify hashes. Keep host details, credentials, weights and raw traces outside Git.
- [ ] Link the build, Ruff, CPU, draft CPU and pinned runtime CPU results. Record missing coverage. Rehearse each selected command offline with independent references and fresh output paths.
- [ ] For each block below, attach the test or PR, reference, tolerances, expected duration and rollback. Mark it `ready-gpu` only after checking those prerequisites. Skip unprepared experiments.
- [ ] Obtain approval for the host, scope, duration and stop procedure. Confirm supervision, provider Stop access and an independent shutdown fallback. Start only if useful work is ready.

## Proposed budget

Allow **210 minutes including startup and shutdown**. These are estimates from the previous rental schedule. Replace them if the approved budget changes. T+0 is the provider Start request. Record absolute UTC deadlines once, including any earlier provider limit. Reconnecting never resets them.

| Elapsed minutes | Budget | Priority and work | Readiness |
|---|---:|---|---|
| 0–10 | 10 min | Check the allocation, shutdown protection and image identity. Run the GPU smoke test for each selected profile. | Pending host checks |
| 10–35 | 25 min | P0 · [M1.1](../../ROADMAP.md#m1--finalise-inkling-2-mini-dspark) · Mini parity on the new wheel | Pending matched fixtures |
| 35–65 | 30 min | P0 · [M2.1](../../ROADMAP.md#m2--mistral-5-nano) · Nano correctness and decode | Pending longer CPU traces |
| 65–80 | 15 min | P0 · M2.1 · Profile the official Nano checkpoint at TP1 | Pending profiler rehearsal and counter access check |
| 80–95 | 15 min | P1 · M2.2 · Nano TP2 reduction and shard timings on one device | Pending split fixtures and TP1 reference |
| 95–125 | 30 min | P1 · [M1.2](../../ROADMAP.md#m1--finalise-inkling-2-mini-dspark) · Two independent Mini histories | Pending replay and retrieval cases |
| 125–155 | 30 min | P1 · M1.2 / M1.3 · Mini tensor parallelism (TP2) on one device | Pending split fixtures and benchmark |
| 155–165 | 10 min | Drain workers, remove run containers and confirm an idle GPU. | Required |
| 165–180 | 15 min | Verify the final transfers and request provider Stop by T+180. | Reserved |
| 180–210 | 30 min | Verify provider shutdown. If still running, the fallback must act by T+190. Escalate any unconfirmed stop immediately. | Reserved |

Transfer and verify results after each block. Shorten or drop lower priorities after delays. If supervision or stop protection fails, stop immediately. Start cleanup by T+155 and finish all device work by T+165. Stop early if no eligible work remains. Verify the provider reports stopped even if the guest powers off. Preserve retained storage. Never extend the rental to finish a transfer.

## Experiments and decisions

Run the relevant GPU and checkpoint tests before timing. Use identical inputs, normal scheduling and both launch orders for comparisons. Report the median and spread of at least three warm, untraced trials per configuration. Collect profiles separately. On a mismatch, save the first divergence, revert the candidate and skip dependent timings. If the image or device fails smoke checks, stop the run.

### P0 · Mini parity

Compare the default profile with `VLLM_CDNA2_PROFILE=untuned` in fresh containers. Start with the 4K target and fixed greedy cases. Require matching token IDs and stops against the reference and scores within the recorded tolerance. Test the BF16 control and fusion separately in both orders. On failure, restore the known-good image and preserve the failing case for CPU replay.

### P0 · Nano correctness and decode

Use `VLLM_CDNA2_NANO=1` in an isolated TP1 process. Clear and verify all 72 cache tensors before each pass. Require two clean passes with 40/40 greedy IDs, five matching stops and absolute log-probability error at most 0.10 nats per token. Extend independent CPU comparisons beyond eight decisions per prompt within 128 total positions. Check decay and routing at the first divergence.

If only the short references are ready, repeat the short gate and leave M2.1 open. Check eager and graph outputs before measuring post-first-token speed on English and code. Label any 64-token timing without full independent coverage diagnostic. Revert to eager on graph divergence. Keep speculative timing blocked until native rollback passes (M2.2).

### P0 · Profile the official Nano checkpoint

After Nano parity, reuse the warmed TP1 model with the official BF16 output head and MXFP4 experts. Keep all weights and precisions unchanged. If correctness checks overrun, finish them first and drop lower-priority work to protect the 15-minute profile within the existing cutoff.

1. Replay the same English and code cases as the untraced baseline. Trace steady-state graph decode separately from prefill, warm-up and graph capture. Check output token digests against the baseline before using a trace.
2. Report milliseconds per generated token for the vocabulary projection, routed experts (W13 and W2), attention, recurrent updates and other work. Identify launch gaps and synchronisation stalls on the timeline. Account for overlap when estimating each component’s share of wall time.
3. Where counters are available, report HBM bytes read and written per token and achieved GB/s over the same interval. If access fails, keep the timing trace and mark bandwidth unmeasured.
4. Rank the bottlenecks and identify any adjacent kernels worth testing for fusion while preserving numerics. Use untraced trials for tokens/s. If tracing changes outputs, discard that profile and restore the untraced baseline.

### P1 · Nano TP2 feasibility

After Nano parity, keep the TP1 process loaded and replay fixed routed expert inputs as two sequential logical ranks. Follow the [Nano implementation](../research/2026-12-19-nano-implementation.md). Split only the routed intermediate dimension across W13 and W2. Keep routing, vocabulary and other replicated work intact. Sum corresponding FP32 W2 slots across ranks before BF16 rounding and expert weighting.

Compare reconstructed slots and weighted outputs with the ordered TP1 reference using the predeclared CPU tolerances. Require matching greedy IDs and stops on the short gate before timing. On failure, save the first divergent layer and slot, restore TP1 and skip split timings. This check is independent of native MTP rollback.

Record per-rank W13 and W2 times, local reduction time and FP32 payload bytes per reduction. Compare the slower rank plus estimated communication time with TP1 expert time. Report the communication latency that would erase any saving. Only a two-die run can establish actual collective latency and end-to-end speedup.

### P1 · Mini at 256K

Use the [TP1 profile](../../configs/mini-256k.yaml) after Mini parity. Allow roughly 16 minutes for two cold fills based on the earlier run. Check each chat retrieves its own code with no cold cache hits. Verify 262,144 cached tokens per history on the first warm turns, then repeat with longer answers within the context limit. Record first-token latency, decode per user, combined throughput, peak memory and preemptions. Keep shared-prefix results separate. Stop on cross-chat leakage, incorrect retrieval or memory pressure that causes preemption. Fall back to one chat for diagnosis.

### P1 · Mini TP2 feasibility

Run two logical ranks sequentially on the MI210. Compare the reconstructed result with TP1 using identical inputs, the planned reduction order and predeclared CPU tolerances. Verify rank-local DSpark cache rollback and eager versus graph outputs before timing. Keep TP1 as the fallback.

Measure each shard of packed NVFP4 W13 with fused activation, W2, partitioned 256K attention, vocabulary projection and DSpark verification. Separate quantisation and reduction costs. Record bytes per collective and estimate a range using the slower rank time plus explicit communication assumptions. Reserve RCCL, XGMI, simultaneous execution and end-to-end scaling claims for a real two-die run.

## Optional · M1.3 · Mini 768-token prefill regression only

Use up to 10 spare minutes before T+155 if the [768-token test](../research/2026-12-19-mini-chunks.md) is prepared and approved. Repeat the same 768-token prompts with prefix caching off and a 512-token chunk budget. Confirm each prefill splits into 512 + 256 tokens. Compare the original and optimised paths in both launch orders with identical greedy outputs and stops.

Report paired time to first token and server prefill time, with median and spread by order. If the slowdown repeats and time permits, disable just the 256-token tail optimisation to isolate its contribution. Restore the original path afterwards. If results disagree by order or the test is incomplete, record it as inconclusive.

## After the run

1. Copy this plan with actual timings, skipped work and reasons into `docs/research/YYYY-MM-DD-<device>-run.md`. Include the stop confirmation, build identities and results or links to the dated reports.
2. Add the archive to the [research index](../guides/workflow.md). Link evidence in the PR, update the roadmap and put qualified results on the relevant model pages.
3. Refresh this file in the same change. Carry forward unresolved work with its next check, clear run-specific approvals and deadlines, and link the archive. Keep this path stable.
