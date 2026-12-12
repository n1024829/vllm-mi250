# Optimise Inkling 2 Mini on one MI210

Work autonomously in the current `vllm-mi250` checkout. Implement, test and measure improvements to **single-user generation on one 64 GiB AMD Instinct MI210 (gfx90a), TP1**. Focus exclusively on `thinkingmachines/Inkling-2-Mini`. Start with local work and continue through the hardware experiments, evidence collection and shutdown.

## Start from the fastest measured build

Read `runs/wiline-mi210-20261212-followup/REPORT.md`, `ledger.md` in that directory, `READINESS.md` and `TESTING.md`. Inspect the working tree first. Important code is local and uncommitted. Preserve it and my other changes. Keep stock vLLM 0.35.0, ROCm 10.1, the pinned checkpoint, original quantisation and all loop passes. Keep changes local and experimental options reversible.

The control is `verified/fast` in the previous run, built with `--mini-expert-warps 2` and run with `--mode decode-graph`. It measured **21.65 decode tokens/s, 1.95 s to first token and 7.81 s total** at 1,024 input and 128 generated tokens, concurrency one, prefix caching off. Reproduce it on the same GPU. The 4.21 tokens/s eager run and 18.94 tokens/s four-warp graph run are historical comparisons.

## Execute the optimisation loop

1. Prepare the builds, tests and benchmark queue locally. Extend `cdna2.bench` to compare two builds with the same graph mode and warp count, recording build hashes and the single change under test. Reject mismatched inputs, missing warmups, incomplete streams and unverified replay. Keep the existing comparison tests passing.
2. Profile **the two-warp graph control**. The previous trace covered eager execution. Separate prefill and steady-state decode, verify FULL replay from runtime counts and a trace, and measure kernel time, gaps, memory, clocks and temperature. Keep profiling outside timed measurements.
3. Rank opportunities by measured time per generated token. If grouped expert multiplication still dominates, test a single-token path that avoids padded work, then tune tile sizes separately for NVFP4 and MXFP8. If launches or intermediate buffers dominate, test fusion or buffer reuse. Check bitwise projection outputs, routing, rounding and batch independence before full-model timing. Change one variable at a time. Keep negative results and combine only independently useful changes.
4. Run the detailed model tests on the **two-warp** control and finalists. The previous detailed tests used four warps. Reproduce score differences at generated positions 2 and 6 and the independent short-prompt disagreement. Compare incremental decode with full prefill at the first divergent layer and loop pass. Treat the local Transformers adapter as uncalibrated. Preserve the failed original low-effort recall case and report effort `none` separately. Continue diagnostic optimisation while investigating existing failures. Reject new regressions and keep qualification thresholds unchanged.
5. Confirm finalists against a fresh control using identical prompt IDs, two fresh engines per configuration, three warmups and five timed requests per engine, with held-out text on the second start. Alternate run order where feasible. Check all 581 isolation cases, all 11 application prompts, cache replay and streaming. Compare every output token. Report paired median speedup, 95% bootstrap interval, first-token and total latency, and peak HBM. Aim for at least 5% faster decode with the interval above parity, at most 5% first-token regression and no material memory increase. Separate diagnostic gains from production qualification.

## Rental and finish

Use only the existing WiLine MI210 `lively-tundra-4074`. Reconcile the 75-hour project budget with the latest ledger before starting. The last conservative balance was **62 h 53 min**. Count setup, idle time, retries and shutdown. Ask before exceeding the budget. Set a fresh UTC cutoff with an export reserve and verify shutdown access. Reuse the staged image and weights. Start only when ready, monitor the jobs and stop early when useful work finishes.

Copy the redacted evidence, patches, build manifests and exact reproduction commands locally. Verify archive and member checksums. Gracefully stop the VM, confirm WiLine reports **Stopped**, preserve its disk and address, and update the ledger. Finish with a concise comparison against 21.65 tokens/s, unresolved correctness issues, hours used and remaining, evidence paths and the next experiment justified by the measurements.
