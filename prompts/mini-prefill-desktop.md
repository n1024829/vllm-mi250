# Improve Inkling 2 Mini prefill on the desktop CPU

Start now in the local `vllm-mi250` project. Implement and test a prefill optimisation for Inkling 2 Mini on one AMD MI210 (gfx90a). Work through the implementation, tests, offline compilation and benchmark rehearsal autonomously. Leave a GPU-ready experiment or a documented reason to reject the candidate.

The goal is to get closer to **8,000 uncached input tokens/s for one user at 1K to 4K context**. Treat 3,000 and 5,000 as intermediate targets. At 1,024 input tokens the stretch goal is 128 ms to first token. At 3,840 it is 480 ms. Preserve model accuracy and single-token decode performance. Count fresh prompt tokens only and report server prefill time separately from client time to first token.

## Keep the desktop work independent

- Work offline on the desktop CPU. Leave the VM, GPU, provider, queues, timers, deployment, ledgers and original results untouched. No hardware jobs, downloads, publishing, pushing or merging. Do not wait for the active campaign.
- Inspect the existing worktrees and Git status. Create or resume a separate worktree on `codex/mini-prefill-desktop` from the current committed base. Record its SHA. Preserve concurrent edits. Read the original checkout's uncommitted changes and ignored results in place. Run your own code from the new worktree and check import paths. Reuse staged weights, Python environments and cached WSL Triton tools read-only where available. Write new outputs under the worktree's ignored `runs/`.
- Keep stock vLLM, ROCm, model weights, vendored source, existing build profiles, accuracy thresholds, DSpark and serving defaults unchanged. Use a separately selectable experiment with an exact control and an easy rollback. Keep raw data and local paths private.

## Establish the baseline

Read the original checkout's `runs/prefill-cpu-20261213/REPORT.md` and `runs/prefill-cpu-20261213/study.py`, the latest `prompts/mi210-diagnostics.md`, `MINI-FUSION.md`, and any completed short comparisons in `runs/wiline-mi210-20261213T1415Z-dev/`. Check the overnight profile archive and December 12 optimisation sweeps referenced by the study. Recalculate the relevant numbers from the saved measurements. Separate measured and parity builds, cold starts, warm uncached prompts and cached follow-ups.

At 1,024 and 3,840 tokens, grouped expert matrix multiplication and other projections accounted for about 75–79% of summed prefill kernel time. Quantify the remaining costs and the end-to-end gain needed. Do not assume a cliff at 3,840 or infer wall time from summed kernel percentages. Keep the existing 512-token chunk size for the first comparison.

## Implement the first candidate

1. Trace `Cdna2MoE.forward`, the expert alignment, staged `_grouped_mm`, `cdna2/stage.py` and `cdna2/packed_timing.py`. Check how W13 indexes source tokens and W2 indexes routed rows. Record the actual packed formats, tile sizes, scale layouts and accumulation order.
2. Prioritise **reusing a packed weight fragment across two adjacent 16-row tiles belonging to the same expert**. The desktop simulation counted 41–43% fewer logical loads at 512 tokens. Test whether one workgroup can unpack once and update two separate accumulators. Handle odd tiles, tails and padding without double writes. Include the cost of finding tile pairs and avoid host synchronisation. Compare generated code and register pressure to the original kernel. The simulation provides no GPU speed measurement.
3. Keep unsupported shapes and decode on the exact control path. Check how to distinguish prefill from batched decode and mixed requests before selecting a variant. If a safe runtime dispatch is unavailable, keep the experiment in an isolated kernel benchmark. Preserve quantisation, scaling, ordered FP32 reductions, BF16 rounding, routing and all three loop passes. The earlier `kpack=2` sweep changed MXFP8 outputs. Exclude that shortcut from the control and keep any separate NVFP4 investigation isolated.
4. If pairing proves impractical, explain the evidence and implement a smaller alternative targeting the measured bottleneck. A good fallback is tuning the multirow BF16 projection tiles or split-K plan while retaining the exact grouping and addition order. Keep changes independently testable. Defer attention changes, larger chunks and combined optimisations until the first comparison is interpretable.

## Test and prepare the next MI210 comparison

- Build an independent CPU reference and exercise the candidate code using the Triton interpreter or equivalent checked emulation. Cover both formats and projections, representative real-weight slices if available, uniform and skewed routing, repeated experts, empty experts, odd tile counts, stale padding and mixed requests. Include boundaries around 16, 32, 128 and 512 rows, plus the one-token fallback. Verify expert ownership, each output written once, exact intermediate and output bits where applicable, and negative tests that catch injected faults.
- Use cached tools to compile control and candidate offline for gfx90a. Inspect assembly for reused loads and conversions, matrix instructions, spills, registers and shared memory. Compare at matched shapes. Run the relevant CPU tests and offline build checks. Report any missing dependencies and continue independent work.
- Prepare and dry-run a separate benchmark that cannot contact the VM by default. For a future authorised MI210 session, require component equality, changed-input graph replay where applicable, ordinary model and isolation checks, then matched unprofiled timing with alternating engine order. Compare uncached 512, 1,024 and 3,840-token prompts, the 511/512/513 boundary, held-out text and a 1,024/128 decode regression control. Record input/output IDs, first-token latency, server prefill time, decode rate, memory and launch behaviour. Refuse a speed claim on missing or mismatched evidence. Keep 8K–64K scaling and larger chunk tests as separate follow-ups. Do not run 256K or 1M jobs.

Finish with the code, tests, reproducible commands and a concise report. State what changed, what passed, what failed, which evidence is simulated or historical and the smallest useful GPU test to run next. Make a clear recommendation on whether the candidate deserves GPU time. Leave the new worktree ready for review.
