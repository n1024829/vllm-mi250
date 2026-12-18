# Next session · CPU investigation and project decision audit

Work in the local `vllm-mi250` checkout. Complete the audit and implement the feasible CPU work below. The immediate goal is 3,000 fresh input tokens/s at 1K–4K on one MI210. The deployment goal is responsive service for four users sharing a 256K prefix. Treat cold fill, warm turns and decode as separate measurements.

Use local files, cached dependencies, CPU and offline compilation only. Keep the GPU stopped. Do not access the provider, use SSH, transfer data, start a server or change serving defaults. Preserve existing edits, failed runs, frozen packages, accuracy gates and held-out inputs. Keep private evidence under a fresh ignored `runs/` directory. Record progress, commands and checksums so work can resume. Continue independent work around missing inputs.

## 1. Audit before editing

Follow [the project decision audit](project-decision-audit.md) in full as a read-only first phase. Record the starting revision and available history. Trace old user goals through implementation, CPU tests, device receipts, actual workloads and decisions. Include other model ports, serving, accuracy, rejected approaches and deferred work. Explain which priorities disappeared from later plans, which changed scope and which now have evidence to reopen them.

Start with [TASKS](../TASKS.md), the [CPU audit](../CPU-AUDIT.md), [18 December plan](mi210-next.md) and local `runs/mi210-combined/REPORT.md`. Check the files listed in `closeout.sha256` against their digests. Verify the compact results against their individual sidecars. If private evidence is unavailable, identify the exact gap and limit conclusions accordingly. Save the decision register and coverage inventory before implementing changes.

## 2. Reanalyse the existing data on CPU

Build a reproducible, tested analysis that reads compact results without altering them. Keep synthetic fixtures and actual measurements clearly separated.

- **Prefill.** Recompute client and server rates, time to first token, decode and peak HBM from both orders. Show each start, the pooled medians, paired changes and sensitivity to individual repeats. The 768-token prompt regressed in both orders. Check for order effects and explain what one repeated prompt per length can establish.
- **256K.** Reconcile all 15 cache admissions and the warm 512-token suffix and ten changed branches. Look for available chunk and queue timings. Separate observations from estimates and list missing timestamps. Do not infer per-kernel cost from total time or count cached tokens as fresh input.
- **Wave64.** Use the [order comparison](../scripts/mi210/wave_compare.py) to investigate the four-client application reversal. Compare control drift, refill throughput, overlap, latency and finite-batch effects by seed. Retain the incumbent unless the evidence warrants a different decision.
- **DSpark.** Review the [sampler evidence](mini-1218-followup.md#3-explain-the-sampler-decision-and-design-a-repeat) and outstanding repeat. Keep target temperature separate from draft sampling. Preserve the existing completion and latency criteria. Identify the smallest missing comparison and avoid duplicating work already verified.

## 3. Implement and test the next prefill experiment offline

Use isolated experimental builds based on [the load study](../MINI-LOAD.md) and [site builder](../scripts/mini_load_sites.py). Compare the control, 512-only optimisation, 256-only optimisation and both. Exercise 256, 511, 512, 513, 768, 1,024 and 4,096 fresh tokens with several matched prompts per length. Keep the scheduler budget at 512 and prefix caching off. Verify actual eligibility, residual rows, NVFP4 and MXFP8 routing, output parity and fallback on mixed batches, graph decode and unsupported shapes. Test both expert projections. Use CPU reference checks and offline gfx90a compilation where cached tools permit. Keep offline and runtime Triton versions separate.

Prepare separate profiling and unprofiled timing modes. Record per-shape dispatch counts, planner cost, expert projections, other BF16 projections, attention, host gaps and memory. Account for overlapping kernel intervals. Reject incomplete traces, missing dispatch, mismatched prompts and silent fallbacks. Compare the existing profile implementation with the proposed workload before relying on it.

For the long-context path, prepare bounded trace windows for early, middle and late 4,096-token chunks with one cold fill. Preserve the cache fix. Prepare a separate four-reader test that measures admission, queueing, first token and decode for changed 32-token suffixes. Require full shared hits. Do not assume the short-prompt kernels can process 4,096-token chunks.

## 4. Verify and hand off

Run targeted regression tests, the full available CPU suite and offline dry runs. Include negative tests for parity, evidence corruption and wrong dispatch. Explain any failures or unrun checks. Report CPU evidence separately from hypotheses requiring hardware.

After the read-only audit, update the project checklist with supported decisions and revisit conditions. Link every high-priority open ID to a follow-up, a proposed job or a reason for deferral. Prepare a minimal future GPU plan with matched controls, reversed orders, acceptance criteria, early exits, time estimates and shutdown reserve. Do not start it.

Finish with the most important missed directions, code changes, test results, evidence paths, remaining uncertainty and a recommendation on whether another paid boot is justified. Leave private inputs and results out of Git.
