# Optimise Mini decode on the desktop CPU · 15 December 2026

Start now in the local `vllm-mi250` checkout. Implement, test and rank experimental improvements to Inkling 2 Mini decode on one MI210 (TP1, gfx90a). Use today's CPU time to prepare a short, reproducible GPU comparison. Prioritise end-to-end performance on the twelve application prompts at one and two clients. Retain the fixed 1,024-input / 128-output benchmark for comparison. Finish with runnable code, tests and evidence.

Work offline and CPU-only. No GPU execution, VM or provider access, live servers, downloads, uploads, push or merge. Preserve user edits, private inputs, existing runs, pinned dependencies, model weights, plugin sources, serving defaults and accuracy gates. Keep experimental paths opt-in and reversible.

## Establish a shared baseline once

Inspect Git status, worktrees, available cores, RAM, disk and cached tools. Record the base SHA and relevant local differences. Use an isolated working copy or worktree and a fresh ignored `runs/mini-decode-cpu-<id>/` for results. Keep the original checkout accessible read-only. Verify Python imports resolve to the intended tree.

Use `runs/wiline-mi210-20261214T200755Z-native/` in the original checkout as the evidence root. Read `REPORT.md`, `summary.json`, `b1/verified.json`, `speed-study/README.md` and the project's `MINI-FUSION.md`. Check archive hashes, job status and build identities. Record a shared manifest of the controls, inputs, seeds and tool versions. Two details matter here.

- The overnight base was `16eb9e8`. The DSpark fusion worker overlay in `b1/src/cdna2/mini.py` may be absent from a clean checkout. Compare it with the local file and `runs/mi210-live-fusion/combined/overlay/cdna2/mini.py`. Reproduce the verified worker in isolation and record the difference.
- The study scripts write beside their inputs. Adapt them to separate input and output roots before running. Use the original runs only as data. Exclude synthetic rehearsals, the failed first two-client job and blocked jobs.

## Run independent work in parallel

Use up to three parallel subagents for A, B and C if available. The coordinator owns D, shared staging and final integration. Give each worker separate files, temporary directories, build outputs and Triton caches. Cap thread pools, starting with one BLAS/OpenMP thread per worker. Stagger memory-heavy jobs if RAM runs low. If working alone, overlap independent processes where useful.

Correctness checks, trace analysis, interpreter runs and static compiler counts can overlap. **Only comparative CPU timings need an idle machine.** Skip timing unless evaluating actual host-side work. For those comparisons, pause other heavy jobs, fix thread counts and inputs, warm both variants, alternate control and candidate order in repeated blocks, and report paired medians and spread. Never rank GPU kernels by CPU emulation time.

### A · Grouped expert multiplication and padding

Reproduce the `speed-study/` control, `packed16` and `exact16` results against the pinned staged Mini kernel. Implement independently selectable NVFP4 loaders for W13 and W2. Verify alignment, launch parameters, FP16 subnormal handling and actual selection. Keep MXFP8, unsupported shapes and unaligned inputs on the control path. If dispatch cannot be proven safe, retain a component-only experiment.

Repeat the exhaustive 131,072-word unpacking comparison against the independent oracle and control. Extend the existing 32-column grouped checks across multiple output tiles, including the last. Exercise 64 and 128 routed rows, ordinary eight-row fallback, skewed and dispersed routing, repeated experts, padding and skipped tiles. Check slot ownership, masked writes, scaling, reduction order and BF16 output bits.

Measure useful versus padded rows and estimated bytes by routing pattern. Separate real route evidence from synthetic distributions. Prototype one way to reduce wasted work if justified, accounting for planning cost. Test it separately from loader changes. Cross-compile matched variants with cached Triton 3.9.0 for HIP gfx90a wave64. Compare assembly, loads, matrix instructions, registers, spills, scratch and shared memory. Preserve negative results. A lower instruction count alone establishes no speedup.

### B · Combined Fusion A and B

Use `cdna2/fusion.py`, `cdna2/fusion_ops.py` and the existing fusion scripts. Develop a separate A+B experiment alongside control, A and B. Preserve the existing single-variant interface. Reuse A's activation, routing weight and W2 input quantisation, then B's ordered sum of eight expert outputs after W2. Check gamma is applied once, BF16 rounding boundaries, cancellation, padding, both formats and unsupported-path fallback.

Compare intermediate and final bits with an independent unfused reference. Exercise the actual kernels in the Triton interpreter and compile offline. Test ordinary and DSpark worker selection, including rejection of mismatched builds. Show how the later GPU trace will distinguish each path. Compare A+B against A to isolate B's incremental contribution. Keep the loader experiment separate.

### C · Speculative decoding efficiency

Extend the analysis in `speed-study/analysis.py` and `scripts/dspark_cost.py`. Combine the passing three-repeat single-client job from `b0/exports/` with the five-repeat single-client job from `b2/exports/`. Check both successful two-client jobs in `b2` separately. Count each job once even when archives include earlier results.

Reconcile 192 single-client pairs, 6,032 rounds, 11,696 accepted out of 42,224 proposals, about 2.89 delivered tokens per round and 49.56 ms per round. Explain discrepancies. Separate pooled decode rate from median request rate, two-client throughput, first-token latency and total latency. Report per-task acceptance by position, natural stops, capped outputs and incomplete final rounds.

Model 1, 3, 5 and 7 proposals and a simple adaptive policy using only information available before each decision. Compute the round time each would need to beat seven proposals. Include bonus tokens, terminal truncation and sensitivity to changed acceptance and round cost. Shorter rounds change future prefixes. Label estimates and bounds explicitly, reserve held-out cases for evaluation and document missing evidence. Trace the fixed-seven constraints in the draft, scheduler and graph code. Keep this study offline and the live contract unchanged.

### D · Prepare the future hardware comparison

Build a local benchmark driver and synthetic rehearsal while A–C run. Use the existing fusion and expert timing tools where possible. Fail closed on bad hashes, incorrect bits or IDs, missing dispatch, silent fallback, incomplete pairs, changed acceptance under equivalent settings or missing graph replay. Prove the rehearsal cannot launch hardware or qualify a build.

Prepare exact commands for a later authorised session. Check device arithmetic and matched component timings first. Separate W13/W2 and NVFP4/MXFP8. Request counters for memory traffic, cache behaviour and matrix/vector utilisation where available. Keep profiler captures separate from uninstrumented timings. Compare DSpark alone with DSpark + A on the twelve prompts, then test surviving changes individually against fresh matched controls. Include reversed launch order, warmups, recovery, fixed prompts, both client counts, token and stop parity, acceptance, first-token and total latency, throughput and peak HBM. Preserve existing qualification criteria. Do not start this session.

## Integrate and finish

Integrate in the isolated copy after the independent checks. Run focused tests, the combined `python -m pytest --tier cpu -q` suite, offline staging and compatibility checks, the synthetic rehearsal and `git diff --check`. Verify unchanged default dispatch and rollback. Keep optional dependencies out of basic CPU test collection.

Save a scoped diff, reproducible commands, hashes, test logs, compiler summaries, model assumptions and a concise `REPORT.md`. Separate historical device measurements, new CPU checks, estimates and pending GPU questions. For each candidate give a decision, evidence, first failure if any and the smallest useful next device test. Continue independent work if a dependency is unavailable. Report the output path and prioritised shortlist without claiming unmeasured GPU gains.
