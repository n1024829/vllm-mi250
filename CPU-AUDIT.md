# What to optimise on CPU next

16 December 2026 · Inkling 2 Mini on CDNA 2 · [Next MI210 run](prompts/mi210-prefetch.md) · [Full backlog](TASKS.md)

**Keep bundled seven as the comparison point.** All seven desktop investigations are documented below. Review the [revised job ledger](MI210-PLAN-1216.md) before planning further hardware work.

## Completed desktop follow-up

See [the seven-task CPU report](MINI-CPU-1216.md) for the recovered study, reproduction and remaining checks. The new fixtures track all six active means within 0.03. The linear-only shortlist awaits fresh samples. Selective AVX2 reuse cut the 512-token prompt median from 172.92 to 151.81 seconds. Keep generation on control. Compact planning, predictor changes, simulated scores and local calibration remain experimental.

## Original CPU list

| Order | Work to do | How to decide whether it helped |
|---|---|---|
| 1 | **Match the observed expert loads.** Add deterministic 8- and 16-row cases alongside the five [existing patterns](cdna2/verifier.py). Match both the active expert count and the distribution of rows per expert, separately for NVFP4 and MXFP8. Include two-client calls that ran with only eight live rows. | Require eight distinct experts per token, exact slot order, intact guards and correct output after changing and restoring routes. Check the histogram against the table below. Preserve the original five cases and report any change in candidate ranking separately. |
| 2 | **Prepare a BF16 linear-only comparison.** Use the 18 stable shape and width combinations below as a shortlist for the existing [verifier dispatch](cdna2/verifier_dispatch.py). Leave the four unstable cases on control. Exercise capture, fallback, split sums and changed weights in the [CPU harness](scripts/verifier_harness.py). | Check the output bits and the actual dispatch keys. Short prefill, ordinary decode and ineligible calls must keep their current paths. Require fresh device timings before enabling any entry. The upcoming expert trial leaves linear dispatch unchanged. |
| 3 | **Speed up local CPU inference.** Add a measured crossover to [AVX2 weight reuse](scripts/prefetch_avx.py). Compare the original, always-reuse and selective paths by format, W13/W2 and repeated expert count. Include 1, 2, 4, 8, 16, 32, 256 and 512 tokens. | Alternate launch order with fixed workers on an otherwise idle CPU. Require bitwise FP32 and BF16 agreement, identical routes, hidden states and greedy IDs. Time prompt processing and generation separately. Keep the original where the result is slower or unclear. |
| 4 | **Reduce planning work for sparsely used experts.** The [current planner](cdna2/verifier_ops.py) launches one block per assignment and marks duplicates inactive. Prototype a compact list of active experts with a fixed graph-safe capacity. Charge the extra compaction once across W13 and W2. | Compare live and inactive blocks, temporary bytes and instructions on the new and adversarial fixtures. Keep 16-row matrix arithmetic unchanged. Reject stale owners, duplicate writes, register spills or changed BF16 words. Compile offline before requesting a component trial. |
| 5 | **Test the cost of wrong prefetches.** Replay [saved development routes](MINI-PREFETCH.md) with no prefetch and budgets of 1, 2, 4 and 8 experts. Cap the first W13 fragment by bytes. Charge prediction, duplicate and unused reads, and vary the assumed cache retention. | Report useful and wasted bytes per visit and width, including a break-even hit rate. Compare with the existing predictor on disjoint development folds. The exported MI210 histograms lack expert identities and cannot establish prediction accuracy. |
| 6 | **Make the 256K score comparison runnable.** Connect the [fixed-prefix checker](scripts/cpu_context.py) to a bounded score collector. Rehearse one common target after cold and warm prefixes, then the seven-turn sequence. Include stale hits, eviction, reset and a deliberately changed prefix. | Locate the first differing score at identical token history. Reject mismatched prefixes or cache geometry. Check 262,144 hits on a new branch and 262,624 or 262,592 on exact repeats for 32- or 64-token alignment. Start with BF16. |
| 7 | **Extend the numerical and response checks.** Replay the [edit split divergence](MINI-CPU-STUDY.md) at fixed prefixes, isolating router, attention and reduction order. Expand the [local calibration](scripts/mini_calibration.py) beyond the first route. Separately prepare larger-cap cases for `discount`, `edit`, `lake` and `sql`. | Preserve the first differing stage, logit margins and greedy decision. Score visible answer, stop, JSON, symbol and tool compliance separately. Keep the locked 12 prompts unchanged and exclude held-out cases from tuning. |

**Recovery complete for the offline paths.** The [patch](runs/mini-decode-cpu-1215/mini-decode.patch) and private inputs remain local. The two device and session drivers still require the isolated A+B stack. See the [file reconciliation](MINI-CPU-1216.md#starting-point-and-recovery).

## Why these come first

### The existing synthetic routes overstate how many experts are active

On the latest fixed DSpark trace, grouped W13 and W2 took **4.678 ms per emitted token**, or **44.16%** of summed kernel time. Separate application captures tell us how many rows the experts receive. The potential speedup from pairing rows remains unmeasured.

| Clients | Live rows | Format | Observed active experts per visit | Synthetic estimate | Observed assignments at experts with 1–2 rows | Synthetic estimate |
|---:|---:|---|---:|---:|---:|---:|
| 1 | 8 | NVFP4 | 28.4 | 41.5 | 41.3% | 70.8% |
| 1 | 8 | MXFP8 | 28.3 | 41.1 | 41.8% | 69.7% |
| 2 | 8 | NVFP4 | 28.5 | 42.0 | 41.5% | 71.9% |
| 2 | 8 | MXFP8 | 27.7 | 41.0 | 40.3% | 69.6% |
| 2 | 16 | NVFP4 | 43.7 | 73.5 | 28.3% | 64.6% |
| 2 | 16 | MXFP8 | 44.4 | 74.9 | 28.4% | 66.1% |

I reconstructed the mix used by the [selector](scripts/verifier_select.py) from the [two captures](runs/wiline-mi210-20261215T203532Z-overnight/summary.json). For each group, multiply each synthetic histogram by its `closest` count and sum. Compare with the observed `experts_by_rows`. For histogram counts H₁ through H₁₆, mean active experts is the sum of counts divided by visits. The assignment share is (H₁ + 2H₂) divided by all assignments. Each retained call has 44 NVFP4 and four MXFP8 visits. The checks covered 1,131 single-client calls and 476 eight-row plus 316 sixteen-row two-client calls.

The sparse path specialises in one or two rows. Its potential benefit could look too large in this mix. A ranking reversal is possible and remains unmeasured. Use the additional fixtures as a sensitivity check, keep selection thresholds fixed and require application results.

### Most BF16 projection choices survived weight rotation

All [55 comparisons](runs/wiline-mi210-20261215T203532Z-overnight/b0/projection-summary.json) ran on the MI210. Twelve changed winners. Ten of those changes were the two grouped projections with 4,608 outputs and 64 inputs at each of five widths. The remaining two occurred at five rows, a parked width.

For the current seven-proposal path, **9 of 11 shapes at each of 8 and 16 rows** had the same winner in both weight conditions, at least 3% below each component control's median time. The [one-token plan](scripts/mini-mi210-linear.json) already uses many of those launch settings. Its [dispatch](cdna2/stage.py) is limited to one token. Check these exceptions before reusing that table.

- For 32 outputs and 2,304 inputs, both widths favoured block size 16, one warp and split K. The one-token plan uses two warps.
- For 2,304 outputs and 3,072 inputs, 16 rows favoured block size 32, two warps and split K. Eight rows favoured 16, one warp and split K.
- Leave both grouped 4,608-output cases at both widths on control. The winners with rotating weights were 5.6–19.2% slower than control with reused weights.

This is a shortlist from medians. The local export omits the 15 individual timing samples needed to check the ten-win rule. Request those counts or a verified selection report during the next projection capture. A projection speedup cannot be applied directly to whole-model latency.

### The desktop CPU path has a measurable crossover

The [AVX2 study](MINI-PREFETCH.md#8-avx2-cpu-inference) already checked 58,397,132 raw FP32 words. NVFP4 W2 ran at 0.97× control speed at eight tokens and 1.08× at sixteen. MXFP8 W2 reached 2.33× at 512. A [256-token forward](runs/mini-prefetch-1215/forward.json) took 93.09 seconds with control and 81.62 with reuse. That was one control-first comparison under competing load. The later [balanced measurements](MINI-CPU-1216.md#3-avx2-cpu-inference) supersede that comparison for desktop planning.

## What has already run and what remains

| Area | Completed work | Next unanswered test |
|---|---|---|
| Ordinary Mini | [12 December](runs/wiline-mi210-20261212-optimise/REPORT.md) fixed decode went from 21.68 to 34.21 tokens/s with the packed lookup loader. The linear plan and occupancy tuning took the fastest build to 37.66. [Parity](runs/wiline-mi210-20261213T1415Z-dev/REPORT.md) improved recall at 35.54. | Preserve separate controls. Old performance-build scores and failures cannot qualify a new parity build. |
| Bundled DSpark | [15–16 December](runs/wiline-mi210-20261215T203532Z-overnight/REPORT.md) confirmed 1.594× and 1.563× paired end-to-end speedups at one and two clients with five repeats. Across both repeat counts, 384 requests in 288 batches matched tokens and stops. 128 requests hit a cap. The separate fixed graph test reached 112.10 tokens/s. | Keep seven as the reference. Check completion separately. Application acceptance was 27.7% compared with 70.8% on fixed prompts. Preserve that distinction when comparing improvements. |
| Width and drafts | Direct four lost both paired comparisons. Trimmed four fell back to eager ten times. The fix has CPU coverage. [Full CPU replay](MINI-CPU-STUDY.md) covered 874 offsets. [Intuit](DSPARK-POLICY.md) took 237 vs 282 simulated rounds. Adaptive selection and branching were modelled. | Park width until sustained higher concurrency is feasible. Require startup and live two-request graph proof for trimmed four. Compare Intuit separately on a stable backend. Adaptive execution still needs device support and measured round costs. |
| Expert kernels | The [loader study](runs/mini-decode-cpu-1215/A/REPORT.md) checked exhaustive unpacking and selected output tiles. The [verifier](MINI-VERIFIER.md) compiled 304 objects and matched 294,912 BF16 words. The shortcut for singleton experts changed 22 of 73,728 words and stays rejected. | Verify full device arithmetic, subnormals, real dispatch, changed routes, planner cost and separate W13/W2 timings before application tests. The 16-row prefill pairing scheme saves no tile reads at verification widths. |
| Fusion | [14–15 December](runs/wiline-mi210-20261214T200755Z-native/REPORT.md) measured A at +7.38% and B at +2.91% on ordinary fixed decode. DSpark plus A gained 4.43% on two fixed prompts. A+B has [offline checks](runs/mini-decode-cpu-1215/REPORT.md). | Independent scores gate the full trials. Compare A against fresh DSpark on all 12 tasks, then A+B against fresh A if it survives. Include cancellation, all 48 sums and five-repeat confirmation. |
| Response quality | [Reserve64](prompts/parallel-cpu/results/A-responses.md) passed 14/14 in each mode against 11/14 for the default. Both zero-budget requests looped without text on GPU. Masking THINK produced answers on CPU. The prior disabled-tool study had zero calls in 54 replies but 15 symbol omissions among 18 adversarial requests. | Compare both zero cases on device, retaining five controls and seven positive budgets. Check visible answers and calls independently. Complete the blinded review. |
| Scheduler and prefill | [Five budgets](prompts/parallel-cpu/results/D-scheduler.md) were measured. 4,096 is a candidate. [Paired prefill](MINI-PREFILL.md) and [lookahead](MINI-PREFETCH.md) have CPU and compiler evidence. The 37.74% reduction at 512 tokens is modelled logical traffic. | Repeat in reverse order at 1K/8K. Check 511/512/513 boundaries, the 256 tail and planner costs. Full paired prefill needs calibrated scores and at least 5% TTFT improvement at 1,024 and 3,840 with no median decode loss. |
| Long context | [Both BF16 builds](prompts/parallel-cpu/results/G-context.md) hit 262,144 tokens and retrieved four codes, yet all 18 streams differed. [Convolution tails](MINI-EXTENSIONS.md) and [INT8 KV](MINI-KV.md) passed component checks. INT8 changed 81,303 of 101,376 gated values relative to BF16. | Obtain matched BF16 scores first. Compare each change separately at 4K before 256K. Check eviction, warm and cold prompts, retrieval, scores, throughput and usable capacity. The projected 3.875 GiB KV saving is unverified on hardware. Defer 1M. |

## Which hardware tests are actually queued

The [seven-hour plan](runs/mi210-seven-1216/final/seven.json) preserves the [27 focused jobs](runs/mi210-loop-1216/final/focused.json) and adds up to eight diagnostics. The [offline rehearsal](runs/mi210-seven-1216/final/seven-rehearsal.json) used simulated engines. The [handoff](prompts/mi210-prefetch.md) governs execution on a separately authorised MI210.

| Jobs | Scope and evidence required |
|---|---|
| 1–19 | Repeat admission on the new build, including the independent zero-budget comparison at jobs 3–4. Routine mode retains 14 graph and 11 eager model tests, smoke and the fixed eager reference. Use complete eager coverage for qualification or a suspected mode regression. |
| 20–22 | Fresh route captures for this build and 20 verifier cases. The historical captures inform fixture design. They cannot supply the new build's selection evidence. |
| 23–24 | Run eligible expert choices at one and two clients with three repeats and 72 paired requests each. Require unchanged IDs, stops, acceptance and graph evidence. Zero eligible choices means no timing result. |
| 25–26 | Standalone `packed16` and `exact16` against lookup. Require 28 correctness and timing cases per loader, all 2,304 output columns and actual dispatch. |
| 27 | [Loop controller down](MINI-LOOP.md). Compare three CPU-screened kernels at 1, 2, 8 and 16 rows using real Mini weights and seeded inputs. |
| 28 | Summarise private launch-to-health receipts from passing jobs. No extra engine. |
| 29–32 | Separate 96-case sensitivity comparison and projection wins at 8, 16 and 1 rows. Preserve the five selector patterns. |
| 33–34 | Paired prefill at 512/256 only if both timeouts and margins fit. |
| 35 | Compare full and parallel repeated verification on the rental host, charging index construction. Keep the canonical hashes. |

**Deferred** work includes predictive W13 application trials, repeated profiles, linear-only application trials, five-repeat confirmation of new winners, full fusion, context, higher concurrency and release qualification. The [release checks](TESTING.md#implemented-evidence-contract) still require independent accuracy, isolation across slots and cache states, held-out answers, matched launch orders, timing and memory review. The [19 local teacher rows and eight greedy rows](MINI-CPU-STUDY.md#calibration-prepared-for-review) are diagnostic. The reviewed score file, metadata and reference environment settings were absent at the documented locations. Keep the [redistribution decision](PROVENANCE.md) separate.

## Other project work worth retaining

| Work already done | Useful follow-up once the Mini priorities are covered |
|---|---|
| [Shared draft selection and replay](DSPARK-REUSE.md) produced three identical weighted reports and 56 identical compiled objects. [Shared expert projections](PACKED-EXPERTS.md) already cover NVFP4, MXFP8 and MXFP4. | Keep these regressions when adding kernels. Preserve each model's scale, activation and reduction rules. |
| [Small](SMALL-DSPARK.md) recovered all 42 CPU proposals. [Fusion](SMALL-FUSION.md) covered 96 simulated rank cases. [TP8 sizing](SMALL-256K.md) is an estimate. | Stress alternative rank reduction orders and near ties on CPU. Real collectives, memory and target acceptance need a separate TP8 test. |
| [Tiny Ergo](ERGO-EXACT.md) reproduced 676,096 BF16 words in the corrected interpreter after a device failure. [Ergo draft attention](ERGO-DSPARK.md) matched two synthetic fixtures. | Extend the ordered arithmetic to wider rows and difficult cancellations. The earlier device failure remains open. No full Ergo target is established. |
| [Mistral 5 Nano and Flash](MISTRAL-5.md) use pinned first recurrent and sparse blocks, selected experts and bounded draft heads. | Verify packed projections, restore every draft acceptance length and compare against masked attention and dense expert controls. Full-model quality and hardware remain untested. |
| [DFlash2](READINESS.md#dflash2-on-the-desktop), [speculative cache](prompts/dspark-handoff.md#isolated-cache-probe), [mixed traffic and MI250](REVIEW-RUNBOOK.md) have offline preparation. | Keep separate from the Mini run. Test 4K speculative cache serially before concurrent reuse. MI250 still needs physical topology, transport and two-replica vs TP2 tests. Avoid repeating the rejected singleton shortcut or non-adjacent all-reduce/RMS fusion. |

## Audit trail and work outside Git

The snapshot started at `a4c4126` with 59 modified and 131 untracked files. I checked 30 local branch tips, all 15 additional worktrees, the parallel CPU reports and 11 dated MI210 reports including failed preflights. The additional worktrees were clean. Branch-only paths were the former vendor layout and old parity patch. Eight Python paths had alternate versions outside the main commit history. All their function and class names were present in the checkout. This inventory leaves behavioural differences between versions untested.

The most important exception is the [isolated Mini decode study](runs/mini-decode-cpu-1215/REPORT.md). Of the 32 paths in its patch, four matched the checkout after line-ending normalisation, 18 differed and **ten were absent from the main working tree**. The original copies are in [the isolated source](runs/mini-decode-cpu-1215/src/).

- `scripts/dspark_efficiency.py` and `tests/tiers/cpu/test_dspark_efficiency.py`
- `scripts/mini_decode.py`, `mini_decode_device.py`, `mini_decode_dry.py`, `mini_decode_fixed.py`, `mini_decode_session.py` and `tests/tiers/cpu/test_mini_decode.py`
- `scripts/mini_loader_compile.py` and `scripts/mini_loader_interpret.py`

The loader execution scripts are already in the main checkout. The [combined handoff](runs/strata-ready/START.md) also retains the comparison drivers. Eight of the ten paths above have since been restored. Keep the A+B selector and dependent drivers separate from newer evidence checks.

### Checks repeated on 16 December

- After the seven investigations and queue changes, [CPU](runs/cpu16/cpu-final.log) passed 1,285 tests and three subtests. [Draft CPU](runs/cpu16/draft-final.log) passed 235 with the same read-only warning. [All four plan rehearsals](runs/cpu16/final.log) passed offline.

- [Checkout CPU](runs/project-audit-1216/cpu.log) passed 1,235 tests and three subtests. [Draft CPU](runs/project-audit-1216/draft.log) passed 231 tests with one PyTorch warning about a read-only buffer.
- [Isolated study verification](runs/mini-decode-cpu-1215/verify.py) passed 446 checksums, eight staged sites and three schedules. [Five focused test files](runs/project-audit-1216/isolated.log) passed 122 tests there. These overlap the checkout tests and are reported separately.
- The [local analysis](runs/project-audit-1216/audit.py) checked 21 overnight ZIPs against their sidecars, matched all four final comparisons to the validation file, checked the two queue archives and their focused and full rehearsal identities, and reconstructed the [route distributions](runs/project-audit-1216/routes.json). The comparisons use the exported summaries. Raw private device traces were not re-run.

Links under `runs/` refer to local evidence excluded from Git. No GPU session, serving change or performance promotion was made in this audit.
