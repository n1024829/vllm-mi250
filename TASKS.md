# Open work

See the [16 December CPU audit and ranked optimisation list](CPU-AUDIT.md) for completed experiments, work preserved outside Git and the remaining device checks.

## Desktop follow-up · 16 December

- [x] [Recover offline tools and complete the seven CPU tasks](MINI-CPU-1216.md). The 96 synthetic fixtures cover six observed groups. Retain the five selector patterns. Keep the isolated A+B serving stack separate.
- [x] Check CPU inference, compact planning, causal prefetch costs, BF16 forced scores, edit divergence and all-route calibration. Keep selective reuse experimental for longer CPU prompts only.
- [ ] Obtain independent scores and blind review. Larger caps, simulated cold/warm scores and local teacher rows cannot clear those gates.

## Next fresh MI210 run · grouped expert decode first

- [ ] **On failure, reproduce and repair on the desktop CPU.** Follow the [repair and retest procedure](prompts/mi210-prefetch.md#cpu-repair-and-gpu-retest). Keep useful independent GPU work running. Give a verified fix priority over repeats when it can reach the failed check on the same boot. Preserve the failure, repeat all applicable checks on the new build and leave the original cutoff and shutdown reserve intact.
- [x] **Prepare the [seven-hour queue](runs/mi210-seven-1216/final/seven.json).** Select `scripts/mi210/decode_queue.py` with `--reserve64-zero --short-eager --seven-hour` on one MI210. Follow the [verified handoff](prompts/mi210-prefetch.md#sealed-package) for all commands. The previous run is closed. This plan requires new authorisation.
- [x] **Investigate admission cost.** The [audit](MI210-ADMISSION.md) reconstructs three previous runs and compares parallel verification on the real Mini shard. All timed controls and original hashes remain in place.
- [ ] **Jobs 1–19.** Require all 14 model tests on graphs before the 11 [eager parity checks](prompts/mi210-prefetch.md#eager-and-graph-coverage). Run the 33 long responses once on graphs. Retain the smoke check, traces, chunking and full fixed DSpark eager reference. All 12-task timing comparisons use graphs.
- [ ] **Run the paired response diagnostic at jobs 3–4.** Require fresh decode-graph servers for both arms and verify live FULL replays. Follow the [response checks](prompts/mi210-reserve64-zero.md#results-to-review) with the new plan hash. Record actual times for jobs 3, 4, 10 and 16 to check the projected saving.
- [ ] **Report the comparison independently.** Require all five controls and seven positive-budget outputs to match, then check both zero-budget answers, JSON correctness, symbol, natural stops and no calls. Retain the original admission results and serving defaults. Allow a further 20-minute job timeout plus the normal 90-second admission margin within the existing work limit.

- [ ] **Jobs 20–22.** Capture fresh routing at one and two clients. Compare the [verifier kernels](MINI-VERIFIER.md#cpu-results) at 8 and 16 rows, including packed W13 and W2 independently, the shared planner and both sparse tile sizes. Check changed and restored routes.
- [ ] **Jobs 23–24.** Use seven bundled proposals throughout. Time only eligible expert dispatch choices against fresh seven-proposal controls across all twelve tasks. Check 72 paired requests per concurrency, native proof, output and stop equality, graph replays and identical acceptance counters. Report zero requests explicitly when no choice qualifies.
- [ ] **Jobs 25–26.** Run the [CPU-tested grouped loaders](runs/mini-decode-cpu-1215/A/REPORT.md), `packed16` and `exact16`, as independent component jobs. Check both projections, all 28 cases, exact FP16 unpacking and BF16 outputs, fallback controls and actual dispatch. Report kernel time separately from application decode throughput.
- [ ] **Job 27.** Run the [loop controller down benchmark](MINI-LOOP.md#queued-device-comparison) after the grouped experts. Check exact BF16, guards, changed and restored graphs, launch identity and all 16 cases. Report per-launch microseconds and both orders against each control. Check for an eligible CPU repair before proceeding.
- [ ] **Job 28.** Compare per-job server readiness with elapsed time using existing private receipts. Review JUnit durations offline where available.
- [ ] **Jobs 29–32.** Check 96 sensitivity cases separately from the five selector patterns. Collect per-shape wins at 8, 16 and 1 rows under both weight regimes.
- [ ] **Jobs 33–34.** Start 512/256 prefill only with more than 33 minutes of work time left for both. Keep both sizes and all paired samples.
- [ ] **Job 35.** Run the host checkpoint pilot last. Check every byte against the locked reference and compare both scan orders including index cost.

**Defer** repeat profiles, predictive W13 application trials, five-repeat confirmation and four versus seven. Keep linear-only dispatch, fusion, new predictors, larger responses and BF16 long-context work in [separate plans](MI210-PLAN-1216.md#cpu-findings-and-deferred-work).

**Allow up to seven hours and finish early.** The [replay](runs/mi210-seven-1216/final/schedule.json) puts admission at 2:18:07, the expert decision at 3:51:43, both loaders at 4:11:43 and the controller at 4:16:43. With cleanup, planning finishes 35 jobs at **5:18:29** and slower finishes 29 at **5:45:44**. Protect the final 75 minutes. Require the entire timeout and 90 seconds strictly before T+5:45 for each start. Skip unaffordable extras, never trim samples, and close when the last useful job finishes. Follow the [job ledger](MI210-PLAN-1216.md) and [fresh retest rules](prompts/mi210-prefetch.md#cpu-repair-and-gpu-retest).

| Verified package or plan | SHA-256 |
|---|---|
| Archive | `c37a76331462a21007094b2fd2f06e66e64fe044489a826df8c778dedc9f57a8` |
| **Seven-hour run** | `39ce7d59aeb6eeb9570cafd3ff65e91c11ea0ec564935263c86e18815b23c5f8` |
| Routine full / focused | `814c56c342e88230f9e9d3f9e1d3a91e3ecb26244bb4782692977168c542ae52` / `41a1013c51f5cdf8e75fb0660776ada6d5316a753c1a064e869f960721be3e03` |
| Full eager / focused | `480d4ad0ee698ce5b51735883bbf8e9c728b2b515dc1f8305bdc2d427628e29f` / `3d1f3923e81f01f964144392a56574ea1bb1c3d6780514e0380563d2777b5c07` |

Regenerate offline with `python3 -B -m scripts.decode_package "$parent" "$out"` then `python3 -B scripts/mi210/verify_decode_bundle.py "$out" --evidence "$root/runs" --inputs "$inputs" --window 25200` using the pinned parent and locked input paths in the handoff. Bind one plan before launch and repeat its prerequisites on every replacement build. No execution is authorised.

## Overnight MI210 plan · 15–16 December 2026

**Closed at 02:49:22 UTC on 16 December.** WiLine confirmed the retained MI210 stopped. The [morning report](runs/wiline-mi210-20261215T203532Z-overnight/REPORT.md) and [benchmark data](runs/wiline-mi210-20261215T203532Z-overnight/summary.json) cover 25 passes, one failed screen and six blocked jobs in the first queue. A fresh two-way screen and six subsequent jobs passed on the same boot. The additional 50 minutes were unused. The estimated allowance is 1,542 minutes, subject to billing reconciliation. All session permissions and the guest fallback have expired.

- [x] **Validate bundled seven against ordinary Mini.** Direct four missed both bracketing controls. All 384 paired requests matched on tokens and stops across twelve tasks. Five-repeat median paired speedups were 1.594× at one client and 1.563× at two. Of those 384 pairs, 128 reached the output cap. Independent accuracy review remains open.
- [x] **Profile the shared backend.** Grouped W13 and W2 took 44.16% of measured DSpark kernel time. At 8 and 16 rows, about 71% and 78% of assignments could form same-expert pairs. Use uniform and skewed routing for paired-tile tests in NVFP4 and MXFP8. Keep the bundled seven baseline through end-to-end validation before revisiting Intuit.
- [ ] **Retest trimmed four separately.** The original screen caught ten live eager recovery calls on diagnostic replay. The local startup and graph-capture fixes passed CPU tests only. Rebuild and verify both sites, package and plans before fresh GPU admission. Require full-width startup proof and live paired draft graph replay. Both four-proposal paths are parked for a later higher-concurrency study.

### Original scope

**Optimise the shared Mini backend with bundled DSpark first.** Use the [overnight instructions](prompts/mi210-overnight-dspark.md) and `--graph-only --fast-screen --validate-best` on one separately authorised MI210. Keep the draft weights fixed. Screen the standard seven proposals, trimming seven to four before verification, and directly producing four. Use the [width measurements](MINI-EXTENSIONS.md#1-compare-four-proposals-with-seven), kernel profiles and actual expert routing to decide where to optimise. Defer Intuit until the shared implementation is stable. No second draft is required or allowed in this queue.

**GPU scope is Inkling 2 Mini only.** Exclude Inkling 2 Small, Ergo (including Tiny Ergo) and Mistral (including Large 4) from all device jobs, including shared component probes, profiling, retries and spare-time work. Keep their [numerical reviews](SMALL-ERGO-REVIEW.md), [packed experts](PACKED-EXPERTS.md) and [Mistral checks](MISTRAL-LARGE-4.md) on desktop CPU only. Leave DFlash2, 1M context, other engines and multi-GPU work paused. No default changes.

### First eight hours

**Target a provisional selection at T+1h45 and full finalist measurements at T+5h45.** All times are elapsed from the authorised start. Prepare and test offline first. The [last successful timings](runs/wiline-mi210-20261214T200755Z-native/REPORT.md) give 39m41s for the first nine checks, 68m49s for the remaining nine, 128m49s for four application comparisons and 15m20s for two profiles. The estimates scale four-start application jobs to five starts. Allow about ten minutes per untimed routing engine and eight per projection shape until measured.

| Elapsed | Budget | Work on the same verified Mini build |
|---|---:|---|
| 00:00–00:25 | 25 min | Check limits and shutdown, boot, stage private inputs and verify Mini and the bundled draft. |
| 00:25–01:05 | 40 min | Jobs 1–9. Runtime, registration, reasoning, witness, GPU, architecture, graph trace and check, graph model suite. |
| 01:05–01:45 | 40 min | Job 10. One client, three repeats, all 12 prompts. Ordinary → seven → trimmed four → direct four → seven. |
| 01:45–02:55 | 70 min | Jobs 11–19. Eager and unsplit traces and checks, chunking, eager model suite, then bundled smoke → eager → graph. All 18 fixed checks must pass. |
| 02:55–04:15 | 80 min | Jobs 20–21. Fresh paired finalist measurements, three repeats at one then two clients. |
| 04:15–05:45 | 90 min | Jobs 22–23. Fresh five-repeat confirmation at one then two clients. |
| 05:45–05:53 | 8 min | Job 24. Profile bundled DSpark on the fixed graph workload. |
| 05:53–06:13 | 20 min | Jobs 25–26. Capture untimed verifier routing with seven proposals at one then two clients. Check all 48 visits. |
| 06:13–06:21 | 8 min | Job 27. Profile ordinary Mini separately for comparison. |
| 06:21–06:45 | Up to 24 min | Jobs 28–32 as time permits. Test projection reuse versus rotation at 8, 5, 16, 10 and 1 rows. Expect the 8-row job at forecast speed. Stop early when no more jobs fit. |
| 06:45–08:00 | 75 min | No new work. Verify exports, request normal stop by 07:30, independent fallback by 07:40, confirm stopped and reconcile usage. |

**Deadline rule.** Each job needs its entire timeout plus 90 seconds strictly before T+6h45. Start the last five-repeat comparison **before T+5h43m30s**. It has a 60-minute timeout and is expected to start at T+5h00. A profile or routing job must start before T+6h23m30s and a projection job before T+6h28m30s. Report every refusal. Never shorten a required comparison. A smaller independent diagnostic can still run if its prerequisites pass.

The [CPU schedule simulation](runs/mini-screen-1215/backend/schedule.json) held setup at 25 minutes and varied all job durations together. At forecast speed **28 of 32 jobs** fit, including both captures, both profiles and one projection test. At 10% faster all 32 fit. At 15% slower just the 23 required jobs fit. At 16% slower the final comparison is refused. Real startup costs, failures, exports and evidence limits can change these estimates.

### Remaining time by experiment

The [bundled plan](runs/mini-screen-1215/backend/overnight.json) has 23 required jobs and nine optional diagnostics. Screening uses five application starts. With the four fresh comparisons that makes **25 starts**, or **21** if seven wins. The separate full width sweep would use 28 across four conditions. The early screen alone stops after job 10. It cannot confirm a gain.

**When to revisit Intuit.** First establish a stable verifier width, correct greedy outputs, repeatable C1/C2 timings and a shared backend with no unresolved performance regressions. Then rebuild the [separate paired comparison](INTUIT-DSPARK.md#mi210-handoff) on that backend. Hold width, scheduling, workload, build and cache policy fixed while changing the draft weights. The existing driver supports seven proposals. If four wins, add matched four-proposal support and rehearse it first. Budget about 170 minutes for four five-start comparisons after fixed admission. Keep this outside the overnight allocation.

Keep the following work in the backlog. Budget 25 minutes for setup, 110 for fixed draft admission or 75 for ordinary admission and 75 for shutdown on a fresh session. Verify the [last private ledger](runs/wiline-mi210-20261214T200755Z-native/ledger.md) before any new spend.

| Future work | Estimated testing after admission | Dependency |
|---|---:|---|
| [Width and verifier](#width-and-verifier) | 55 min per width comparison at three repeats per client count, 55 min for routing and selection, 30 min for loaders | Revisit close results, C2-sensitive candidates or regressions. Use matching unfused controls. |
| [Fusion A](#overnight-mini-decode-tests) | 225 min | Reviewed independent scores, then both ordinary suites, probes, profiles, fixed and application comparisons on the combined build. |
| [Ordinary Mini and context](#ordinary-mini-and-context) | 235 min | Scheduler 25, capped prompts 25, prefill screen 20, BF16 targets 90, short convolution checks 25 and long pair 50. |

### Conditional work beyond those windows

The following are **additional device minutes** with matching prerequisites already in hand. For another session add setup, fresh admission and shutdown as above. Do not budget every variant as a winner.

| Follow-up | Extra time | When to proceed |
|---|---:|---|
| Reproduce ordinary vs bundled DSpark and both profiles | 145 min | Only for a regression, changed baseline or a requested repeat. Use the intact [24-job plan](prompts/dspark-handoff.md#offline-queue-preparation) in its own window. |
| Profile the original and Intuit drafts side by side | 20–40 min | Defer until the backend is stable. First rehearse a separate capture that validates each draft hash. The current fixed DSpark profiler checks only the bundled draft. |
| Confirm width or a verifier winner | 110–140 min for width, 55–75 min per verifier variant at three repeats, 65–85 at five | Both client counts. Start with separate expert and linear changes. Allow another comparison per combination that survives. |
| A+B vs A, or standalone B vs control | 210–255 min each | A+B requires passing A receipts. Allow another ~105 min for fresh A gates if needed. A five-repeat confirmation with valid same-session gates costs another 125–155 min. |
| Adaptive width, then optional branching | 30–60 min observation + 60–90 per policy | Requires new instrumentation and device support. First establish that shorter graphs save time. |
| Full paired prefill | 135–195 min | After the component screen and calibrated scores. Include two ordinary gate suites, profiles and four starts. |
| [Fused INT8 KV](#fused-int8-kv-cache) | 100–160 min at 4K + 120–200 at 256K | Separate control pair. Include accuracy, store/read profiles, eviction, cold and warm fixed scores, reversed starts and capacity. Split if needed. |
| [4K speculative cache](prompts/dspark-handoff.md#isolated-cache-probe), attention and traffic | 25–45 min cache + 20–40 attention + 45–90 mixed traffic | Separate diagnostics after serial parity. Keep 4/16 clients eager-only and deferred until capacity and overlap are proved. |
| [Final qualification](REVIEW-RUNBOOK.md#profile-decision) | 2–4 h per shortlisted pair beyond admission | Repeat independent accuracy, isolation, both launch orders, application checks, Q4 and fixed timings on the actual proposed build. Include manual review separately. |

Avoid speculative follow-ups until the first comparison identifies a useful next test. The eight-hour plan covers draft and width selection, a single full finalist matrix and as many independent diagnostics as fit. It leaves score-dependent changes, alternative builds, longer contexts and release qualification for later.

### Previous measurements

Bundled DSpark achieved [1.60× and 1.50× paired end-to-end speedups](README.md#application-prompts) at one and two clients. All 384 request pairs matched on output IDs and stops. Four prompts reached their caps. On the two fixed prompts, [Fusion A](MINI-FUSION.md#combined-dspark-diagnostic) improved DSpark decode by 4.43% against a fresh control. Its application effect is still unknown.

The 24 jobs passed across two runs based on `16eb9e8`. In the first two-client job, a server log grew after hashing. The [driver](scripts/dspark_pair.py) now waits for inherited writers to close. The retry rechecked 19 prerequisites and completed the three affected jobs. The reported timings exclude the failed attempt. Separate profiles recorded 127 ordinary target replays versus 24 target and 23 live draft replays with DSpark for the same 127 tokens after the first.

### Desktop work completed

The 15 December [bundled handoff](runs/mini-screen-1215/README.md) passed **1,147 checkout CPU tests and three subtests, plus 192 draft CPU tests**. The verified extraction independently passed 1,108 CPU tests and three subtests. Both staged sites passed static compatibility checks against 3,745 pinned vLLM files. See the [offline checks](runs/mini-screen-1215/backend/checks.json).

- The [real-weight width replay](runs/mini-screen-1215/width.json) matched both CPU references on 73 overlapping windows from ten development trajectories. The first four guesses differed in nine windows. Trimmed four matched 232 leading tokens in total and direct four matched 231. This does not predict device latency.
- The [longer CPU study](MINI-CPU-STUDY.md) compared 874 offsets on those ten development prompts, checked adaptive selection and isolated a split-dependent greedy change. It also rehearsed both 256K cache layouts and generated local calibration data. Independent review and device timing remain open.
- The [projection rehearsal](runs/mini-screen-1215/rotation.json) exercised 55 shape pairs, 1,620 variants and 3,119,760 mock calls. The [extensions report](runs/mini-extensions-1215/RESULTS.md) covers earlier interpreter, compilation and convolution checks.
- The [Linux rehearsal](runs/mini-screen-1215/backend/full/simulation.json) exercised the 32-job plan with a Docker argument recorder, synthetic engines, two route captures and private exports. [All three winner branches](runs/mini-screen-1215/backend/branches.json) preserved 384 paired requests. The [supervisor simulation](runs/mini-screen-1215/backend/control.log) rejected 17 invalid shutdown records, duplicate launches, tampering and insufficient time. These are offline checks only.

An earlier extracted Mini package passed 895 CPU tests and three subtests. Its inventory excludes 27 DFlash tests. Both plugin profiles passed compatibility checks against 3,745 pinned vLLM files. Rebuilding from the earlier source distribution reproduced both wheel and site hashes offline.

- [Small DSpark](SMALL-DSPARK.md#numerical-investigation) and [Ergo DSpark](ERGO-DSPARK.md#numerical-investigation) used verified drafts with synthetic target inputs. The original Small TP8 path missed three of 42 proposals. Ordered reductions, explicit attention and a joint recurrent projection recovered exact CPU traces. Compensated Ergo attention matched the independent rounded FP64 reference on both fixtures, including the one where the original implementations disagreed on nine proposals. Neither probe measures target acceptance.
- [Small fusion](SMALL-FUSION.md) passed 96 simulated rank cases. The [Tiny Ergo CPU investigation](ERGO-CPU.md) reproduced the historical error summaries and eliminated all 120 predicted MLP differences in its corrected replay. The [Triton interpreter](ERGO-EXACT.md) matched all 676,096 BF16 words on 139 selected rows. The 16 new gfx90a code objects compiled twice with identical hashes. The earlier experiments produced 74 offline objects including controls and launch variants.

- The [24-job queue](prompts/dspark-handoff.md#offline-queue-preparation) keeps all 18 fixed checks including eager, runs four graph-only workload jobs and captures two independent graph profiles. The Linux rehearsal used all 12 locked inputs, a Docker argument recorder and synthetic engines. All 288 paired batches across 16 starts passed, including 384 per-request comparisons. All four workload exports and both profile exports verified. The supervisor rehearsal rejected changed evidence, synthetic device admission, missing protection and insufficient time.
- The original 28-job plan also passed a separate offline rehearsal. Its workload comparisons still require matching eager evidence. The shorter plan checks ordinary versus DSpark graph outputs and stops across repeats and client counts. It cannot detect a graph error shared by both methods. Reserve realistic eager comparisons for investigating discrepancies.
- Both wheels were rebuilt offline from the [local plugin](plugin/cdna2_inkling) and [Mini parity attention](plugin/profiles/mini_parity/ops/attention.py). The 22 backend modules in each matched their previous source digests after normalising line endings. Both wheels and the extracted package carry the [backend notice](licenses/NOTICE.txt) and [Apache licence](licenses/LICENSE-2.0.txt). Keep the private token file and run evidence outside Git.
- The [native verifier](scripts/dspark_native_proof.py) matches scheduler submissions and returns, worker execution, streamed token slices, stops and counters. The [rehearsal](DSPARK-DESKTOP.md#native-workload-rehearsal) used all 12 locked inputs, with three and five repeats at concurrency 1/2 in eager and graph and 4/16 in eager. Outputs, device events and timings were synthetic. All 16 injected failures prevented a paired result.
- The [response comparison](prompts/parallel-cpu/results/A-responses.md) matched 54 requests across two builds. With `reserve64`, all 54 completed without calls. Only 3/18 disabled-tool answers contained the expected symbol, compared with 18/18 exact direct answers. Raising the limit from 192 to 512 changed no disabled-tool outputs. Review visible answers privately against the blinded rubric before changing policy.
- The [experimental prefill guard](prompts/parallel-cpu/results/E-prefill.md) now checks every attention entry. Contradictory 512/511 metadata selects the grouped fallback in both orders. The kernel still needs a device test.

### Before the next authorised MI210 session

- [ ] **Desktop first.** Allow 30–60 minutes outside paid time for CPU regressions, archive and site verification, input checks, replay of the selected plan, and watchdog and export rehearsal. Allow another 30–60 minutes offline after shutdown for analysis. Count any preparation after the execution request against its deadline. Record exact hashes, including the uncommitted sources in any rebuilt package.
- [ ] **Check the [independent reference](prompts/parallel-cpu/results/B-reference.md).** No reviewed bundle was found at the documented local paths on 15 December. The four prompts need 19 full-vocabulary teacher rows, exact continuations, a separate greedy trace and authenticated producer, reviewer, calibration and score hashes. This blocks full fusion and paired prefill trials and release qualification. The fixed Mini and draft diagnostics can proceed on their own gates.
- [ ] **Choose one control before starting.** Use the [grouped decode package](prompts/mi210-prefetch.md#sealed-package) and the exact selected plan. The earlier width screen, separate fusion studies and KV experiments have their own controls. Never mix sites, stale proofs or synthetic results.
- [ ] **Protect the session.** Follow the [run instructions](prompts/mi210-overnight-dspark.md#control-the-one-paid-session) for fresh authorisation, shutdown, deadlines and byte limits. Use one serial GPU job at a time. Each add-on needs its own supervised deadline and cleanup. Dry plans do not provide these.

### Parked width study · historical device order

For the next session use the [grouped expert queue](prompts/mi210-prefetch.md). The earlier procedure below records how the original one-client screen worked. A future higher-concurrency comparison needs a fresh plan.

1. **Screen only after the nine prerequisites.** Use the [same flags throughout](prompts/mi210-overnight-dspark.md#fast-screen-and-full-validation). Keep `reserve64` exclusive to the three ordinary validation jobs. Keep speculative prefix caching and fusion off. Require greedy parity and native evidence on all 12 cases. Rank by the smaller of the two median paired latency speedups against the bracketing bundled controls on the ten development prompts. Keep bundled seven unless a candidate beats both. C1 screening can miss a C2-only win.
2. **Complete the original admission.** Require five original responses, both 14/14 model suites, all ordinary gates and `proof-v2` smoke → eager → graph on this build. A diagnostic cannot clear a failed gate.
3. **Validate the selected configuration from scratch.** For a challenger run ordinary for correctness, then seven → winner → winner → seven. If seven wins run ordinary → seven → seven → ordinary. Exclude the screen from the 288 paired batches and 384 paired requests. Separate C1 from C2 and three from five repeats. Report any reversal. No automatic default change.
4. **Identify shared costs.** Profile bundled seven first. Capture expert load distributions against the matching three-repeat outputs. Exclude prefill, partial, retired and padded work from route weights. Compare ordinary and speculative kernel time per emitted token. Budget 768 MiB of evidence headroom per profile. Check individual projection results for admitted shapes. Use `screen-report` on the verified final ZIP.

For every application comparison check warmups, exact greedy IDs and stops, live worker and scheduler evidence, ownership, rollback, recovery, actual graph sizes, overlap, usage and acceptance by position. Reject preemption, restarts and silent fallback. Report completed and capped tasks separately, tokens emitted per verification, latency per round, first token, total latency, decode, aggregate throughput, peak HBM, sample counts, paired ratios and 95% intervals by launch order. State the ratio direction. Keep traces out of timing. Graph agreement alone cannot rule out a shared graph error.

### Width and verifier

- [ ] **Parked for higher concurrency.** The [four-versus-seven experiment](MINI-EXTENSIONS.md#1-compare-four-proposals-with-seven) ranked seven slightly ahead at one client. A later study should compare both widths directly at the target concurrency and record graph padding, acceptance, throughput and request latency.
- [ ] [**Real routing and components**](prompts/mi210-prefetch.md#grouped-decode-measurements). Reuse the existing CPU-verified implementations. Reconstruct the selection from jobs 20–22 and keep linear launch tuning separate from the expert timing pairs.
- [ ] [**Projection weight reuse**](MINI-EXTENSIONS.md#2-compare-fixed-and-rotating-projection-weights). Finish any shapes left from the first window in fresh directories. Compare repeated and rotating matrices at 8, 16 and 1 rows in the full queue. Leave 5 and 10 for the parked width study. Require equal changed and restored outputs. Record ranking changes and collect cache, bandwidth, occupancy, MFMA and VALU counters separately where available.
- [ ] [**Later combined study**](MINI-VERIFIER.md#application-comparisons). Keep the combined matrix separate from the next expert-only queue. Run only emitted candidates. Compare expert and linear separately before both. A-based variants need a reviewed A, then fresh A controls. Check the best combination against the original too. Budget eight starts per comparison, confirm survivors with five repeats. Retain the control if none qualify.

### Ordinary Mini and context

- [ ] **Completion.** Retest `discount`, `edit`, `lake` and `sql` separately with larger caps. Keep the locked benchmark unchanged. Review [held-out answers](prompts/parallel-cpu/results/A-responses.md#replay-and-review), short budgets and reopened thinking. Distinguish natural stops, visible correctness and no-call compliance.
- [ ] **Scheduler and prefill.** Repeat the [scan](prompts/parallel-cpu/results/D-scheduler.md) at 1K/8K in order 512 → 4,096 → 2,048 → 8,192. Record effective settings and start IDs. Recheck applications and fixed decode before adoption. Independently [screen prefill](MINI-PREFILL.md#next-authorised-device-session-only) at 512 and the 256-row tail including planner costs and the BF16 linear control. Require 511/512/513 guard checks, changed-input replay, both launch orders and the existing 1,024/3,840 TTFT thresholds.
- [ ] **256K BF16 first.** Prepare bounded live score capture for the [fixed-target plan](prompts/parallel-cpu/results/G-context.md). Both historical builds retrieved all four codes but differed on all 18 streams. Start with one common target cold and reused. Then compare all seven steps on both sites, three cold resets per site, identical forced prefixes and first divergence. Use one conversation, a tested budget above 512, retention 16,384 and actual hit counts. Use [per-site profiles](MINI-CPU-STUDY.md#256k-cache-checks) for 32- or 64-token alignment and verify the live layout.
- [ ] **Smaller BF16 convolution state.** Use the [isolated dense vs tail pair](MINI-EXTENSIONS.md#3-check-smaller-bf16-convolution-caches) at 4K eager then graph before 256K. Check the six allocation records, changed and restored prompts, hit boundaries, eviction, reset, IDs, 14 timed streams and four lookups. Separate cold time, warm TTFT, decode rate and usable capacity from peak HBM. Keep speculation and INT8 off.
- [ ] **After serial correctness.** Run the [4K speculative cache probe](prompts/dspark-handoff.md#isolated-cache-probe) in isolation and check draft state before scaling. [Profile attention and mixed traffic](REVIEW-RUNBOOK.md#traffic-and-profiling) separately. Treat 512K as a later capacity question after validated 256K savings. Keep MI250 transport, TP2 and inter-die expert placement for a separate hardware plan.

[Earlier findings](REVIEW.md) · [Commands](REVIEW-RUNBOOK.md) · [Acceptance rules](TESTING.md#test-levels) · [Original plan](README.md#phase-a--finish-before-renting)

### Fused INT8 KV cache

Use the [isolated wheel pair and CPU results](MINI-KV.md) on one authorised MI210. Keep speculation off, use one conversation and leave the serving default at BF16.

- [ ] **4K correctness first.** Verify both installed sites and worker records, actual dispatch and page shapes. Check all eight full visits, 40 BF16 sliding visits and 48 BF16 convolution states. Compare stored bytes and scales to the reference and attention to explicit dequantisation. Exercise masked slots, page boundaries, reused slots, sliced prefill and changed-input graph replay after eager. Check guard regions and changed batch order in the component test.
- [ ] **4K quality and cost.** At budget 512 with prefix caching off, run the existing accuracy suite, forced scores, greedy IDs and stops. Profile fused store and attention separately, including register spills, occupancy and 4/8 warps at query tiles 4/16 against matched BF16. Time the ordinary 1,024/128 case without tracing.
- [ ] **256K after 4K passes.** Use the same tested budget above 512 and retention 16,384 on both sites. Measure allocation and live capacity. Verify 262,144 history hits for changed 512-token branches. On an exact repeat of the 262,656-token prompt expect 262,624 hits for BF16 and 262,592 for INT8. Test eviction, reuse and reset. Check identical forced prefixes cold and warm, retrieval and the first greedy divergence.
- [ ] **Paired report.** Follow the [Mini precision rules](TESTING.md#mini-kv-precision) in both launch orders. Report cold prefill, warm time to first token, 256-token decode, peak HBM and usable capacity separately. Stop on silent fallback, corruption or failed quality gates. Keep 1M deferred.

### Separate fusion trials and loader references

The next queue already schedules the two standalone loader tests below as jobs 25–26. Do not repeat them as separate jobs. Fusion stays outside the grouped expert comparison.

Use the [combined checksums and archive pair](runs/strata-ready/START.md) with the local [MI210 commands](runs/mini-decode-cpu-1215/MI210.md) for a later session. Require fresh admission on that build. Prioritise the shared bundled DSpark path before comparing draft checkpoints. If calibrated scores or A receipts are absent, skip the affected trials and use eligible component screens.

- [ ] **1. DSpark + A versus fresh DSpark.** Require all 18 raw `proof-v2` prerequisites on the packaged control and authenticated reference scores for `ordinary_gates A`. Follow the 19-job `trial A` plan and `review_trial A 3`. Check real-weight arithmetic, component timings and separate profiles before timing all 12 prompts at one then two clients, then ten fixed 1,024/128 pairs.
- [ ] **2. DSpark + A+B versus fresh DSpark + A.** If A survives review, retain its gate receipts, run `ordinary_gates AB` and repeat the same matrix with `trial AB` and `review_trial AB 3`. Verify 48 ordered sums per target step. Reserve five-repeat confirmation for a surviving candidate if time permits.
- [ ] **3. `packed16` components.** Run `scripts/mini-loader-hardware.sh` on the control build with `packed16 packed16`. Check FP16 unpacking, denormals, actual dispatch and all 2,304 BF16 output columns before timing W13 and W2 separately. Require 28 bit checks and 28 timing cases covering aligned NVFP4 at 64/128 routed rows and 8-row and MXFP8 controls. Keep these results separate from the verifier's packed kernels.
- [ ] **4. `exact16` reserve.** If time permits, repeat the component matrix with `exact16 exact16` in a fresh directory. Keep both loader experiments out of fusion trials. Exclude the singleton padding shortcut because it changed BF16 outputs.

For both fusion comparisons keep seven proposals and prefix caching off. Use three repeats with fresh baseline → candidate → candidate → baseline starts. Require 72 paired batches at one client and 36 at two. Stop the affected comparison on any arithmetic, output ID, stop, recovery, acceptance or replay mismatch, missing pairs or silent fallback. Report paired total latency, throughput, TTFT, fixed decode, 95% intervals and peak HBM. Keep profiles out of timings. The [existing qualification rules](REVIEW-RUNBOOK.md#profile-decision) still apply.

### Adaptive verification

The one- and two-client runs produced the same counts. To reproduce the table, use the four passing [application archives](scripts/verifier_history.py) and sum `pairs[].counters.pos0` through `pos6` from each job's `result.json` separately for each client count. Divide by the 6,032 measured verification steps per client count. Acceptance is counted before EOS and length trimming.

| Draft position | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Accepted | 3,824 | 2,752 | 2,016 | 1,296 | 848 | 592 | 368 |
| Share of steps | 63.4% | 45.6% | 33.4% | 21.5% | 14.1% | 9.8% | 6.1% |

The first four positions account for 9,888 of 11,696 accepted proposals (84.5%). Shorter verification changes later steps and may require more target calls. The counts alone cannot predict a speedup.

- [ ] **Calibrate the [offline selector](MINI-CPU-STUDY.md#adaptive-selection).** Measure [trimmed-four cost](#width-and-verifier), direct-four cost and confidence overhead before choosing a threshold. Keep the draft block at eight rows (anchor plus seven). The [Mini validator](cdna2/dspark.py) and pinned vLLM 0.35.0 speculator reject `enable_adaptive_verification`. A device trial needs a separate confidence probe and variable-width verifier. Keep the two held-out prompts out of threshold selection. Hold the CPU call split fixed when comparing trajectories.
- [ ] **Measure on MI210.** First observe confidence versus accepted prefix length under the fixed policy, by workload and client count. Separately time one, two, four and seven proposals plus the anchor, including graph padding and draft overhead. Record actual graph sizes and emitted tokens per step. Keep instrumented requests out of timing.
- [ ] **Compare only if promising.** Test the opt-in policy against fresh fixed-seven controls on all 12 prompts at one and two clients in both launch orders. Check graph replay, rollback, mixed and retired slots, exact greedy IDs and stops. Compare paired end-to-end latency, first-token time, throughput and peak HBM. A higher acceptance percentage alone does not qualify.
- [ ] **Branching is conditional.** Try four-or-seven before arbitrary widths. Consider selective 5+2 only for the original draft if a tested tree mask, KV handling and rollback fit the [CPU cost model](DSPARK-POLICY.md#2-branching-at-the-first-proposal). Intuit's linear chain took fewer CPU rounds than 5+2. No tree mode is ready for this overnight queue.

## Release blockers

| Priority and outcome | Dependency and input | Evidence | Next check and completion |
|---|---|---|---|
| P0 · A4 P06 independent accuracy | Publisher-calibrated producer, Mini | Historical NLL deltas +0.01189 and +0.08512. New CPU head controls still disagree in score | [Authenticate the reference](REVIEW-RUNBOOK.md#independent-reference) and pass Q0–Q3 including both exact prefixes, held-out targets and all greedy IDs |
| P0 · A5 P01 short scores | A2–A4, one MI210 | Parity matched all 16 winners with max gap 0.00000775 in eager, graph and unsplit | Keep the [same check](REVIEW-RUNBOOK.md#mini-correctness) for any release candidate. The measured build has separate results |
| P0 · A5 P05 recall and completion | Same prompts, trusted control, MI210 | All five originals and both 14/14 model suites passed with opt-in `reserve64`. Default policy passed 11/14 per mode | Retain the [original controls](REVIEW-RUNBOOK.md#mini-correctness). Check short caps and reopened reasoning blocks before a policy decision |
| P0 · Mini 256K production context | Ordinary TP1, prefix caching, long-context launcher | Both [BF16 builds](prompts/mi210-diagnostics.md#bounded-prefill) reused 262,144 tokens. Output IDs differed across builds | Check [fixed targets](TESTING.md#mini-kv-precision), realistic history boundaries, repeated timings and memory on the selected build |
| P0 · A3–A5 P02–04 isolation | Eager scheduler and architecture tests, MI210 | Mini parity passed short isolation and the revised architecture suite | [Check slots and live kernels](REVIEW-RUNBOOK.md#mini-correctness) across fresh starts. Require stable fixed targets and Q4 |
| P0 · A2–A3 installed runtime | P09, staged Linux image | The fixed run passed 226 runtime, 10 witness, 17 GPU and 367 architecture tests. Both rebuilt profiles passed offline compatibility | [Verify the new sites](REVIEW-RUNBOOK.md#host-preflight) on the pinned runtime and repeat the device gates without skips |
| P0 · A6–A8 P14 profile decision | All accuracy gates, matched MI210 evidence | Historical E 37.66 tokens/s, provisional. Simulation cannot qualify | [Review A/E](REVIEW-RUNBOOK.md#profile-decision) with two starts, 10 pairs, at least 5% gain, lower CI above parity and TTFT/HBM within 5% |
| P0 · P08 redistribution | Owner and source notices | Local archive audit found no project grant | [Resolve terms](PROVENANCE.md#owner-decision-and-proposed-patch). Confirm scope and inspect rebuilt archives before any distribution |

## Diagnostic experiments

| Priority and outcome | Dependency and input | Evidence | Next check and completion |
|---|---|---|---|
| P1 · P11 DSpark | Ordinary Mini gates, MTP, MI210 | Fixed eager and graph accepted 1,065/1,505 per mode. Application runs accepted 11,696/42,224 per client count | Follow the [admission order](prompts/dspark-handoff.md#admission-and-order). Check the four capped responses with higher limits in a separate study |
| P1 · P12 concurrency | Correctness, MI210 | Graph decode passed at one and two clients. Capture covers up to two DSpark requests | [Measure overlap](REVIEW-RUNBOOK.md#traffic-and-profiling) again on candidate builds. Keep 4/16 eager separate. Reject restarts, preemptions and missing replay |
| P1 · P13 mixed service | P12 capacity and telemetry | Replay rejects starvation and restart | [Stagger requests](REVIEW-RUNBOOK.md#traffic-and-profiling). Confirm overlap, parity and zero interruptions with memory evidence |
| P1 · P15 grouped experts | P01–04, MI210 | [Ordinary graph decode](MINI-FUSION.md#combined-dspark-diagnostic) gained 7.38% with A and 2.91% with B on fixed prompts | Run the [overnight comparisons](#overnight-mini-decode-tests) of A against control and A+B against A. Screen both loaders independently |
| P1 · P15 Mini verifier | TP1 DSpark, MI210 | [CPU verifier study](MINI-VERIFIER.md) compiled 304 gfx90a objects without spills, matched 294,912 BF16 words and rehearsed 384 request pairs | Run routes, components, selection and individual and combined application comparisons. Verify full-width device results, replay and application latency before changing dispatch |
| P1 · P16 prefill | Parity control and paired wheel, MI210 | [Offline checks](MINI-PREFILL.md) found weight reuse and increased register use | Check 511/512/513 boundaries and require at least 5% paired TTFT gain at 1,024 and 3,840 with no median decode loss |
| P1 · P17 attention | P01, P03, E and counters | Historical 6.25% summed time. Traffic bottleneck unproven | [Verify references](REVIEW-RUNBOOK.md#traffic-and-profiling) then measure page costs and end-to-end headroom before tuning |
| P1 · Mini KV storage | Ordinary Mini with separate per-token, per-head K and V scales | [Fused writer, reader and layout](MINI-KV.md) passed CPU component checks. The isolated candidate halves full-page count at 256K. Default serving remains BF16 | Run the [4K and 256K device checklist](#fused-int8-kv-cache). Keep [1M](REVIEW-RUNBOOK.md#mini-kv-capacity) deferred |
| P20 Ergo components · CPU only | Device work deferred | [CPU controls](ERGO-CPU.md) implicate shared-up accumulation and routed RMS rounding | Retain [ordered kernels](ERGO-EXACT.md) and [draft attention](ERGO-DSPARK.md) evidence offline. Exclude all Ergo kernels and fixtures from the overnight GPU run |
| P1 · P21 tool contract | Installed parser and Mini | Four choices passed with the opt-in reserve. Held-out replies made zero calls, with 15 symbol omissions | Use the [blinded review rubric](prompts/parallel-cpu/results/A-responses.md#replay-and-review). Keep answer quality separate from call compliance |

## Optional scope

| Priority and outcome | Dependency and input | Evidence | Next check and completion |
|---|---|---|---|
| P2 · P07 stock TP2 | Two verified dies | Old PCIe IPC failure. No 10.1 reproduction | [Verify transport](REVIEW-RUNBOOK.md#two-dies-and-mi250), both rank sums and actual startup. P22 fusion closed for non-adjacency |
| P2 · P18 MI250 | P07, package inventory | Synthetic same-card fixtures only | [Compare two replicas with TP2](REVIEW-RUNBOOK.md#two-dies-and-mi250) on the same dies with parity, capacity and aggregate results |
| P2 · P19 Small TP8 · CPU only | Device work deferred | [Draft-aware sizing](SMALL-DSPARK.md) leaves 8.71 GiB per die within a 92% budget for four total users at synchronous 512, before runtime costs | Keep [rank and collective validation](REVIEW-RUNBOOK.md#small-and-ergo) for a separate hardware request. No Small probes overnight |
| Mistral Large 4 · CPU only | Device work deferred | [Model review](MISTRAL-LARGE-4-REVIEW.md) and [component checks](MISTRAL-LARGE-4.md) | Keep calibration and ModelOpt regression work offline. Exclude all Mistral launches |
| P2 · A6 dense and legacy options | Supported operation, explicit scope and rights | Earlier single-row and packed variants include negative results. No grouped Petit claim | [Use the ranked queue](README.md#candidate-queue-to-prepare-in-a6). Require matched parity and fallback before adoption. |
