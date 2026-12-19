# Open work

See the [16 December CPU audit and ranked optimisation list](CPU-AUDIT.md) for completed experiments, work preserved outside Git and the remaining device checks.

Use the [project decision audit prompt](prompts/project-decision-audit.md) before replacing a test plan. Carry forward unresolved priorities or record why they were deferred and when to revisit them.

## Current decision · 19 December 2026

**The retained MI210 is stopped.** The [overnight study](runs/overnight1218/REPORT.md) passed Mini BF16 greedy at 256K, the Small and Ergo components, and Nano components and sparse cache. The full Nano target loaded and ran, then failed the first parity pass. No further boot is authorised. Keep serving defaults unchanged.

1. **Nano first.** The [matched-runtime CPU rehearsal](runs/nano-cpu19/REPORT.md) passed 40/40 frozen token and score checks, including JSON 8 and maths 4. Maximum gap 0.05748. Use `runs/nano-cpu19/guest` as the serial trace control and retain the original frozen reference and 0.10 bound. GPU parity remains open. Follow the [revised GPU plan](prompts/mi210-recheck.md) and [unchanged release](runs/nano19/release/SHA256SUMS). Test native MTP depth 1 only after clean serial checks. Keep depths 2 and 3 conditional on real rollback, acceptance and speed. DSpark stays on Mini.
2. **Mini.** Run the fixed-page reader comparison before another long reader benchmark. Recheck the probabilistic sampler with the one-start screen. Compare fresh BF16 and combined D100 profiles with ordered C4 admission and identical per-request work before any further timings. The [greedy study](runs/overnight1218/mini.checked.json) remains qualified. Investigate the separate dispatch gaps around the 768-token prefill boundary.
3. **Budget.** The provider confirmed Stop at 04:22:37 UTC. Charge 319 minutes to the previous 578-minute estimate, leaving about 259 project minutes pending billing. The one-boot 12-hour approval is spent.

### Experiment register from 18 December, updated with device results

**Prioritise concurrent decode for four readers sharing 256K, with one reader as the control.** Run the [matched reader study](MINI-READERS.md) before [fresh prefill](MINI-CHUNKS.md), which retains its 3,000 input tokens/s target at 1K–4K and 5,000 stretch. Keep serving defaults, the packed BF16 experimental baseline and the mixed-KV hold. Older queues below are historical. No boot is authorised.

- [x] **R1 · CPU.** Verify C1 and C4 baselines. Prepare matched changed turns, grouped and immediate refill, isolated attention and wide expert builds, bounded profiles and a private package. The earlier 256K diagnostic measured 40.61 → 16.47 decode tokens/s per reader on different suffixes. No two-user benchmark is queued.
- [x] **R2 · First device start.** [Control](runs/overnight1218/r0.checked.json) passed. Median decode fell from 41.18 to 17.16 tok/s per reader as concurrency rose from one to four. Aggregate rose from 37.49 to 58.73 tok/s.
- [ ] **R3 · One candidate at a time.** For costly full attention with spills, screen [`kq16` and `kq32`](MINI-READERS.md#reader-instruction-and-spill-comparison) on the pinned runtime. The offline counts fell from 64 to 32 and 24 MFMA instructions. Compare the strongest passing candidate against the matched C1/C4 control. Retain `mfma16`, `q8` and adjacent launches as separate diagnostics, skipped clears for fill cost and D15 wide for packed expert cost. Stop on mismatched dispatch, parity or performance. Reverse a promising pair before clean confirmation. See the [screen and time reserve](MINI-READERS.md#smallest-useful-paid-experiment).
- [ ] **F8 · Mini attention.** If prefill profiling points to the reader, compare [`flat`, `mfma16` and `kq`](AMD-ATTENTION.md#mini-reader-device-comparison) with projection tuning off. Check the 4/5 and 8/9 query boundaries, mixed and uniform 512-token batches, local and full layers, and changed-input graph replay.

- [x] Audit the local history, verify the latest closeout, reconcile both launch orders and all 15 long lookups. The [decision register](runs/decision-audit-20261218T183609Z/decisions.md) and [coverage](runs/decision-audit-20261218T183609Z/coverage.md) are private. [Repeat the compact analysis](scripts/mi210/review_compact.py) offline.
- [x] Prepare **S and T** for F1–F5. Four isolated width choices, three matched prompt families, original 3,840 gate, separate target profiles and per-chunk receipts. **F6** three- and four-tile CPU and compiler trials are complete. Keep them out of S until real route histograms warrant device testing.
- [x] **S/T** completed both orders and two separate profiles. The combined change cut time to first token by 17.4% at 1,024 and 14–15% at 3,840 tokens. Short boundary regressions block promotion. [Results](runs/overnight1218/REPORT.md#fresh-prefill-and-chunk-attribution).
- [x] **D100 · CPU preparation.** Built and rehearsed the [bundled DSpark decode study](MINI-100.md) for one MI210. The packed baseline measured 77.93 decode tokens/s on one client. Candidate GPU speeds are unknown.
- [ ] **D100 · GPU comparison.** All five profiles ran. [Combined](runs/overnight1218/decode-diagnostics.json) took 71 verification steps against 72 for the other four despite equal greedy output. Diagnose the acceptance change on the third four-client request before restarting selection. The [two-finalist timing plan](MINI-100.md#gpu-test-order-and-budget) and 100 tok/s milestone remain open.
- [x] Prepare **L/R** for L2–L6. Retain both boundary repairs. Rehearse one synthetic long run and test trace and clock rejection on CPU.
- [ ] **L/R** capture early, middle and late cold chunks and unprofiled changed branches. Require full hits. **Q** covers L1 and Q1–Q7 including independent scores, cancellation, blind answers and installed qualification. Q8 remains an owner decision before redistribution.
- [ ] **M** run the D8 balanced sampler repeat only with separate controls. **V** covers D10–D12 loader, distribution and serial cache safety. Defer D9 probabilistic long turns until M and R pass. Keep K1–K4 deferred until other development is complete.
- [ ] **W** revisit W3/W4 and D14 after longer steady C4 controls are ready. D15 wide dispatch and D2/D3 width experiments depend on stable concurrency. Graph startup memory G1 does not qualify G2/G3 traffic.
- [ ] After S, compare E5 packed plus ahead128 directly with packing. E6/E7 need a latency repair before more combined trials. Leave E12/E13 gated on Q. H1/H2 require physical multi-die hardware. Keep retired ModelOpt closed and the deleted Large 4 Quark study archived unless requested.
- [x] **Stage Nano.** [Verified one copy](runs/overnight1218/stage.checked.json) on the retained disk. Recheck every hash on reuse. The 72 GiB transfer allowance was specific to this session.
- [ ] **Mistral 5 Nano target parity.** [Components and cache passed](#nano-after-small-and-ergo). Repair full-model parity before measuring acceptance.

### Historical pre-run estimate through Mistral 5 Nano

| Work | Best estimate | Assumptions |
|---|---:|---|
| R2/R3 shared 256K | 50 min | Control and one selected candidate. Add 50 min if the pair earns a reverse comparison. |
| S/T fresh prefill | 100 min | Eight timing starts and two separate profiles |
| [D100](MINI-100.md#gpu-test-order-and-budget) | 165 min | Five profiles and eight timed starts across two finalists |
| Mini performance setup, reviews and shutdown | 30 min | Normal transitions, no repair or retry |
| **Mini performance subtotal** | **5 h 45 min** | Based on the [18 December run](runs/mi210-combined/REPORT.md). Additional diagnostic and serving work remains separate. |
| [Audited Mini study](MINI-STUDY.md) | 45 min | Two BF16 screens, finalist and repaired 256K path. Require a complete passing summary. |
| [Small and Ergo](prompts/mi210-components.md) | 15 min | Component checks only |
| [Nano download and verification](prompts/mi210-nano.md#download-during-mini) | 40 min | One 58.98 GiB copy near 30 MiB/s plus verification, no overlap assumed |
| [Mistral 5 Nano GPU tests](#nano-after-small-and-ergo) | 45 min | 15 min components, 5 min sparse cache, 25 min for 4K target parity. Draft depths are optional and extra. |
| Additional transitions and review | 10 min | Same retained host, prerequisites ready |
| **Through Nano target parity** | **8 h 20 min** | Planning scenario for successful runs. Add 50 min for the conditional reader repeat. |

This historical estimate preceded the independent CPU scoring stage. The [overnight run](runs/overnight1218/REPORT.md) stopped before the eight D100 timing launches and the Nano draft comparisons. It included 27 min 46 s for independent scoring. Allow the 75-minute shutdown reserve in any new budget.

## Mini priorities after the 18 December MI210 study

The [combined queue](prompts/mi210-next.md) and the additional prefill comparison are complete. See the [private session report](runs/mi210-combined/REPORT.md). Review the evidence before scheduling further hardware work. The [single-folder DSpark experiment](PROBABILISTIC-DSPARK-SERVING.md) can proceed offline in parallel. GPU sessions require separate authorisation.

### P0 · Correctness

- [x] **Reproduce the 256K prefix miss on CPU.** The [allocator replay](runs/mini-cache-prep-1218/HANDOFF.md) reproduced 245,760 hits with zero evictions. Retaining the draft tail at the shared boundary restored 262,144 hits for all ten simulated branches.
- [x] **Verify the fix on MI210.** Retain `drafttail1` for further qualification. The warm 512-token suffix and all ten 32-token branches reused the full shared history. Keep the [earlier miss](runs/wiline-mi210-20261218T122100Z-long/REPORT.md) as a regression case.
- [x] **Measure [graph memory](GRAPH-MEMORY.md).** All eight startup configurations completed. The [CPU comparison](runs/mi210-combined/graphs.json) separates capture memory from KV capacity. Eight-client service and MI250 scaling remain open.
- [x] **Benchmark both [wave64 routers](MINI-WAVE64.md).** Both serving orders passed greedy parity at one, two and four clients. Keep the incumbent. Four-client application throughput changed direction between orders. Revisit with longer refill intervals and more independent starts.
- [x] **Measure end-to-end prefill.** Both orders of the [uncached comparison](MINI-LOAD.md) passed dispatch and greedy output checks. The candidate improved 1K and 4K but missed 3,000 fresh input tokens/s. Keep it experimental.
- [ ] **Profile the 256-token tail and full chunks separately.** The 768-token case regressed. Isolate 256-only and 512-only changes, compare multiple prompts and separate profiling from timing. Measure planner, expert projections, other BF16 projections, attention and host gaps on the current build.
- [ ] **Measure early and late 4,096-token chunks of cold 256K prefill.** Check actual dispatch before porting the short-prompt optimisation. Measure queueing and first-token latency for four readers of a shared prefix separately. Preserve full hits and recheck quality and decode.

**Deferred until other development is complete.** The mixed INT8/BF16 KV failure preceded DSpark. When work resumes, isolate prefill shape, rounding, routing and cache writes. Run the paired 15-case sweep, including all 39 answer tokens. Preserve the existing accuracy thresholds and exclude failed arms from timing.

### P1 · Experimental serving and qualification

- [x] **Implement single-folder Mini support.** Check the target and bundled draft separately, retain dedicated-directory support and test the two loader patterns, integrity failures and shared paths.
- [x] **Add an isolated 4K launch option.** The [launcher](scripts/mini_dspark_serve.py) previews by default, verifies the packed BF16 build, disables development mode and supports explicit probabilistic drafting and greedy rollback. These are offline implementation milestones.
- [ ] **Verify the new layout on MI210.** Run real-weight CPU replay on the exact build, then confirm actual shard reads, unquantised BF16 draft, sampler and cache records, both graph replays, streaming, stops, known answers, rejection and rollback. Test overlapping requests, cancellation and slot reuse.
- [ ] **Qualify sampling before production.** Run the [device distribution checks](PROBABILISTIC-DSPARK-SERVING.md#before-production-traffic), including near-unity BF16 ratios and residual recovery. Enforce request settings, bound telemetry and verify sustained load, independent accuracy and readiness checks.
- [ ] **Repeat the sampler comparison before promotion.** Pair fresh seeds at one and four clients in both launch orders. Separate fixed-length speed from answer quality, natural stops and end-to-end latency. Keep greedy drafting as the incumbent.

### P2 · Broader serving

- [ ] **Recheck probabilistic drafting at 256K** after the boundary investigation. Measure single-reader and shared-history throughput, memory and latency independently of 4K.
- [ ] **Validate MI250 hardware and multiple GCDs.** Establish a single-die baseline first. Qualify tensor parallelism, communication, KV capacity and concurrent serving separately. MI210 TP1 results cover none of these scaling claims.
- [ ] **Test [gfx90a custom all-reduce #63226](https://github.com/vllm-project/vllm/pull/63226)** after stock RCCL and the replica comparison. Follow the [multi-GPU runbook](REVIEW-RUNBOOK.md#mi200-custom-all-reduce-after-the-stock-comparison) for graph copy-in, dispatch limits, scratch controls and model parity on matched XGMI ranks.

## Desktop follow-up · 16 December

- [x] [Recover offline tools and complete the seven CPU tasks](MINI-CPU-1216.md). The 96 synthetic fixtures cover six observed groups. Retain the five selector patterns. Keep the isolated A+B serving stack separate.
- [x] Check CPU inference, compact planning, causal prefetch costs, BF16 forced scores, edit divergence and all-route calibration. Keep selective reuse experimental for longer CPU prompts only.
- [ ] Obtain independent scores and blind review. Larger caps, simulated cold/warm scores and local teacher rows cannot clear those gates.

## Mini MI210 results · 16–17 December 2026

**Closed at 04:58 UTC on 17 December.** WiLine confirmed Stopped on the retained instance after one start. See the [session report](MI210-RESULTS-1216.md), [private evidence](runs/wiline-mi210-20261216T195200Z-seven/REPORT.md) and [job list](runs/wiline-mi210-20261216T195200Z-seven/TESTS.md). The estimated project balance is 16 h 51 min pending billing. Keep Mini GPU work paused for several weeks. No further start is authorised.

- [x] **Jobs 1–19.** The original build passed all 18 mandatory checks. The separate zero-budget diagnostic failed on a raw CALL. The isolated repair passed both 14-request arms, including five controls, seven positive budgets and both zeros.
- [x] **Jobs 20–24.** Captured both route sets, repaired stock compiler checks and measured eligible grouped experts against fresh seven-proposal controls. Packing W13 and W2 together improved paired decode 23.11% at C1 and 28.45% at C2.
- [x] **Jobs 25–27.** Both standalone loaders passed 28 cases each. The controller passed 16. Its `ahead128` variant improved application decode 3.40% and 2.88%.
- [x] **All eight diagnostics.** Measured startup and checkpoint checks, compared 96 sensitivity fixtures, rotated weights at 8, 16 and 1 rows and verified both prefill sizes.
- [x] **Same-boot follow-up.** Tested both packed projections together, BF16 alone with a targeted C2 repair, the controller alone, C1 packing plus BF16 and 80 further loader comparisons. C2 packing plus BF16 missed the strict admission cutoff.
- [x] Verified 53 incremental and final ZIPs and retained the original failures. The repeated admission closed after the response checkpoint during architecture. Subsequent diagnostics used the original authenticated gates as external inputs. No single build passed all 35 jobs.

### Mini work before another GPU booking

**Current decision · 18 December 2026.** Keep Mini on BF16 target and draft KV. Defer all further KV quantisation comparisons on CPU and GPU until the other development is complete. Skip the mixed-cache steps in the earlier plan below. The next 256K diagnostic remains BF16-only.

**17 December CPU handoff.** The [sampled study](MINI-STUDY.md) is packaged for a future single-MI210 comparison. Start with [packed NVFP4 W13 and W2](MI210-RESULTS-1216.md#application-results), graph decode, TP1, seven bundled DSpark proposals and BF16 draft KV. Each challenger faces the current winner. Spend the full application run on the finalist. Leave the sealed queue and serving defaults unchanged. No hardware start is authorised.

| Stage | GPU work | What advances |
|---|---|---|
| 0 · Before booking | None. Rehearse the sampled runner and check whether the packed target can use mixed KV with DSpark. | If unsupported, skip **all** mixed KV work, including the ordinary pair. Proceed on BF16. |
| 1 · Cache safety, conditional | [Ordinary Mini at 4K](#fused-int8-kv-cache), one client. Check BF16 then mixed KV against fixed answers and scores. | Only a clean mixed result earns a packed trial. Stop on an invalid reference. |
| 2 · Short cache choice | At 4K, screen packed BF16 with greedy drafting. If eligible, challenge it with packed mixed KV and the same draft. | Keep one short cache. A cache that passes quality but loses on short speed can still win at 256K. |
| 3 · Short sampler choice | Reuse the winning greedy measurements. Run **one** new configuration with probabilistic drafting on that cache. | Take one sampler into the final tests. Skip the other cache × sampler combination. |
| 4 · Measure the finalist | Run all 12 prompts with two fresh seeds at one and four clients on the selected configuration. | Report absolute performance, completion and memory separately at each load. Keep screening samples separate. |
| 5 · Long cache choice | Use the selected sampler on packed DSpark at 256K. Fill BF16 once, then mixed once only if eligible. Measure one reader and four sharing that history before unloading each server. | Select the long cache on measured warm performance. Reuse these timings as the long result. No ordinary 256K timing pair or repeat of the short sampler search. |
| 6 · Small and Ergo components | After Mini finishes, use the [separate stock build](prompts/mi210-components.md) on the same MI210. Allow 35 minutes including setup. | Record independent correctness results. Preserve Mini's 256K slots and the final 75 minutes. |
| 7 · Mistral 5 Nano components | After stage 6, allow 30 minutes including transfer and setup on the same MI210. Follow the [Nano handoff](prompts/mi210-nano.md). | Check MXFP8, routed experts, recurrent updates and full-vocabulary winners. Record separate results and leave the final 75 minutes intact. |
| 8 · Nano sparse cache | After all four stage 7 checks pass, allow 10 minutes for the [standalone probe](prompts/mi210-nano.md#sparse-cache-probe). | Verify live plugin registration, target and draft pages and suffix replacement before loading the model. |
| 9 · Nano full checkpoint | With one [verified checkpoint](prompts/mi210-nano.md#disk-and-gpu-memory), allow 30 minutes at 4K with one sequence at a time on the idle MI210. | Check target-only memory and greedy parity first. Only then compare [one to three draft proposals](prompts/mi210-nano.md#full-text-model) if budgeted. |

#### Short screen and stopping rules

Use one four-sequence server per configuration. Run one client (C1) and four simultaneous clients (C4) on that same start, with prefix caching off. Keep target temperature **1.0**, top-p 1, top-k disabled, standard rejection, seeds, reasoning effort and output limits fixed across competitors. Use one seed and two groups from the [workload manifest](configs/dspark-workloads.json) for screening. Run their eight prompts individually at C1 and in these groups at C4.

| Group | Prompts |
|---|---|
| A | `lake`, `square`, `race`, `temperature` |
| B | `edit`, `product`, `boxes`, `time` |
| Finalist also gets C | `sql`, `discount`, `followup`, `lookup` |

- **Rank the application.** At C1 minimise time to a completed answer on prompts both finished naturally. At C4 maximise aggregate output tokens divided by elapsed batch time, counting each group once. Use medians of matched ratios. Report per-user latency, completion counts and time to first token (TTFT). Separate capped answers. Acceptance and kernel timings explain results but cannot win a stage.
- **Proposed decision margin.** Require at least as many completed answers and no more than 5% worse median TTFT at each load. Advance a challenger that passes these checks, improves either primary metric by at least 5% and loses at most 5% on the other. Keep the incumbent on a small difference. An empty matched sample, missing overlap or failed evidence invalidates the affected comparison.
- **Resolve a split once.** If the two loads favour different settings by more than 5%, or the two groups disagree on a material win, repeat just that pair in reverse order with a new seed. Budget one such repeat across the short stages. If the split persists among eligible settings, report both leaders and carry the setting with the smaller worst slowdown across loads (C1 time divided by best time, C4 best throughput divided by observed throughput). Keep the incumbent on a tie, unresolved noise or a second dispute. Never relax quality, completion or TTFT limits.
- **Finish on the winner.** Keep the winning server warm if still live. Otherwise reload only the winner. Report per-user decode, aggregate tokens/s, TTFT, total latency, completed and capped counts, peak HBM, emitted tokens per verifier step and acceptance by position. If the finalist fails validation, withdraw it and check the last valid configuration. Keep an unexplained reversal provisional. A winner-only run measures absolute performance and cannot establish a paired percentage gain.

#### Test budget

The previous short comparison used 2 samplers × 2 loads × 12 prompts × 3 seeds = **144 timed requests**. Each configuration now costs 16 screening requests. The finalist gets 48 more.

| Path | Short requests | With one tie-break | 256K cold fills | Server starts without tie-break |
|---|---:|---:|---:|---:|
| BF16 only from the outset | 80 | 112 | 1 | 3–4 |
| Mixed fails ordinary safety checks | 80 | 112 | 1 | 5–6 |
| Both formats pass | 96 | 128 | 2 | 7–8 |

Starts include the two ordinary safety servers when needed, one per short configuration, a possible finalist reload and one per long cache. A tie-break adds up to two starts. Request counts exclude safety checks, warmups and long turns. Budget profiling and recovery separately. [Readiness took about 40 minutes across 19 starts](MI210-ADMISSION.md#measured-on-1617-december), so the request savings alone cannot predict rental savings.

This search can miss a sampler that works best only with the discarded cache or at long context. Reopen that combination only if the finalist shows a reproducible regression or the winning sampler fails on a long branch.

#### Long context and evidence

Long attention can change the cache ranking. Give a working mixed cache one direct long comparison even if it lost on short speed. Use the same recorded history, 4,096-token scheduler budget once verified, 262,912-token window and 16,384-token retention interval. Verify target and draft reuse on short branches first. Each format needs its own cold fill. Check cold and reused scores, early/middle/late retrieval and exactly 262,144 cached tokens on changed branches.

Time a 512-token C1 turn and separate matched C1 and C4 turns with distinct 32-token suffixes, each generating 256 tokens. Check scheduled rows against the [multi-request limit](plugin/profiles/mini_parity/ops/attention.py#L290). Rank warm C1 decode tokens/s and C4 aggregate tokens/s with the same 5% margin and TTFT guard. Use fresh suffixes while resident to check consistency. Keep BF16 if inconclusive. Report cold TTFT and usable capacity separately. With perfect sharing, four readers need 9 GiB of BF16 full-attention history. Four independent histories would use 36 GiB before other allocations. This test establishes shared performance only.

- [x] **Integrate mixed KV with packed DSpark on CPU.** The [isolated pair](MINI-KV.md#packed-dspark-and-sampled-decoding) passed real-weight greedy and probabilistic replay, cache and rejection kernel checks, 256K page simulation and offline compilation. The [sampled adapter](scripts/mini_dspark_bench.py) admits C1 and C4 on the same start. Watch the mixed planner's 99 groups versus 12 on BF16.
- [x] **Rehearse the supervised runner before booking.** The [controller](scripts/mini_study.py) and [offline rehearsal](scripts/mini_study_dry.py) cover selection, deadline refusal, interrupted jobs, recovery, 32/24/16/8-row replay, a 16K reuse check and shared 256K branches. The fixtures inject missing replay, preemption, recovery errors, missed hits, excess scheduled rows and failed retrieval. All timings and hardware receipts in this rehearsal are synthetic.
- [x] **Freeze two separate packages.** The [dual-cache bundle](runs/mini-study-1217/dual/mini-study.zip) includes both ordinary safety sites. The [BF16 fallback](runs/mini-study-1217/bf16/mini-study.zip) excludes all INT8 and ordinary sites. Keep the [private inputs](runs/mini-study-1217/inputs.private.json) separate. Use the [handoff](MINI-STUDY.md) for checksums, plans and rehearsal commands.
- [ ] **Protect each measurement.** Verify build, weights, actual KV pages, worker, replay, recovery and an untimed known answer. Check sampled framing and stops without requiring identical text. Reject errors, preemption, fallback, missed hits and serialised C4 runs. Keep failure records. Skip C2, unpacked baselines, controller and kernel sweeps, alternate drafts, eager traces and duplicate model suites. Independent quality review, isolation and sustained load remain separate release work.
- [ ] **Profile only to choose the next optimisation.** Trace the winning short C1 and warm shared C4 paths outside timing if useful. The [44.16% expert share](runs/wiline-mi210-20261215T203532Z-overnight/REPORT.md#shared-backend-profile) predates packing. Measure expert, attention, draft, sampling, rejection and host time per emitted token. Stop when no remaining test can change a decision.

#### Verified offline packages · 17 December

Both releases reproduced byte for byte. The [Windows](runs/mini-study-1217/check-dual/evidence/rehearsal.json) and [Ubuntu](runs/mini-study-1217/check-dual-linux/evidence/rehearsal.json) dual-cache rehearsals agreed on 96 short requests, seven simulated starts and 15 additional decision scenarios. The independent [BF16 rehearsal](runs/mini-study-1217/check-bf16/evidence/rehearsal.json) used 80 short requests, three starts and seven scenarios. All three rejected the seven injected evidence failures. The [CPU suite](runs/mini-study-1217/cpu.log) passed 1,366 tests and three subtests. The [draft CPU suite](runs/mini-study-1217/draft.log) passed 285 tests.

| Release | SHA-256 of mini-study.zip | SHA-256 of SHA256SUMS |
|---|---|---|
| Dual cache | `90ee34ea237acf71e7702530849dcc27298083884819b05a50bc53c36828c94f` | `9d9618848bdc60a41a0298ec679b561e7a98ff2edf118d7c9cc98dba458725bb` |
| BF16 only | `3d777242c3f1904d4697bc48a193ea8abe80fb894d71e67beeef1ab24147429b` | `049c4c326bbba411aa42ac3d32b8f8c8e7c7aa8450510ecf1aa5ef09581fe05a` |

The mixed screen requires all 39 answer choices to match live BF16 and all answer score gaps to stay below 0.10 nats. [Seven gaps crossed this threshold on the desktop](MINI-KV.md#short-model-follow-up--17-december-2026). A recurrence skips the mixed timing jobs and retains the failed evidence. No synthetic rate or winner is device evidence.

#### Small and Ergo after Mini

The [19 December results](runs/overnight1218/small.checked.json) used the [rehearsed component archive](runs/overnight1218/other/components.zip) after Mini qualified.

- [x] Freeze and rehearse the [companion package](runs/initial-components-1218/release/components.zip). The [CPU rehearsal](runs/initial-components-1218/release/rehearsal/summary.json) verified 174 checkpoint rows, 491,520 synthetic projection outputs and 676,096 Tiny Ergo BF16 values.
- [x] **Inkling 2 Small.** Check NVFP4 and MXFP8 separately. Run the existing grouped controls, then check real expert-zero samples and compare both full-width sparse projections against the independent reference.
- [x] **Amazon Ergo.** Check native MXFP4 routing, projections, activation, shared branch and merge. Separately replay the corrected Tiny Ergo arithmetic on 55 historical and 84 held-out rows. Preserve the first difference at each stage.

These results cover components only. Full Small TP8, Ergo serving, end-to-end throughput and model quality remain open.

#### Nano after Small and Ergo

- [x] **Prepare Nano for the stock ROCm image.** The [component runner](scripts/mi210/nano_study.py) checks module 3.8.0 and distribution `3.8.0+git669b31ac.rocm10.1.0`. All four component rehearsals passed. The [full-model launcher](scripts/mi210/nano_full.py) has offline tests for the target and three draft configurations. Generate [independent CPU scores](prompts/mi210-nano.md#full-text-model) from the verified shards before the first full GPU load.

The [completed 256K audit](runs/overnight1218/mini.checked.json) admitted the independent component checks without a pause exception. [Nano components](runs/overnight1218/nano.checked.json) and [live probe](runs/overnight1218/sparse.checked.json) passed. Recheck the pinned runtime and artifacts before a new test.

- [x] Freeze the [Nano package](runs/nano-mi210/final/nano.zip) and [rehearse from a clean extraction](runs/nano-mi210/final/rehearsal/summary.json). All four CPU controls matched exactly, including the three greedy IDs across 262,144 vocabulary rows.
- [x] Compare Mini's signed MXFP8 decoder with lookup on Nano's draft projection. Check the ten selected experts at 1, 2, 4, 16 and 256 rows.
- [x] Verify every recurrent state and output at widths 1, 2 and 4. Check full-vocabulary scores for the three winners. Audit all four [device results](prompts/mi210-nano.md#device-procedure) and report timings and peak allocation separately.

- [x] **N3 · Sparse cache.** Run the [page probe](nano/README.md#next-hardware-questions) in its own container. Keep its results separate from the four stage 7 controls.
- [ ] **Full Nano text model.** The target loaded all 58,504 tensors and generated 40 tokens. JSON diverged at position four. French and code exceeded the score tolerance. Repeat both complete passes after repair. Require target parity before testing speculative acceptance. Keep Flash on CPU.

### Original package for reproduction only

The [plan](MI210-PLAN-1216.md) used `--reserve64-zero --short-eager --seven-hour`. The [repair history](MI210-RESULTS-1216.md#failures-repairs-and-limits) explains why the original package alone also reproduces the initial failures.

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

**The 15–16 December GPU session covered Inkling 2 Mini only.** Small, Ergo (including Tiny Ergo) and Mistral 5 stayed on desktop CPU for [numerical reviews](SMALL-ERGO-REVIEW.md), [packed experts](PACKED-EXPERTS.md) and [Mistral checks](MISTRAL-5.md). DFlash2, 1M context, other engines and multi-GPU work remained paused. See the [current plan](#mini-work-before-another-gpu-booking) for subsequent component checks.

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
| [Fused INT8 KV](#fused-int8-kv-cache) · deferred | 100–160 min at 4K + 120–200 at 256K | Historical estimate only. Exclude from the next booking. |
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
- [ ] **Freeze the [new performance plan](#mini-work-before-another-gpu-booking) before starting.** Bind the allowed builds, inputs, decision rules and deadlines. The [grouped decode package](prompts/mi210-prefetch.md#sealed-package) is historical. Never mix sites, stale proofs or synthetic results.
- [ ] **Protect the session.** Follow the [run instructions](prompts/mi210-overnight-dspark.md#control-the-one-paid-session) for fresh authorisation, shutdown, deadlines and byte limits. Use one serial GPU job at a time. Each add-on needs its own supervised deadline and cleanup. Dry plans do not provide these.

### Parked width study · historical device order

The earlier procedure below records how the original one-client screen worked. A future higher-concurrency comparison needs a fresh plan.

1. **Screen only after the nine prerequisites.** Use the [same flags throughout](prompts/mi210-overnight-dspark.md#fast-screen-and-full-validation). Keep `reserve64` exclusive to the three ordinary validation jobs. Keep speculative prefix caching and fusion off. Require greedy parity and native evidence on all 12 cases. Rank by the smaller of the two median paired latency speedups against the bracketing bundled controls on the ten development prompts. Keep bundled seven unless a candidate beats both. C1 screening can miss a C2-only win.
2. **Complete the original admission.** Require five original responses, both 14/14 model suites, all ordinary gates and `proof-v2` smoke → eager → graph on this build. A diagnostic cannot clear a failed gate.
3. **Validate the selected configuration from scratch.** For a challenger run ordinary for correctness, then seven → winner → winner → seven. If seven wins run ordinary → seven → seven → ordinary. Exclude the screen from the 288 paired batches and 384 paired requests. Separate C1 from C2 and three from five repeats. Report any reversal. No automatic default change.
4. **Identify shared costs.** Profile bundled seven first. Capture expert load distributions against the matching three-repeat outputs. Exclude prefill, partial, retired and padded work from route weights. Compare ordinary and speculative kernel time per emitted token. Budget 768 MiB of evidence headroom per profile. Check individual projection results for admitted shapes. Use `screen-report` on the verified final ZIP.

For every application comparison check warmups, exact greedy IDs and stops, live worker and scheduler evidence, ownership, rollback, recovery, actual graph sizes, overlap, usage and acceptance by position. Reject preemption, restarts and silent fallback. Report completed and capped tasks separately, tokens emitted per verification, latency per round, first token, total latency, decode, aggregate throughput, peak HBM, sample counts, paired ratios and 95% intervals by launch order. State the ratio direction. Keep traces out of timing. Graph agreement alone cannot rule out a shared graph error.

### Width and verifier

- [ ] **Parked for higher concurrency.** The [four-versus-seven experiment](MINI-EXTENSIONS.md#1-compare-four-proposals-with-seven) ranked seven slightly ahead at one client. A later study should compare both widths directly at the target concurrency and record graph padding, acceptance, throughput and request latency.
- [x] Initial real routes and grouped selection completed in [jobs 20–24](MI210-RESULTS-1216.md). Recollect on a changed build.
- [x] Repeated and rotating weights measured at 8, 16 and 1 rows in the [seven-hour study](MI210-RESULTS-1216.md). Widths 5 and 10 remain parked for application tests. Hardware counters remain separate.
- [ ] [**Later combined study**](MINI-VERIFIER.md#application-comparisons). Keep the combined matrix separate from the next expert-only queue. Run only emitted candidates. Compare expert and linear separately before both. A-based variants need a reviewed A, then fresh A controls. Check the best combination against the original too. Budget eight starts per comparison, confirm survivors with five repeats. Retain the control if none qualify.

### Ordinary Mini and context

- [ ] **Completion.** Retest `discount`, `edit`, `lake` and `sql` separately with larger caps. Keep the locked benchmark unchanged. Review [held-out answers](prompts/parallel-cpu/results/A-responses.md#replay-and-review), short budgets and reopened thinking. Distinguish natural stops, visible correctness and no-call compliance.
- [ ] **Scheduler and prefill.** Repeat the [scan](prompts/parallel-cpu/results/D-scheduler.md) at 1K/8K in order 512 → 4,096 → 2,048 → 8,192. Record effective settings and start IDs. Recheck applications and fixed decode before adoption. Independently [screen prefill](MINI-PREFILL.md#next-authorised-device-session-only) at 512 and the 256-row tail including planner costs and the BF16 linear control. Require 511/512/513 guard checks, changed-input replay, both launch orders and the existing 1,024/3,840 TTFT thresholds.
- [ ] **256K BF16 first.** Prepare bounded live score capture for the [fixed-target plan](prompts/parallel-cpu/results/G-context.md). Both historical builds retrieved all four codes but differed on all 18 streams. Start with one common target cold and reused. Then compare all seven steps on both sites, three cold resets per site, identical forced prefixes and first divergence. Use one conversation, a tested budget above 512, retention 16,384 and actual hit counts. Use [per-site profiles](MINI-CPU-STUDY.md#256k-cache-checks) for 32- or 64-token alignment and verify the live layout.
- [ ] **Smaller BF16 convolution state.** Use the [isolated dense vs tail pair](MINI-EXTENSIONS.md#3-check-smaller-bf16-convolution-caches) at 4K eager then graph before 256K. Check the six allocation records, changed and restored prompts, hit boundaries, eviction, reset, IDs, 14 timed streams and four lookups. Separate cold time, warm TTFT, decode rate and usable capacity from peak HBM. Keep speculation and INT8 off.
- [ ] **After serial correctness.** Run the [4K speculative cache probe](prompts/dspark-handoff.md#isolated-cache-probe) in isolation and check draft state before scaling. [Profile attention and mixed traffic](REVIEW-RUNBOOK.md#traffic-and-profiling) separately. Treat 512K as a later capacity question after validated 256K savings. Keep MI250 transport, TP2 and inter-die expert placement for a separate hardware plan.

[Earlier findings](REVIEW.md) · [Commands](REVIEW-RUNBOOK.md) · [Acceptance rules](TESTING.md#test-levels) · [Original plan](README.md#phase-a--finish-before-renting)

### Fused INT8 KV cache

**Deferred until the other development is complete.** Leave the allocator unchanged for now. Revisit [vLLM’s stock shared allocator](MINI-V8-SHARED-CPU.md) and the [fixed split](MINI-V8-CPU.md) when KV cache testing resumes. The checks below are for that future study.

**Conditional entry to the [performance study](#mini-work-before-another-gpu-booking).** The [ordinary wheel](cdna2/mini_kv.py) excludes speculation. The [separate packed DSpark builds](MINI-KV.md#packed-dspark-and-sampled-decoding) are staged for validation. Start with the [ordinary 4K check](MINI-KV.md#next-mi210-run) on both sites with one client, no draft, budget 512 and graph replay. Verify stores and reads, all 15 fixed prefixes (230 scores, 39 answer tokens), answer choices and stops. Review the [CPU flags](MINI-KV.md#short-model-follow-up--17-december-2026) before advancing.

Apply the [quality rules](TESTING.md#test-levels) at each length. Unresolved score drift, high-margin changes, new answer failures or retrieval losses block mixed KV. Stop on an invalid BF16 reference. On the packed build verify INT8 full pages, BF16 local and draft pages, alignment, cached branches, rollback and live graphs. Only measured application speed can displace BF16 in this study. Record capacity separately.

**Separate ordinary release checklist.** Reserve the full isolated comparison, eager investigation, eviction stress and kernel sweeps below for fault isolation or release review.

- [ ] **4K correctness first.** Verify both installed sites and worker records, actual dispatch and page shapes. Check all eight full visits, 40 BF16 sliding visits and 48 BF16 convolution states. Compare stored bytes and scales to the reference and attention to explicit dequantisation. Exercise masked slots, page boundaries, reused slots, sliced prefill and changed-input graph replay after eager. Check guard regions and changed batch order in the component test.
- [ ] **4K quality and cost.** At budget 512 with prefix caching off, run the existing accuracy suite, forced scores, greedy IDs and stops. Profile fused store and attention separately, including register spills, occupancy and 4/8 warps at query tiles 4/16 against matched BF16. Time the ordinary 1,024/128 case without tracing.
- [ ] **256K after 4K passes.** Use the same tested budget above 512 and retention 16,384 on both sites. Measure allocation and live capacity. Verify 262,144 history hits for changed 512-token branches. On an exact repeat of the 262,656-token prompt expect 262,624 hits for BF16 and 262,592 for INT8. Test eviction, reuse and reset. Check identical forced prefixes cold and warm, retrieval and the first greedy divergence.
- [ ] **Paired report.** Follow the [Mini precision rules](TESTING.md#mini-kv-precision) in both launch orders. Report cold prefill, warm time to first token, 256-token decode, peak HBM and usable capacity separately. Stop on silent fallback, corruption or failed quality gates. Keep 1M deferred.

<a name="overnight-mini-decode-tests"></a>

### Separate fusion trials and loader references

The next queue already schedules the two standalone loader tests below as jobs 25–26. Do not repeat them as separate jobs. Fusion stays outside the grouped expert comparison.

Use the [combined checksums and archive pair](runs/strata-ready/START.md) with the local [MI210 commands](runs/mini-decode-cpu-1215/MI210.md) for a later session. Require fresh admission on that build. Prioritise the shared bundled DSpark path before comparing draft checkpoints. If calibrated scores or A receipts are absent, skip the affected trials and use eligible component screens.

- [ ] **1. DSpark + A versus fresh DSpark.** Require all 18 raw `proof-v2` prerequisites on the packaged control and authenticated reference scores for `ordinary_gates A`. Follow the 19-job `trial A` plan and `review_trial A 3`. Check real-weight arithmetic, component timings and separate profiles before timing all 12 prompts at one then two clients, then ten fixed 1,024/128 pairs.
- [ ] **2. DSpark + A+B versus fresh DSpark + A.** If A survives review, retain its gate receipts, run `ordinary_gates AB` and repeat the same matrix with `trial AB` and `review_trial AB 3`. Verify 48 ordered sums per target step. Reserve five-repeat confirmation for a surviving candidate if time permits.
- [x] **3. `packed16`** passed 28 [component cases](MI210-RESULTS-1216.md), including 12 timed and 16 fallback cases. The historical request for 28 timed cases is not established.
- [x] **4. `exact16`** passed the same 28-case component scope with its own control. No head-to-head selection. Keep the bit-changing singleton shortcut rejected.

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
| P1 · P12 concurrency | Correctness, MI210 | Greedy finite refill queues reached four clients. Eight-slot graph allocation measured separately | [W and R](MINI-CHUNKS.md) require fresh overlap and tail evidence. Sustained 8/16-client and mixed service remain open |
| P1 · P13 mixed service | P12 capacity and telemetry | Replay rejects starvation and restart | [Stagger requests](REVIEW-RUNBOOK.md#traffic-and-profiling). Confirm overlap, parity and zero interruptions with memory evidence |
| P1 · P15 grouped experts | P01–04, MI210 | [Ordinary graph decode](MINI-FUSION.md#combined-dspark-diagnostic) gained 7.38% with A and 2.91% with B on fixed prompts | Run the [overnight comparisons](#overnight-mini-decode-tests) of A against control and A+B against A. Screen both loaders independently |
| P1 · P15 Mini verifier | TP1 DSpark, MI210 | [Packed W13 and W2](MI210-RESULTS-1216.md) won at C1 and C2. BF16 combination C2 missed cutoff | Compare incremental controller gain first. Require new gates before promotion |
| P1 · P16 prefill | Packed BF16, TP1 | [Both orders](MINI-CHUNKS.md) improved 1K/4K and regressed 768 | Require 511/512/513 controls, at least 5% paired TTFT gain at 1,024 and 3,840 with no median decode loss, and quantify remaining 3k gap |
| P1 · P17 attention | P01, P03, E and counters | Historical 6.25% summed time. Traffic bottleneck unproven | [Verify references](REVIEW-RUNBOOK.md#traffic-and-profiling) then measure page costs and end-to-end headroom before tuning |
| P1 · Mini KV storage | Ordinary Mini | Mixed known answer failed before DSpark. Values-only variants have CPU evidence | Defer all further KV precision work until other development is complete, then resume at [4K](#fused-int8-kv-cache) |
| P20 Ergo components | One MI210 after Mini | [CPU controls](ERGO-CPU.md) implicate shared-up accumulation and routed RMS rounding | Run the [MXFP4 and Tiny Ergo checks](#small-and-ergo-after-mini). Keep [draft attention](ERGO-DSPARK.md) offline |
| P1 · Mistral 5 Nano | Same MI210 after Mini, Small and Ergo | [Component rehearsal](runs/nano-mi210/final/rehearsal/summary.json) and [page replay](nano/README.md) passed on CPU | Run [stages 7–9](#nano-after-small-and-ergo). Require all four components and the page probe before full target parity and draft comparisons |
| P1 · P21 tool contract | Installed parser and Mini | Four choices passed with the opt-in reserve. Held-out replies made zero calls, with 15 symbol omissions | Use the [blinded review rubric](prompts/parallel-cpu/results/A-responses.md#replay-and-review). Keep answer quality separate from call compliance |

## Optional scope

| Priority and outcome | Dependency and input | Evidence | Next check and completion |
|---|---|---|---|
| P2 · P07 stock TP2 | Two verified dies | Old PCIe IPC failure. No 10.1 reproduction | [Verify transport](REVIEW-RUNBOOK.md#two-dies-and-mi250), both rank sums and actual startup. P22 fusion closed for non-adjacency |
| P2 · P18 MI250 | P07, package inventory | Synthetic same-card fixtures only | [Compare two replicas with TP2](REVIEW-RUNBOOK.md#two-dies-and-mi250) on the same dies with parity, capacity and aggregate results |
| P2 · P19 Small TP8 | Full TP8 deferred | [Draft-aware sizing](SMALL-DSPARK.md) leaves 8.71 GiB per die within a 92% budget for four total users at synchronous 512, before runtime costs | Run the [single-device component checks](#small-and-ergo-after-mini). Keep [rank and collective validation](REVIEW-RUNBOOK.md#small-and-ergo) for a separate hardware request |
| P2 · P20 Ergo MXFP4 with INT8 activations · deferred | Working full-size Ergo with BF16 activations and a complete quality and performance baseline | [CPU precision study](EXPERT-FEEDBACK.md#ergo-activation-precision) found changes from activation rounding. Model quality and speed are unknown. | Profile routed up and down projections in prefill and decode first. Revisit an opt-in INT8 comparison only if their share of runtime warrants it. Keep Mini and Small out of this experiment. |
| Mistral 5 Flash | Device work deferred | [Pinned component and draft replays](MISTRAL-5.md) | Keep Flash on CPU pending a separate memory and accuracy plan |
| P2 · A6 dense and legacy options | Supported operation, explicit scope and rights | Earlier single-row and packed variants include negative results. No grouped Petit claim | [Use the ranked queue](README.md#candidate-queue-to-prepare-in-a6). Require matched parity and fallback before adoption. |
