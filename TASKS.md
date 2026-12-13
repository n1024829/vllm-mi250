# Open work

## Next steps after the 13 December 2026 merge

[A · Response limits](prompts/parallel-cpu/results/A-responses.md) and [C · DSpark](prompts/parallel-cpu/results/C-dspark.md) are integrated. See the [integration checks](prompts/parallel-cpu/results/H-integrate.md) and [remaining CPU prompts](prompts/parallel-cpu/README.md).

**Resolve the two truncated Mini responses first.** On one MI210 the [parity build](prompts/mi210-diagnostics.md#short-graph-comparison) reached 35.54 decode tokens/s against 37.61 on the measured build. It passed all 11 low-effort prompts and the short score and isolation checks. Each model suite still passed only 11/14. One JSON case failed with both cache settings, and a no-tool case failed once.

1. **Choose the queue before starting.** Use the [23-job budget diagnostics](prompts/mi210-diagnostics.md#budget-diagnostics-alongside-other-tests) to review response failures on CPU while independent GPU tests continue. Use the [18-job short plan](prompts/mi210-diagnostics.md#short-dspark-plan) for a DSpark-only decision. Build and verify both sites together. Pursue [independent score calibration](REVIEW-RUNBOOK.md#independent-reference) in parallel.
2. **Run the five original requests first on the next authorised MI210.** Compare the nine thinking-budget variants separately. The two responses previously needed 258 and 173 tokens against limits of 256 and 128. Inspect the 192 and 64 thinking allowances first. A failed original blocks DSpark in either plan and all remaining 15 jobs in the short plan. Use the first divergence and closing markers to decide whether to change the response policy. Repeat on [held-out prompts](prompts/mi210-diagnostics.md#held-out-requests) and score no-call compliance separately from answer content. Preserve the original limits and results.
3. **If ordinary Mini passes, complete the fixed DSpark comparison.** Require smoke, eager and graph in order with prefix caching off, exact output IDs including warmups, positive acceptance, recovery and live replay evidence. Investigate any zero-proposal call with missing execution evidence before proceeding to the [separate workload study](prompts/dspark-handoff.md). Keep speculative caching disabled.
4. **Repeat the [scheduler scan](prompts/mi210-diagnostics.md#prefill-budget-scan) as a separate experiment.** Run 512 as the control, then 4,096, 2,048 and 8,192 to reverse the top pair. At 8K input, 4,096 saved 734 ms to first token over 512. Doubling to 8,192 saved only another 22 ms. Prefer 4,096 unless the extra gain repeats with matching IDs, stable decode and acceptable peak memory. Recheck the fixed 1,024/128 benchmark and application cases before longer runs.
5. **Test one kernel change at a time.** Screen [paired expert prefill](MINI-PREFILL.md) at 512 tokens including planner cost and changed-input replay. Stop if the full operation loses time or differs in bits. For decode, compare [fusion A](MINI-FUSION.md) with its own control first. Require independent accuracy and matched end-to-end evidence before selecting either change.

**Keep longer runs separate.** After short checks, confirm BF16 cache reuse and fixed-target scores at 256K with a tested budget above 512 and retention interval 16,384. Both builds retrieved four codes but generated different IDs on all 18 streams. Keep the edit tests, 1M runs, DFlash2 and Ergo work paused. MI250 still needs transport and two-die checks.

12 December 2026. [Findings and test results](REVIEW.md) · [Commands](REVIEW-RUNBOOK.md) · [Acceptance rules](TESTING.md#test-levels) · [Original plan](README.md#phase-a--finish-before-renting)

The A1 locks and A2 offline packages are ready for local use. A3–A6 have partial device or reference coverage. A7–A8 passed local failure rehearsals. Host readiness still requires the installed image, matching assets and an authorised device. Historical MI210 observations apply only to their recorded runs. No production configuration qualifies.

## Release blockers

| Priority and outcome | Dependency and input | Evidence | Next check and completion |
|---|---|---|---|
| P0 · A4 P06 independent accuracy | Publisher-calibrated producer, Mini | Historical NLL deltas +0.01189 and +0.08512. New CPU head controls still disagree in score | [Authenticate the reference](REVIEW-RUNBOOK.md#independent-reference) and pass Q0–Q3 including both exact prefixes, held-out targets and all greedy IDs |
| P0 · A5 P01 short scores | A2–A4, one MI210 | Parity matched all 16 winners with max gap 0.00000775 in eager, graph and unsplit | Keep the [same check](REVIEW-RUNBOOK.md#mini-correctness) for any release candidate. The measured build has separate results |
| P0 · A5 P05 recall and completion | Same prompts, trusted control, MI210 | Parity passed 11/11 low effort including unchanged 1,710/256. Two other requests reached their output limits | Keep the [original controls](REVIEW-RUNBOOK.md#mini-correctness) and establish a reliable response policy |
| P0 · Mini 256K production context | Ordinary TP1, prefix caching, long-context launcher | Both [BF16 builds](prompts/mi210-diagnostics.md#bounded-prefill) reused 262,144 tokens. Output IDs differed across builds | Check [fixed targets](TESTING.md#mini-kv-precision), realistic history boundaries, repeated timings and memory on the selected build |
| P0 · A3–A5 P02–04 isolation | Eager scheduler and architecture tests, MI210 | Mini parity passed short isolation and the revised architecture suite | [Check slots and live kernels](REVIEW-RUNBOOK.md#mini-correctness) across fresh starts. Require stable fixed targets and Q4 |
| P0 · A2–A3 installed runtime | P09, staged Linux image | Double builds and source checks pass. Installed runtime pending | [Load the pin](REVIEW-RUNBOOK.md#host-preflight) and pass plugin, arithmetic and cache checks without skips |
| P0 · A6–A8 P14 profile decision | All accuracy gates, matched MI210 evidence | Historical E 37.66 tokens/s, provisional. Simulation cannot qualify | [Review A/E](REVIEW-RUNBOOK.md#profile-decision) with two starts, 10 pairs, at least 5% gain, lower CI above parity and TTFT/HBM within 5% |
| P0 · P08 redistribution | Owner and source notices | Local archive audit found no project grant | [Resolve terms](PROVENANCE.md#owner-decision-and-proposed-patch). Confirm scope and inspect rebuilt archives before any distribution |

## Diagnostic experiments

| Priority and outcome | Dependency and input | Evidence | Next check and completion |
|---|---|---|---|
| P1 · P11 DSpark | Ordinary Mini gates, MTP, MI210 | [CPU study](DSPARK-DESKTOP.md) accepted 83/140 proposals in reasoning frames. The earlier device comparison covered eager only | Follow the [admission order](prompts/dspark-handoff.md#admission-and-order). Compare native requests only after the fixed pairs pass |
| P1 · P12 concurrency | Correctness, MI210 | Four-user screen available. No verified curve | [Measure overlapping cohorts](REVIEW-RUNBOOK.md#traffic-and-profiling) at 1/2/4/16 and context controls, three then five repeats |
| P1 · P13 mixed service | P12 capacity and telemetry | Replay rejects starvation and restart | [Stagger requests](REVIEW-RUNBOOK.md#traffic-and-profiling). Confirm overlap, parity and zero interruptions with memory evidence |
| P1 · P15 grouped experts | P01–04, MI210 | [All three fusion variants](prompts/mi210-diagnostics.md#component-results) matched 14/14 fixtures each. The narrow NVFP4 tile lost on both projections | Prioritise A for an isolated [decode comparison](MINI-FUSION.md). Keep B separate |
| P1 · P16 prefill | Parity control and paired wheel, MI210 | [Offline checks](MINI-PREFILL.md) found weight reuse and increased register use | Check 511/512/513 boundaries and require at least 5% paired TTFT gain at 1,024 and 3,840 with no median decode loss |
| P1 · P17 attention | P01, P03, E and counters | Historical 6.25% summed time. Traffic bottleneck unproven | [Verify references](REVIEW-RUNBOOK.md#traffic-and-profiling) then measure page costs and end-to-end headroom before tuning |
| P1 · Mini KV storage | BF16 control, per-token per-head INT8 storage with fused BF16 conversion | Backend currently accepts BF16 only | Tune on short fixtures and compare accuracy, decode, cached TTFT and HBM at 4K and 256K. Defer further [1M testing](REVIEW-RUNBOOK.md#mini-kv-capacity) until long prefill or cache capacity materially improves |
| Paused · P20 Ergo components | A1, Q0–Q2, MI210 | [Tiny Ergo replay](TINY-ERGO.md#mi210-replay-on-13-december-2026) diverged despite synthetic checks passing | If resumed, isolate the shared branch and remaining RMS reduction difference before any serving work |
| P1 · P21 tool contract | Installed parser and Mini | Named tool choice passed. The no-tool request exhausted 128 tokens | [Run four choices](REVIEW-RUNBOOK.md#mini-correctness). Require raw/parsed agreement and contract-correct stops |

## Optional scope

| Priority and outcome | Dependency and input | Evidence | Next check and completion |
|---|---|---|---|
| P2 · P07 stock TP2 | Two verified dies | Old PCIe IPC failure. No 10.1 reproduction | [Verify transport](REVIEW-RUNBOOK.md#two-dies-and-mi250), both rank sums and actual startup. P22 fusion closed for non-adjacency |
| P2 · P18 MI250 | P07, package inventory | Synthetic same-card fixtures only | [Compare two replicas with TP2](REVIEW-RUNBOOK.md#two-dies-and-mi250) on the same dies with parity, capacity and aggregate results |
| P2 · P19 Small TP8 | Local snapshot and eight dies | Estimated 56.5–72.0 GiB per rank. Synthetic loader passed | [Measure all ranks](REVIEW-RUNBOOK.md#small-and-ergo), verify every shard and pass single/mixed tokens with deltas below 0.10 |
| P2 · A6 dense and legacy options | Supported operation, explicit scope and rights | Earlier single-row and packed variants include negative results. No grouped Petit claim | [Use the ranked queue](README.md#candidate-queue-to-prepare-in-a6). Require matched parity and fallback before adoption. |
