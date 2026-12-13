# Open work

**13 December 2026 update.** The [MI210 diagnostics](prompts/mi210-diagnostics.md#device-results-on-13-december-2026) supersede the historical status below. Mini parity passed short scores, isolation, original recall and named tool choice. The two original length stops still block DSpark. Larger limits resolved all six length stops on [12 fresh prompts](prompts/mi210-diagnostics.md#held-out-requests). Review output budgets and the no-tool rubric separately. Independent calibration remains open. Prioritise short Mini graph optimisation. Defer the 256K edit tests and further 1M runs.

Next, repeat the [prefill budget scan](prompts/mi210-diagnostics.md#prefill-scan-results) with 4,096 and 8,192 in reversed order. Keep 2,048 as the lower-memory comparison. Check that the exact short benchmark and application gates still agree before trying 256K.

12 December 2026. [Findings and test results](REVIEW.md) · [Commands](REVIEW-RUNBOOK.md) · [Acceptance rules](TESTING.md#test-levels) · [Original plan](README.md#phase-a--finish-before-renting)

The A1 locks and A2 offline packages are ready for local use. A3–A6 have partial device or reference coverage. A7–A8 passed local failure rehearsals. Host readiness still requires the installed image, matching assets and an authorised device. Historical MI210 observations apply only to their recorded runs. No production configuration qualifies.

## Release blockers

| Priority and outcome | Dependency and input | Evidence | Next check and completion |
|---|---|---|---|
| P0 · A4 P06 independent accuracy | Publisher-calibrated producer, Mini | Historical NLL deltas +0.01189 and +0.08512. New CPU head controls still disagree in score | [Authenticate the reference](REVIEW-RUNBOOK.md#independent-reference) and pass Q0–Q3 including both exact prefixes, held-out targets and all greedy IDs |
| P0 · A5 P01 short scores | A2–A4, one MI210 | Parity matched all 16 winners with max gap 0.00000775 in eager, graph and unsplit | Keep the [same check](REVIEW-RUNBOOK.md#mini-correctness) for any release candidate. The measured build has separate results |
| P0 · A5 P05 recall and completion | Same prompts, trusted control, MI210 | Parity passed 11/11 low effort including unchanged 1,710/256. Two other requests reached their output limits | Keep the [original controls](REVIEW-RUNBOOK.md#mini-correctness) and establish a reliable response policy |
| P0 · Mini 256K production context | Ordinary TP1, prefix caching, long-context launcher | The [BF16 diagnostic](prompts/mi210-diagnostics.md#long-context) reused 262,144 tokens with periodic retention and answered all four lookups correctly on the measured site | Check [fixed targets](TESTING.md#mini-kv-precision), realistic history boundaries, repeated timings and memory on the selected build |
| P0 · A3–A5 P02–04 isolation | Eager scheduler and architecture tests, MI210 | Seven historical winners match below 0.10. Cause of drift unknown. Simulated splits change, generic router bypassed | [Check slots and live kernels](REVIEW-RUNBOOK.md#mini-correctness). All rows accounted for, stable fixed targets, Q4 across fresh starts |
| P0 · A2–A3 installed runtime | P09, staged Linux image | Double builds and source checks pass. Installed runtime pending | [Load the pin](REVIEW-RUNBOOK.md#host-preflight) and pass plugin, arithmetic and cache checks without skips |
| P0 · A6–A8 P14 profile decision | All accuracy gates, matched MI210 evidence | Historical E 37.66 tokens/s, provisional. Simulation cannot qualify | [Review A/E](REVIEW-RUNBOOK.md#profile-decision) with two starts, 10 pairs, at least 5% gain, lower CI above parity and TTFT/HBM within 5% |
| P0 · P08 redistribution | Owner and source notices | Local archive audit found no project grant | [Resolve terms](PROVENANCE.md#owner-decision-and-proposed-patch). Confirm scope and inspect rebuilt archives before any distribution |

## Diagnostic experiments

| Priority and outcome | Dependency and input | Evidence | Next check and completion |
|---|---|---|---|
| P1 · P11 DSpark and DFlash2 | A2, Mini, both drafts, MI210 | CPU greedy parity and compilation only | [Run three methods](TESTING.md#first-dspark-run-on-one-mi210). Exact warmups and outputs, rejection recovery, positive counters and separate replay |
| P1 · P12 concurrency | Correctness, MI210 | Four-user screen available. No verified curve | [Measure overlapping cohorts](REVIEW-RUNBOOK.md#traffic-and-profiling) at 1/2/4/16 and context controls, three then five repeats |
| P1 · P13 mixed service | P12 capacity and telemetry | Replay rejects starvation and restart | [Stagger requests](REVIEW-RUNBOOK.md#traffic-and-profiling). Confirm overlap, parity and zero interruptions with memory evidence |
| P1 · P15 grouped experts | P01–04, E trace on MI210 | Historical 23.06% decode. Source repeat already present. Narrower tile compiled | [Check bits then time](REVIEW-RUNBOOK.md#traffic-and-profiling) at fixed waves. Require matched untraced improvement |
| P1 · P16 prefill | E, MI210 | Historical TTFT 0.665 s. Prefill replay unverified | [Profile six lengths](REVIEW-RUNBOOK.md#traffic-and-profiling). Separate cold and warm time and demonstrate executed replay before changing capture |
| P1 · P17 attention | P01, P03, E and counters | Historical 6.25% summed time. Traffic bottleneck unproven | [Verify references](REVIEW-RUNBOOK.md#traffic-and-profiling) then measure page costs and end-to-end headroom before tuning |
| P1 · Mini KV storage | BF16 control, per-token per-head INT8 storage with fused BF16 conversion | Backend currently accepts BF16 only | Tune on short fixtures and compare accuracy, decode, cached TTFT and HBM at 4K and 256K. Defer further [1M testing](REVIEW-RUNBOOK.md#mini-kv-capacity) until long prefill or cache capacity materially improves |
| P1 · P20 Ergo components | A1, Q0–Q2, MI210 | MXFP4 metadata, bounded samples and synthetic fixtures. No serving | [Check routed and shared stages](REVIEW-RUNBOOK.md#small-and-ergo). Require calibrated intermediate results for each format |
| P1 · P21 tool contract | Installed parser and Mini | Synthetic and tokenizer-only checks pass. Constraint guarantee unverified | [Run four choices](REVIEW-RUNBOOK.md#mini-correctness). Require raw/parsed agreement and contract-correct stops |

## Optional scope

| Priority and outcome | Dependency and input | Evidence | Next check and completion |
|---|---|---|---|
| P2 · P07 stock TP2 | Two verified dies | Old PCIe IPC failure. No 10.1 reproduction | [Verify transport](REVIEW-RUNBOOK.md#two-dies-and-mi250), both rank sums and actual startup. P22 fusion closed for non-adjacency |
| P2 · P18 MI250 | P07, package inventory | Synthetic same-card fixtures only | [Compare two replicas with TP2](REVIEW-RUNBOOK.md#two-dies-and-mi250) on the same dies with parity, capacity and aggregate results |
| P2 · P19 Small TP8 | Local snapshot and eight dies | Estimated 56.5–72.0 GiB per rank. Synthetic loader passed | [Measure all ranks](REVIEW-RUNBOOK.md#small-and-ergo), verify every shard and pass single/mixed tokens with deltas below 0.10 |
| P2 · A6 dense and legacy options | Supported operation, explicit scope and rights | Earlier single-row and packed variants include negative results. No grouped Petit claim | [Use the ranked queue](README.md#candidate-queue-to-prepare-in-a6). Require matched parity and fallback before adoption. |
