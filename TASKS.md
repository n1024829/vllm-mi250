# Open work

## Next steps after the 14–15 December 2026 MI210 run

**Next comparison — DSpark with and without [fusion A](MINI-FUSION.md#combined-dspark-diagnostic) on the [12 application prompts](configs/dspark-workloads.json).** DSpark alone achieved [1.60× and 1.50× paired end-to-end speedups](README.md#application-prompts) at one and two clients. All 384 request pairs matched on output IDs and stops. Four prompts reached their output caps. On the two fixed prompts, A improved DSpark decode by 4.43% against a fresh control.

The 24 jobs passed across two runs based on `16eb9e8`. In the first two-client job, a server log grew after hashing. The [driver](scripts/dspark_pair.py) now waits for inherited writers to close. The retry rechecked 19 prerequisites and completed the three affected jobs. The reported timings exclude the failed attempt. Separate profiles recorded 127 ordinary target replays versus 24 target and 23 live draft replays with DSpark for the same 127 tokens after the first.

### Desktop work completed

The 15 December checkout passed **955 CPU tests and three subtests**, plus **126 draft CPU tests**. The earlier extracted Mini package passed **895 CPU tests and three subtests**. Its inventory excludes 27 DFlash tests. Both plugin profiles passed compatibility checks against 3,745 pinned vLLM files. Rebuilding from the earlier source distribution reproduced both wheel and site hashes offline.

- [Small DSpark](SMALL-DSPARK.md#numerical-investigation) and [Ergo DSpark](ERGO-DSPARK.md#numerical-investigation) used verified drafts with synthetic target inputs. The original Small TP8 path missed three of 42 proposals. Ordered reductions, explicit attention and a joint recurrent projection recovered exact CPU traces. Compensated Ergo attention matched the independent rounded FP64 reference on both fixtures, including the one where the original implementations disagreed on nine proposals. Neither probe measures target acceptance.
- [Small fusion](SMALL-FUSION.md) passed 96 simulated rank cases. The [Tiny Ergo CPU investigation](ERGO-CPU.md) reproduced the historical error summaries and eliminated all 120 predicted MLP differences in its corrected replay. The [Triton interpreter](ERGO-EXACT.md) matched all 676,096 BF16 words on 139 selected rows. The 16 new gfx90a code objects compiled twice with identical hashes. The earlier experiments produced 74 offline objects including controls and launch variants.

- The [24-job queue](prompts/dspark-handoff.md#offline-queue-preparation) keeps all 18 fixed checks including eager, runs four graph-only workload jobs and captures two independent graph profiles. The Linux rehearsal used all 12 locked inputs, a Docker argument recorder and synthetic engines. All 288 paired batches across 16 starts passed, including 384 per-request comparisons. All four workload exports and both profile exports verified. The supervisor rehearsal rejected changed evidence, synthetic device admission, missing protection and insufficient time.
- The original 28-job plan also passed a separate offline rehearsal. Its workload comparisons still require matching eager evidence. The shorter plan checks ordinary versus DSpark graph outputs and stops across repeats and client counts. It cannot detect a graph error shared by both methods. Reserve realistic eager comparisons for investigating discrepancies.
- Both wheels were rebuilt offline from the [local plugin](plugin/cdna2_inkling) and [Mini parity attention](plugin/profiles/mini_parity/ops/attention.py). The 22 backend modules in each matched their previous source digests after normalising line endings. Both wheels and the extracted package carry the [backend notice](licenses/NOTICE.txt) and [Apache licence](licenses/LICENSE-2.0.txt). Keep the private token file and run evidence outside Git.
- The [native verifier](scripts/dspark_native_proof.py) matches scheduler submissions and returns, worker execution, streamed token slices, stops and counters. The [rehearsal](DSPARK-DESKTOP.md#native-workload-rehearsal) used all 12 locked inputs, with three and five repeats at concurrency 1/2 in eager and graph and 4/16 in eager. Outputs, device events and timings were synthetic. All 16 injected failures prevented a paired result.
- The [response comparison](prompts/parallel-cpu/results/A-responses.md) matched 54 requests across two builds. With `reserve64`, all 54 completed without calls. Only 3/18 disabled-tool answers contained the expected symbol, compared with 18/18 exact direct answers. Raising the limit from 192 to 512 changed no disabled-tool outputs. Review visible answers privately against the blinded rubric before changing policy.
- The [experimental prefill guard](prompts/parallel-cpu/results/E-prefill.md) now checks every attention entry. Contradictory 512/511 metadata selects the grouped fallback in both orders. The kernel still needs a device test.

### Before the next authorised MI210 session

1. **Review the prepared queue and obtain fresh authorisation.** Verify the [archive, private inputs and native plan](prompts/dspark-handoff.md#follow-up-jobs-inside-the-supervised-image) against the reviewed digests. Use `--graph-only` for the plan, rehearsal and both supervised services. Check the time and transfer limits and independent shutdown protection before any start. The 24 job timeouts total 10 h 08 min before overhead. Earlier protection records have expired.
2. **Obtain the [independent reference](prompts/parallel-cpu/results/B-reference.md)** in parallel. The current four prompts need 19 full-vocabulary teacher rows, exact continuations and a separate greedy trace. Authenticate the producer, reviewer, calibration, scores and hashes. The local checker can establish consistency only.

### Device order when authorised

1. Verify both staged sites against the intended checkout and rerun `proof-v2` on one MI210. Require the five original controls, both 14/14 model suites, ordinary gates and smoke → eager → graph on that same build. Keep `reserve64` restricted to the three ordinary validation jobs. Keep speculative prefix caching off.
2. Jobs 19–22 compare ordinary and DSpark graph decode on all 12 native workloads. Run three repeats at concurrency 1 then 2, followed by five fresh repeats at 1 then 2. Check `graph_only: true` in each workload report and status detail. Require matching output IDs and stops, verified live replay, recovery, usage and per-position counters. Report truncations separately from completed answers, alongside first token, total latency, throughput and sampled HBM. Four and sixteen clients remain deferred.
3. [Profile ordinary and DSpark graph decode separately](prompts/dspark-handoff.md#separate-graph-decode-profiles) on the same Mini parity build. Jobs 23 and 24 each have a fresh engine and 30 minutes. Compare the same 127 emitted decode tokens at concurrency one. Reconcile width-one and width-eight FULL counts, live draft replay, retired work and acceptance. Check kernel shares and gaps before prioritising optimisation. Keep traced timings out of the benchmark.
4. Repeat the [scheduler scan](prompts/parallel-cpu/results/D-scheduler.md) separately in order 512 → 4,096 → 2,048 → 8,192. At 8K input, 4,096 saved 734 ms to first token over 512. Capture actual start IDs and effective settings. Recheck application cases and the fixed benchmark before adopting a budget.
5. After serial correctness, consider the isolated [4K speculative cache probe](prompts/dspark-handoff.md#isolated-cache-probe). Keep [256K fixed-target scoring](prompts/parallel-cpu/results/G-context.md) on ordinary BF16 with a tested budget above 512 and retention interval 16,384. Both builds retrieved all four codes but differed on all 18 streams. Compare identical forced prefixes cold and reused.
6. Compare [fusion A with DSpark](MINI-FUSION.md#combined-dspark-diagnostic) against a fresh DSpark control on the same 12 prompts at one and two clients. Screen [paired prefill](MINI-PREFILL.md) separately at 512 and the 256-row tail with planner cost. Require independent accuracy and matched end-to-end evidence before promotion.

Leave 1M and DFlash2 paused. Small and Ergo remain outside the Mini hardware queue. MI250 still needs transport and two-die validation. No production profile qualifies yet.

[Earlier findings](REVIEW.md) · [Commands](REVIEW-RUNBOOK.md) · [Acceptance rules](TESTING.md#test-levels) · [Original plan](README.md#phase-a--finish-before-renting)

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
| P1 · P15 grouped experts | P01–04, MI210 | [Ordinary graph decode](MINI-FUSION.md#combined-dspark-diagnostic) gained 7.38% with A and 2.91% with B on fixed prompts | Check A with DSpark on the application prompts. Keep B separate |
| P1 · P16 prefill | Parity control and paired wheel, MI210 | [Offline checks](MINI-PREFILL.md) found weight reuse and increased register use | Check 511/512/513 boundaries and require at least 5% paired TTFT gain at 1,024 and 3,840 with no median decode loss |
| P1 · P17 attention | P01, P03, E and counters | Historical 6.25% summed time. Traffic bottleneck unproven | [Verify references](REVIEW-RUNBOOK.md#traffic-and-profiling) then measure page costs and end-to-end headroom before tuning |
| P1 · Mini KV storage | BF16 control, per-token per-head INT8 storage with fused BF16 conversion | Backend currently accepts BF16 only | Tune on short fixtures and compare accuracy, decode, cached TTFT and HBM at 4K and 256K. Defer further [1M testing](REVIEW-RUNBOOK.md#mini-kv-capacity) until long prefill or cache capacity materially improves |
| P20 Ergo components | A1, Q0–Q2, MI210 | [CPU controls](ERGO-CPU.md) implicate shared-up accumulation and routed RMS rounding | Compare the [ordered kernels](ERGO-EXACT.md) with the original on device, recording coordinates on the fixed cases and unseen rows before timing. [Draft attention](ERGO-DSPARK.md) still needs representative target inputs |
| P1 · P21 tool contract | Installed parser and Mini | Four choices passed with the opt-in reserve. Held-out replies made zero calls, with 15 symbol omissions | Use the [blinded review rubric](prompts/parallel-cpu/results/A-responses.md#replay-and-review). Keep answer quality separate from call compliance |

## Optional scope

| Priority and outcome | Dependency and input | Evidence | Next check and completion |
|---|---|---|---|
| P2 · P07 stock TP2 | Two verified dies | Old PCIe IPC failure. No 10.1 reproduction | [Verify transport](REVIEW-RUNBOOK.md#two-dies-and-mi250), both rank sums and actual startup. P22 fusion closed for non-adjacency |
| P2 · P18 MI250 | P07, package inventory | Synthetic same-card fixtures only | [Compare two replicas with TP2](REVIEW-RUNBOOK.md#two-dies-and-mi250) on the same dies with parity, capacity and aggregate results |
| P2 · P19 Small TP8 | Local snapshot and eight dies per replica | [Draft-aware sizing](SMALL-DSPARK.md) leaves 8.71 GiB per die within a 92% budget for four total users at synchronous 512, before runtime costs | [Measure all ranks](REVIEW-RUNBOOK.md#small-and-ergo), verify every shard and pass ordinary single/mixed tokens with deltas below 0.10 before separate draft and fusion comparisons |
| P2 · A6 dense and legacy options | Supported operation, explicit scope and rights | Earlier single-row and packed variants include negative results. No grouped Petit claim | [Use the ranked queue](README.md#candidate-queue-to-prepare-in-a6). Require matched parity and fallback before adoption. |
