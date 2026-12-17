# Mini on one MI210 · 16–17 December 2026

**Prioritise packing both NVFP4 expert projections.** Against fresh seven-proposal DSpark controls, this raised paired decode speed by **23.11% with one client** and **28.45% with two**. End-to-end throughput rose **18.26% and 23.57%**. It was the strongest change tested at both concurrency levels. First-token latency varied with launch order, especially at two clients.

The fastest one-client configuration added BF16 projection tuning. It reached **80.45 decode tokens/s**, with a 26.57% paired gain and a 4.38% first-token penalty. The two-client combination missed the deadline. Keep the simpler packed implementation as the lead candidate. Leave serving defaults unchanged.

The [35-job plan](MI210-PLAN-1216.md#job-ledger) is closed. **All 18 mandatory checks passed on the original package.** That package recorded 25 passes, seven failures and three blocked jobs. Separate diagnostics recovered every failed or blocked objective, including all eight optional diagnostics across the session. No single package passed all 35. The changes remain experimental.

## Application results

C1 means one client and C2 means two concurrent clients. Each line compares the named change with its own fresh control. Both arms ran graph decode with seven bundled DSpark proposals, prefix caching off, on the same retained gfx90a GPU. W13 is the combined gate and up projection. W2 is the expert down projection. The controller down projection is a separate operation.

| Candidate | Clients | Median decode tokens/s, control → candidate | Paired decode | Throughput | Total time | First token |
|---|---:|---:|---:|---:|---:|---:|
| NVFP4 packed W13 | 1 | 63.20 → 71.80 | +13.65% | +11.31% | −10.16% | −1.76% |
| NVFP4 packed W13 | 2 | 52.04 → 56.95 | +14.32% | +12.26% | −10.91% | −0.84% |
| **NVFP4 packed W13 and W2** | **1** | **63.32 → 77.93** | **+23.11%** | **+18.26%** | **−15.44%** | −2.28% |
| **NVFP4 packed W13 and W2** | **2** | **50.34 → 66.42** | **+28.45%** | **+23.57%** | **−19.05%** | −7.99% |
| BF16 projections | 1 | 63.60 → 65.39 | +2.71% | +1.91% | −1.87% | +1.62% |
| BF16 projections, corrected | 2 | 52.60 → 51.16 | +1.91% | +0.74% | −0.36% | +6.09% |
| Controller `ahead128` | 1 | 63.17 → 65.49 | +3.40% | +3.24% | −3.13% | +0.58% |
| Controller `ahead128` | 2 | 52.33 → 53.88 | +2.88% | +2.68% | −2.51% | −1.33% |
| Packed W13 and W2 plus BF16 | 1 | 63.56 → 80.45 | +26.57% | +19.85% | −16.56% | +4.38% |
| Packed W13 and W2 plus BF16 | 2 | Unmeasured | — | — | — | — |

The percentages use the median of matched candidate/control ratios. For time, a negative change is better. The two rates on each line are separate medians. Dividing them can give a different answer, even a different sign. For example, two-client BF16 had lower standalone median decode and throughput, despite slightly positive paired medians. Its throughput effect changed from +0.74% to −1.04% across orders. Its first-token penalty was present in both orders. There is little case for enabling it alone.

### How much confidence to place in the gains

- Each comparison used four fresh engine starts in control, candidate, candidate, control order. Each start ran the [12 tasks](configs/dspark-workloads.json), including two held out, three times. Each comparison covers 72 matched requests, giving 72 C1 or 36 C2 paired batches. C2 uses the batch median for request metrics and aggregate throughput. Decode excludes the first token. Total time includes stream closure.
- All **648 paired requests** across nine comparisons matched output IDs, stopping behaviour and draft counters. Checks covered engine identity, dispatch, native proof v3, graph use and recovery. The corresponding timed starts used no route instrumentation. Each matched arm generated 6,600 tokens. In each trial 24 of 72 requests hit their length limit on both sides. These results do not establish answer completeness.
- The packed pair improved C1 decode by 22.3% and 23.8% in the two orders. C2 improved by 31.1% and 24.2%. Both orders also improved throughput. First-token time changed by −3.6% and +0.6% at C1, then −26.6% and +20.3% at C2. A reliable first-token benefit remains unproven.
- Resampling intact workload cohorts 2,000 times gave descriptive 95% ranges of **+22.8% to +23.5%** for C1 packed decode and **+22.7% to +35.8%** for C2. The throughput ranges were +17.0% to +20.1% at C1 and +14.6% to +29.2% at C2. Only 12 and six distinct cohorts contributed. C2 had just 12 fully uncapped batch pairs. Its natural-only and cap-containing decode gains were 41.1% and 26.2%. The sample is small and all timings come from one boot.
- Peak application HBM changes were small. Differences in arm medians ranged from about −28 to +14 MiB. Sampling once per second includes startup and may miss spikes. No increase in supported concurrency follows from these results.
- The combined candidate won both C1 decode orders but also worsened first-token latency in both. There was no direct paired comparison with packing alone. Do not add percentages across trials or multiply them by historical DSpark gains.

### What changed in the expert path

The two original instrumented captures each covered 36 requests. C1 produced 1,131 included eight-row verifier calls. C2 produced 478 eight-row and 314 sixteen-row calls. C2 continued using eight-row graphs when only one request remained live. With 44 NVFP4 visits and four MXFP8 visits per call, NVFP4 was the larger opportunity. Mean active NVFP4 experts rose from about 28.4 at width eight to 43.8 at width sixteen. Same-expert pairs covered roughly 71% and 79% of assignments.

The [grouped verifier](MINI-VERIFIER.md) checked real weights, synthetic inputs, all 2,304 output columns and changed and restored routes. Selection pooled live visit counts across five patterns at each width. Every pattern had to pass bit checks. Eligibility required at least 3% lower weighted time, at least ten weighted wins out of 15 and no pattern above 1.03× control, even when it received zero votes.

| NVFP4 variant | Weighted time change at 8 rows | At 16 rows |
|---|---:|---:|
| Packed W13 only | −25.25% | −26.20% |
| Packed W2 only | −14.90% | −15.75% |
| Packed W13 and W2 together, separate trial | −42.56% | −43.59% |
| Shared planner | +19.27% | +19.03% |
| Thin tile | +27.16% | +26.82% |
| Thin 64 | +61.84% | +61.55% |

W13 won the first selection at both widths. The separate combined arm won 15/15 weighted rotations at each width. Keep MXFP8 on the current application control. The shared planner and thin variants also lost there. The separate 96-fixture sensitivity study preserved all six original group rankings. It did not vote in the selector or test the later combined arm.

## Fixed admission and ordinary correctness

The original run used `--reserve64-zero --short-eager --seven-hour` and the reviewed archive `c37a76331462a21007094b2fd2f06e66e64fe044489a826df8c778dedc9f57a8`. The original control site and sealed input identities remained unchanged in the performance diagnostics. The response repair used a different isolated site.

The original package passed 226 runtime CPU cases, registration, ten attention witnesses, 17 GPU cases and 367 architecture cases. The 14 graph and 11 eager model cases passed. The graph suite included long responses and the four tool choices. Eager covered parity. All 16 score comparisons stayed below 0.02, with a maximum gap of 0.000007749. The worst isolation gap was 0.000004053 against 0.10, including the 512-token chunk check. Eager, graph and unsplit replays reported no first divergence at positions 2, 5 or 6 and no score failures.

### Fixed DSpark reference

This workload compares ordinary decoding with seven-proposal DSpark on two fixed prompts. Each start used three warmups and five measured 1,024-input, 128-output requests. The table gives ordinary → DSpark medians and the paired decode speedup. These rates answer a different question from the 12-task candidate comparisons.

| Mode | Decode tokens/s | Paired speedup | First token ms | Total seconds | Peak GiB |
|---|---:|---:|---:|---:|---:|
| Eager | 4.31 → 22.96 | 5.526× | 675.7 → 678.1 | 30.137 → 6.213 | 59.795 → 59.887 |
| Decode graph | 35.30 → 111.97 | 3.173× | 676.9 → 678.5 | 4.279 → 1.818 | 59.781 → 60.095 |

Smoke, both slot orders, recovery on four starts per mode, all six warmup pairs and ten timed pairs per mode passed. Eager and graph outputs agreed. The two ordinary graph starts each recorded 635 width-one FULL replays. DSpark recorded 120 and 105 width-eight FULL replays, matching the exact measured target submissions. Live serial proposals were tracked separately from target replays, including 23 and 20 per measured request on the two DSpark starts. No live graph fallback invalidated the measurement.

| Workload per matched arm | Accepted / proposed | Accepted per step | Accepted counts by draft position 1–7 |
|---|---:|---:|---|
| Fixed, each mode | 1,065 / 1,505 (70.76%) | 4.953 | 215, 195, 140, 135, 130, 125, 125 |
| Application, each comparison | 4,386 / 15,834 (27.70%) | 1.939 | 1,434, 1,032, 756, 486, 318, 222, 138 |

The denominators by position are 215 and 2,262 steps respectively. All proposals were verified. The lower application acceptance helps explain why the fixed test is a poor forecast of application speed.

## Component results and regressions

**Both requested loaders passed.** Each of `packed16` and `exact16` covered 28 cases with 131,072 FP16 unpack words, all 2,304 BF16 columns, distinct executable code, launch symbols and denormal checks. Twelve cases per loader timed candidates against controls across W13 and W2. The other 16 checked fallbacks. Each measured case ran 20 alternating blocks of ten launches per arm. All twelve won in both orders. Median paired control/candidate speedups were **1.668×** and **1.655×**, respectively. Taking the median of the individual case time reductions gives 39.85% and 39.57%. The speedup ranges were 1.023–1.925× and 1.016–1.699×. The separate controls do not establish a head-to-head winner.

**The [loop controller](MINI-LOOP.md) has a large local gain and a small application gain.** All 16 cases checked exact BF16 output, guards, changed inputs and weights, restoration and dispatch. The 48 locked matrices supplied reused and rotating graphs. Each graph made 12 calls, with 20 replays per arm. `ahead128` won 320/320 comparisons against deployed control, with a median 2.436× speedup and 1.826× against the tuned reference in its 12 applicable cases. At three streams with rotating weights the eight-row control fell from 60.88 to 23.83 µs per call. The sixteen-row case fell from 61.61 to 25.14 µs. `pipe128` and `lanes256` reached 1.922× and 1.409× against deployed control. One `lanes256` case lost to the tuned reference.

**Projection rotation** selected 8 of 11 BF16 shapes at width eight and 9 of 11 at width sixteen. The one-row negative control selected none. The reuse and rotation winners differed on three, two and two shapes respectively. A component winner must also occur in the actual application. One synthetic 96 × 2,304 projection failed that test.

**The [prefill study](MINI-PREFETCH.md) passed 18 comparisons over 216 alternating pairs.** The fastest NVFP4 variant at 512 tokens used pairing and integer decoding, cutting time by 49.19%. At 256 tokens the single-tile integer and lookahead variant cut time by 45.02%. MXFP8 pairing alone saved 23.61% and 6.61%. Adding lookahead to an already paired kernel regressed NVFP4 by 2.75% and 1.35%, and MXFP8 by 3.69% and 0.94%, respectively. Seven variant families improved both lengths in both orders. These are seeded component sequences, excluding routing, nonlinearities and model execution. Real-prompt prefill and first-token gains remain unmeasured.

**The additional loader study** used 16 banks, 8,153,726,976 decoded words, 336 changed and restored layer-route checks, and 816 grouped arm records. It passed all 80 comparisons over 1,600 paired blocks. On 37 of 40 shape, route and baseline combinations the candidate won both launch orders under both fixed and rotating banks. Three were mixed. With rotating banks the MXFP8 signed truncation variant reached 1.130× for W13 and 1.101× for W2 against control. NVFP4 normal decoding reached 1.543× and 1.844× against control, but only 1.004× and 1.006× against `packed16`. Leave the latter substitution low priority. This isolated study used a different compiler from the original loader comparison.

## Failures, repairs and limits

| Evidence | Diagnosis and outcome |
|---|---|
| Explicit zero response | The original no-call tool case emitted a raw CALL at generated offset 1. TEXT first appeared at 28. The parser returned zero calls. Receipt validation correctly failed despite a successful process exit. The isolated fix carried the explicit-zero and no-call condition to the worker, masked CALL and required TEXT after generated MODEL. It left enabled tools and positive budgets alone. |
| Fresh response check | On the changed build, two fresh graph arms each ran 14 requests, with 1,884 and 1,872 width-one FULL replays. Five controls and seven positive budgets matched. Both zero cases reached TEXT at offset 1, produced no reasoning or calls and stopped naturally after 37 and 88 tokens. JSON matched. The answer included the case-sensitive symbol `He` with extra text. Private review found conditional and negative tool mentions without an affirmative claim of use. This establishes the framing result only. |
| Expert verifier, sensitivity, loaders and controller | A desktop Triton 3.9.0 requirement conflicted with the pinned stock device runtime at 3.8.0. Two loaders finished execution but failed receipt validation. Their first timings were excluded. The repair checked 3.8.0 explicitly on the stock paths and kept 3.9.0 on the desktop paths. The verifier and sensitivity checks, both blocked application trials, both loaders and the controller then passed. |
| Prefill | The stock runtime failed the compiler requirement. The isolated 3.9.0 retry then rejected the first executable digest. Desktop reproduction identified an extra JIT pointer-range hint. Matching the reviewed specialisation restored 88/88 desktop executable checks. Both device sizes then passed their original locks. The failing guest digest itself was unavailable. |
| BF16 C2 | The first trial saw 16 of 17 declared keys, with no unexpected key. The missing 96-column case assumed 24 query heads × four taps. Dynamic K/V uses eight KV heads × four taps, giving 32 columns. The repair authenticated the original failure, retained the synthetic measurement and removed only the unreachable application key. C2 passed all 16 live keys. C1 was left untouched. |
| Extended loader study | A second interpreter lost the verified compiler bindings and LLVM reported duplicate option registration. Desktop tests reproduced the error. Binding Triton and its AMD code generator before vLLM in a single interpreter resolved it while preserving all executable and numerical checks. The specific interposing guest library remains uncertain. |
| Combined C2 | C1 ended at 04:49:33 UTC. C2 needed to start strictly before 04:48:30 for the full 3,300 seconds plus 90 seconds of margin. The queue refused it. No timing, shortened benchmark or inferred result was substituted. |

The user requested a narrower retest after the fresh response result. The repeat closed during architecture. Later diagnostics authenticated the original raw gates, routes and applicable prerequisite measurements as external inputs. They used new timed controls for every application comparison. This avoided rerunning unrelated checks but leaves extra uncertainty about interactions across the repaired components. In particular the response patch was isolated from the measured expert builds. No merged serving package, independent accuracy score, longer-context capacity or release qualification follows.

## Time and shutdown

The user extended the original seven-hour allowance on the same boot to 07:00 UTC on 17 December. The last 75 minutes stayed reserved. Only one retained MI210 was started. WiLine recorded a successful graceful stop at 04:58 UTC. Fleet refresh, instance details, address and root volume were checked independently. The one-boot fallback was unused and its exception expired. No further start is authorised.

| Clock | Observed |
|---|---:|
| Setup through first job | 25 min 15 s |
| Original 18 mandatory jobs | 86 min 48 s |
| Separate original zero diagnostic | 3 min 35 s |
| Elapsed through graph admission, including gaps | 1 h 55 min 44 s |
| Original admission forecast | 2 h 18 min 07 s |
| Nine measured application comparisons, including fresh starts | 5 h 08 min 12 s |
| Setup through verified shutdown, rounded outwards | 9 h 07 min |
| Conservative machine reservation | 8 h 51 min |
| Estimated project balance | **16 h 51 min** |

The first admission finished 22 min 23 s earlier than forecast. The original plan forecast 5 h 18 min for a clean 35-job run. The extended session also covered failed attempts, repairs and seven additional measured application comparisons. It is unsuitable as a like-for-like timing replay.

Jobs 3, 4, 10 and 16 took 409.3, 214.5, 467.8 and 499.5 seconds. The changed response prefix used 587.6 seconds for repeated prerequisites and 222.7 seconds for the corrected job. The shorter eager coverage avoided repeating the graph-only long-response cases. There was no paired full-eager run to measure that saving directly.

[Startup accounting](MI210-ADMISSION.md) found 2,374.9 seconds to health across 19 original admission starts, 45.6% of the mandatory clocks. Including route captures, 21 audited starts spent 3,123.2 seconds reaching health, 58.1% of their respective job times. These durations overlap the job totals. The fixed smoke and timing jobs consumed 2,184.1 seconds, including 1,140.4 seconds to health and 439.9 seconds of measured streams. Profile readiness before estimating how much time can be saved.

The checkpoint pilot measured whole, eight-reader, eight-reader, whole in 17.690, 3.767, 3.863 and 18.150 seconds. Authenticated index construction took 33.544 seconds. After the first whole read, two additional reads would cover the index premium at these warm-host rates. Nine repeats would save a modelled 111.3 seconds. All normal verification remained active. Cold reads, immutable snapshot binding and corruption tests remain necessary.

The ledger charges 531 minutes from 20:08 on 16 December to 04:59 on 17 December, against 1,542 minutes available. This leaves 1,011 minutes of the 75-hour project allowance. At shutdown the provider's 44.3 posted compute hours ran only through 15 December. The ledger estimate remains provisional until later usage posts.

## Next work

1. **Desktop first.** Consolidate the tested packed W13 and W2 changes behind an opt-in switch. Derive reachable shapes from the pinned topology, bind real compiler versions before the first expensive job and add the zero-budget, ABI, JIT and dispatch failures as regression fixtures. Keep numerical, replay and receipt checks intact.
2. **Reduce setup cost on CPU.** Separate import, checkpoint, graph capture and service readiness clocks. Test authenticated parallel reads against cold and corrupted inputs. Keep the original five route patterns and use the 96 sensitivity fixtures as a separate check.
3. **Pause Mini GPU testing for several weeks.** At the next separately authorised session, run a fresh full admission on a frozen candidate. Compare packed W13 and W2 directly with packing plus `ahead128` on C1 and C2. Replicate both orders and inspect first-token tails, capped responses and memory before larger concurrency. Give the BF16 combination lower priority unless its latency regression is resolved.
4. Qualify any prefill winner on real prompts with checkpoint parity and decode regression tests. Obtain independent scores and blind response review before a serving decision.

The private run directory holds the original failures, per-job ledger, verified exports, offline repairs, paired tables and shutdown record. No raw prompts, credentials or weights belong in this summary.
