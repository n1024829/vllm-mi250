# Reducing Mini admission and repeat time on one MI210

## Measured on 16–17 December

The original package completed the 18 mandatory jobs in **5,208.1 seconds**. With 1,515.4 seconds of setup, 214.5 seconds for the separate failed zero diagnostic and 5.7 seconds of gaps, graph admission finished at **T+1:55:44**, 22 min 23 s before forecast. The response repair used 587.6 seconds for three fresh prerequisites and 222.7 seconds for its own comparison. It closed during the subsequent architecture repeat. Later diagnostics authenticated the original raw inputs and used fresh timed controls. They cannot certify a merged build.

Across 19 original admission server starts, readiness accounted for 2,374.9 seconds. Adding two route captures gives 3,123.2 seconds across 21 starts. Readiness overlaps JUnit and job wall clocks. The host pilot measured a 17.920 s whole-shard median and a 3.815 s eight-reader median after an authenticated 33.544 s index. Two repeats cover that premium at the observed rates. Keep initial SHA verification, snapshot binding and corruption rejection. Actual session savings from the pilot were zero.

See the [time breakdown and limitations](MI210-RESULTS-1216.md#time-and-shutdown) and [private timing analysis](runs/wiline-mi210-20261216T195200Z-seven/overhead/OVERHEAD.md).

## Original CPU forecast

16 December 2026 · [Original plan](MI210-PLAN-1216.md) · [Offline replay](runs/admission-1216/final/summary.json)

**Keep every core comparison and use one admission for the [seven-hour run](runs/mi210-seven-1216/final/seven.json).** The first 27 jobs and their deadlines stay unchanged. Two host checks now measure readiness and the cost of verifying the same bytes on the rented machine. Both run outside application measurements. No new GPU measurements were made.

The [new replay](runs/mi210-seven-1216/final/schedule.json) budgets **5:18:29** including setup, eight extra checks and ten minutes for cleanup. Of the extra 51:46, the two host checks account for 2:05. In the slower replay only these two extras fit. Shut down as soon as useful work is complete. The pinned [admission analysis](runs/admission-1216/final/summary.json) below uses the earlier 27-job prefix, so additions are charged separately.

## Where the time goes

The [routine forecast](runs/mi210-loop-1216/final/schedule.json) gives **1:40:07 for jobs 1–19**, plus 38 minutes for setup. Of those jobs, 1:32:07 is mandatory and eight minutes is the independent zero-budget comparison. The current forecast already credits 22 minutes for graph response probes and the shorter eager suite. The graph suite still runs all 33 long responses. Counting this saving twice would understate the budget.

| Routine jobs | Planning time | Why keep them |
|---|---:|---|
| Runtime and registration | 3:12 | Exact image, CPU compiler suite and backend discovery on this host |
| Response reference and zero policy | 15:26 | Two different processors, 14 requests each. The second is independent and requested for this run. |
| Witness, device and architecture | 11:26 | The architecture suite already excludes the ten witness cases. Brief kernels can fall between telemetry samples. |
| Three traces, checks and chunking | 14:20 | Distinguish graph, eager, unsplit and chunk-boundary errors. All three CPU trace checks together cost 22 seconds. |
| Model graph and eager | 19:14 | Four fresh servers spanning both execution modes and both cache settings. Routine checks 14 graph and 11 eager cases. |
| Fixed DSpark smoke, eager and graph | 36:29 | Smoke tests startup and recovery. Fresh paired measurements establish eager and graph agreement for the application trials. |

Across the [13 December](runs/wiline-mi210-20261213T222801Z-overnight/b3/exports/final.zip), [14 December](runs/wiline-mi210-20261214T200755Z-native/b0/exports/final.zip) and [15 December](runs/wiline-mi210-20261215T203532Z-overnight/b0/exports/final.zip) starts, the same 18 job names occupied 112:05, 108:30 and 108:08. These older attempts used different builds and coverage. The audit uses one complete set per attempt, excludes unrelated jobs between gates and never transfers a pass.

**The biggest measured block outside requests is in the ten fixed server starts.** On 15–16 December they took 2,189.8 s. The figures below use the individual stream clocks inside each job. They exclude setup outside the job and round independently.

| Job | Wall seconds | Warmup streams | Test streams | Outside both |
|---|---:|---:|---:|---:|
| Smoke | 351.4 | 0 | 36.9 | 314.5 |
| Eager | 1,112.4 | 224.7 | 370.5 | 517.2 |
| Graph | 726.0 | 36.6 | 60.8 | 628.6 |
| Total | 2,189.8 | 261.3 | 468.2 | **1,460.3** |

The 24 min 20 s outside these streams includes verification, startup, recovery requests, graph-log waits and shutdown. Only 431.3 s went to the 40 timed requests. Approximately 858 s of the ten server sampling windows showed under 1 GiB HBM in use. This is a clue about setup and teardown. Sampling cannot distinguish imports, compilation, I/O, subprocess cleanup or short kernels. Those 858 s overlap the table. The recoverable fraction is unknown. The old public exports omit the existing private `startup.json` and per-test JUnit times.

## Highest-value changes to test

### 1. Measure fresh startup and remove repeated preparation

The [server](cdna2/serve.py) already records process launch to successful health check. **Job 28** runs the [read-only timing tool](scripts/mi210/startup_audit.py) over completed jobs through the controller. It checks the records again before export. Only counts, elapsed times and aggregate readiness times for successful jobs leave the private tree. Compare `measurements.startup-audit.startup_by_job` with overall job durations. Missing or invalid evidence for a passing server job fails the diagnostic. No engine is started. Use the following standalone command only on a closed private attempt if a separate review is needed.

```bash
python3 -B scripts/mi210/startup_audit.py "$closed_attempt"
```

Compare readiness with job elapsed time, the first HBM sample and private JUnit case durations. Look at the slowest architecture tests before changing the suite. For the fixed jobs, the first sampler began about 21 seconds after each job started. That interval includes checkpoint verification and other work before the first engine. It cannot all be charged to hashing.

If readiness dominates, profile one untimed startup. Test staging immutable Python dependencies from the locked image and preparing CPU-only fixtures once. Keep the stock image, source and wheel digests, registration checks and worker identities fixed. Retain a new process, GPU context, cache policy, warmups, recovery, log window and engine ID for each timed start. The [application driver](scripts/dspark_device.py) deliberately gives each engine a fresh compiler cache. Do not share compilation or prefix caches between timed arms. Test any launcher change symmetrically on both controls before using it for comparisons.

| Scope with both expert trials eligible | Server starts | Repeat target scans | Bytes read for repeat scans |
|---|---:|---:|---:|
| Jobs 1–19 | 20 | 9 | 175.7 GB |
| Focused 27, cumulative | 30 | 22 | 429.6 GB |
| Seven-hour 35, cumulative, excluding pilot | 30 | 23 | 449.1 GB |
| Full 37, cumulative | 40 | 33 | 644.4 GB |

The counts exclude the supervisor's initial full hash and the five extra scans in job 35. The sensitivity check adds one verification to the 27-job total. Each unselected expert comparison removes four starts and four scans. The two diagnostic servers use the admitted model. The controller reads only its pinned 48 matrices. The optional prefill component tests at 512 and 256 tokens each start nine isolated containers. A separate pilot could batch those into two processes, saving 16 container starts. Require identical seeds, independent allocations, matching JIT code, planner charge, before/after bit checks, five warmups and 12 alternating pairs per case. Check for order and cache effects against isolated launches before adopting that layout.

### 2. Verify the same bytes faster

The [CPU prototype](scripts/mi210/weight_recheck.py) verifies the locked 19,526,019,168-byte Mini shard with ordinary SHA-256 while computing an ordered index of 2,328 block digests from those same reads. Subsequent scans check every byte in parallel, including the short final block. The prototype rejects swapped blocks, same-size edits with restored modification time, truncation, extra bytes, changed identity during a scan and an incorrect initial digest.

| Desktop verification mode | Median seconds | Range across four samples |
|---|---:|---:|
| Existing whole-file SHA-256 | 11.28 | 11.04–11.51 |
| Two readers | 6.66 | 6.48–6.80 |
| Four readers | 3.55 | 3.52–3.65 |
| Eight readers | **2.56** | 2.45–2.71 |

[First run](runs/admission-1216/hash1/summary.json) and [second run](runs/admission-1216/hash2/summary.json) tested forward and reverse orders on the Windows desktop. Both produced the same index digest. Building the index took 21.53–22.31 s including the full SHA. Charging the incremental index cost once gives **67–69 s for admission and 178–184 s for the focused queue** at desktop speeds. The MI210 host's storage, page cache and CPU can change those savings substantially. This optimisation uses more CPU cores to shorten elapsed time while reading the same number of bytes.

**Job 35** repeats only the strongest desktop comparison. It runs last to isolate disk activity from GPU tests. A [desktop rehearsal of the five scans](runs/mi210-seven-1216/pilot/review.json) measured 23.00 s to authenticate and index the file. The four subsequent full scans took 11.79, 2.74, 2.76 and 11.68 s. The two middle scans used eight readers. The pinned ordered index digest matched the two earlier runs. This is a warm, repeated-read comparison. Keep the two orders separate when interpreting it. Neither the desktop result nor the rented host pilot changes admission.

Use the median whole-file time W, median parallel time P and indexed time I. For N repeats, estimate the net saving in seconds as `N × (W − P) − (I − W)`. Compare both orders individually, include the cost of building the index once and count actual repeat scans for selected trials. The pilot adds five separate scans, or 97.63 GB, on this run. If only one order wins, treat the result as inconclusive. Investigate any changed bytes before relying on dependent evidence.

Before a future adoption, retain the canonical hash at admission. Bind the ordered index to the locked model revision, file size, block size, original SHA and package manifest. Mount it read-only, keep all other model and draft checks, and complete every scan before starting an engine. Reject mismatches. Use the original verifier if no trusted index is available. A changed controller requires a fresh sealed build and full admission.

### 3. Keep repeated measurements that test different claims

- **Keep both launch orders.** In the [earlier ordinary versus seven comparison](runs/wiline-mi210-20261215T203532Z-overnight/b1/exports/final.zip), three-repeat C2 speedups were 1.455× and 1.592×, a 9.4% relative spread. C1 differed by 1.5%. These observations do not establish a systematic order effect. A single order could hide a difference larger than the gains under study.
- **Keep all 72 pairs per eligible concurrency.** Three repeats cover the same twelve tasks with two fresh starts per arm. Five-repeat confirmation stays conditional on a promising result. Captures and profiles are instrumented and cannot replace the uninstrumented controls. Zero eligible choices already avoid eight starts and about 65 minutes when both client counts decline.
- **Preserve graph evidence.** The fixed graph job waits for eight 12-second log drains. The ten eligible capture and application engines add twenty drains. The pre-measurement waits isolate warmups. Only the final waits are candidates for polling, with at most 168 seconds at stake across the focused plan. Require complete measured FULL counts, both live widths where applicable, matching counters and closed logs. Keep the present waits until delayed and partial flushes have been tested.
- **Amortise admission within one frozen run.** The current controller already shares admission with grouped experts. Running it on a fresh copy of the same plan would repeat setup and gates. A future unrelated routine session can leave out the independent eight-minute zero-policy study once its question is closed. Retain both arms this time. Keep baseline proof, fresh route captures and all prerequisites on every changed build. A CPU fixture, an old ZIP or an idle-looking GPU cannot establish those passes.

## Budget sensitivity

These separate scenarios keep every timeout, the 90-second strict admission margin and the 75-minute reserve. They assume savings across all relevant jobs. No hardware speedup is inferred. Total includes setup and ten minutes for cleanup. The booking column allows every job to start in the slower simulation.

| Hypothetical change | Through job 19 | Focused total | Minimum slower window |
|---|---:|---:|---:|
| 27 core jobs | 2:18:07 | 4:26:43 | 6:50:05 |
| Save 10 s net per repeated scan | 2:16:37 | 4:23:03 | 6:46:25 |
| Save 10 s per server start | 2:14:47 | 4:21:43 | 6:45:05 |
| Save 30 s per server start | 2:08:07 | 4:11:43 | 6:35:05 |

For the 27 core jobs, the six-hour limit misses the slower admission threshold by **50 min 05 s**. Keep the seven-hour limit and shut down promptly. Do not add overlapping estimates or shorten the reserve.

## Reproduce on CPU

Run from the project root with the local historical exports, sealed plans and locked Mini snapshot. Use fresh output directories. Run the standalone weight experiment on the desktop outside paid time. It performs nine full shard reads. The supervised host pilot uses five.

```bash
python -B -m scripts.mi210.admission_audit runs/admission-repeat
python -B -m scripts.mi210.weight_recheck staging/mini-fcd43a4 runs/recheck-repeat
python -B -m pytest --tier cpu -q tests/tiers/cpu/test_admission_audit.py tests/tiers/cpu/test_decode_queue.py tests/tiers/cpu/test_loop_down.py
```

The [audit](scripts/mi210/admission_audit.py) pins four source ZIPs and the scenario file, verifies plan digests and rebuilds all three focused timing scenarios. The [regression tests](tests/tiers/cpu/test_admission_audit.py) cover timing boundaries, private summaries and corrupt data. The startup collector was also exercised on synthetic full and focused directory layouts with and without eligible trials.
