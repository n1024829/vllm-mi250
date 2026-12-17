# MI210 grouped expert decode and loop controller queue

**Historical handoff.** The [16–17 December session](../MI210-RESULTS-1216.md) is closed. The original 35-job package and later targeted repairs have distinct evidence. The original archive includes known failures. Follow the [next-session guidance](mi210-next.md) before preparing a replacement. No permission to launch, transfer or spend carries forward.

## Original scope

The [seven-hour plan](../runs/mi210-seven-1216/final/seven.json) used `--reserve64-zero --short-eager --seven-hour` throughout. Its original forecast was 5 h 18 min with all eight extras. The following procedure records that plan.

Keep bundled DSpark at **seven proposals**. Park direct four, trimmed four, the width screen, finalist runs and 5/10-row projection tests. Revisit width at higher concurrency in a separate capacity-tested study with matched requests and sustained simultaneous decodes. The 8/16-row tests below both run seven proposals, with one/two clients respectively. Keep Small, Ergo, Mistral, Intuit, DFlash2 and multi-GPU work outside this session.

| Jobs | Work in execution order | Timeout per job |
| --- | --- | ---: |
| 1–19 | Preserve the 18 fixed controls and the independent [zero-budget diagnostic](mi210-reserve64-zero.md#results-to-review) at job 4 | Existing limits |
| 20–21 | `expert-routes-c1` and `expert-routes-c2` on the current Mini parity control | 20 min |
| 22 | `expert-verifier` with packed W13, packed W2, shared planning and sparse kernels | 20 min |
| 23–24 | `expert-dspark-c1` and `expert-dspark-c2` for eligible expert changes only | 55 min |
| 25–26 | `decode-packed16`, then `decode-exact16` against the lookup-table kernel | 15 min |
| 27 | [`loop-down`](../MINI-LOOP.md), controller down projection on the same Mini control | 10 min |
| 28 | Read private startup timings for completed servers. Export only per-job aggregates. | 1 min |
| 29 | `expert-sensitivity` with six independently fitted groups | 40 min |
| 30–32 | Rotating BF16 projections at 8, 16 and 1 rows | 15 min |
| 33–34 | Paired expert prefill and weight lookahead at 512 and 256 tokens. Reserve both first. | 15 min |
| 35 | Time whole and parallel checkpoint verification on the host after the GPU work. | 5 min |

Every expert job and the controller require the 18 fixed passes. A zero-budget failure stays visible and does not block the component tests. Each loader, route capture and verifier component job is independent after admission. The application trials require both fresh route captures and the verifier matrix. A failed standalone loader cannot block another loader or the separate verifier study. The prefetch jobs retain their own dependency chain. Keep results diagnostic and serving defaults unchanged.

## Grouped decode measurements

**Standalone loaders.** Use [the CPU-tested loader implementations](../runs/mini-decode-cpu-1215/A/REPORT.md) on the same pinned control. Check all 131,072 FP16 unpacked words, including subnormal intermediates, and all 2,304 output columns before timing. Require 28 correctness and 28 timing cases per loader, actual kernel symbols, denormal mode and distinct machine code. Compare NVFP4 W13 and W2 separately at 64/128 routed rows, corresponding to 8/16 verification rows × eight experts per row. Include repeated, skewed and dispersed routes. The eight-routed-row and MXFP8 fallback checks use control only. Report time per kernel, median control/candidate ratio, median absolute deviation and both launch orders from 20 alternating blocks of ten launches. Keep the rejected singleton shortcut disabled.

**Route captures and verifier.** Each capture uses three repeats of all twelve locked inputs. Verify native proof v3 and all 48 layer visits. Exclude prefill, mixed, partial, padded and retired calls. Keep per-visit records private. For the [verifier components](../MINI-VERIFIER.md#cpu-results), check real Mini weights, changed and restored route replay, full-column BF16 results and 15 timing rotations across both formats, both widths and five route patterns. Measure the cost of both projections and one routing plan. Record rejected arms. Packed W13 and W2 are separate verifier choices. Standalone loader timings alone cannot enable serving changes.

**Selection and application measurements.** Use the [existing selector](../scripts/verifier_select.py) and fresh route counts. Within each width and format require at least 3% lower weighted time, at least ten weighted wins out of fifteen, and no pattern slower than 1.03× control. Exclude an arm if any pattern rejected it. Keep linear dispatch and fusion unchanged. Use only 8-row choices at one client. At two clients allow both widths. If no eligible choice exists, the selection job returns zero requests and launches no timed engines. Record this outcome separately and make no speed claim.

For an eligible choice, build an isolated expert-only candidate from the verified parity control outside the extraction. Compare control → candidate → candidate → control with fresh starts, three repeats, greedy decoding and prefix caching off. Require the expected dispatch keys, full graph replay, matching token IDs, stops, recovery, native evidence and identical draft counters. Verify **72 paired requests per client count** against the matching capture. Report median control and candidate decode tokens/s, throughput, first-token and total latency, peak HBM and candidate/control ratios. Keep concurrency levels separate. Use only these uninstrumented application pairs for claims about decode speed.

**Loop controller.** Job 27 follows both loaders even if an independent comparison fails or no expert qualifies. Run the [16 cases](../MINI-LOOP.md#queued-device-comparison) once in a single process. Use all 48 Mini down weights with seeded inputs. Test one and three streams at 1, 2, 8 and 16 rows under reuse and rotation. Compare `ahead128`, `lanes256` and `pipe128` against the deployed kernel, adding `tuned` where distinct. Require exact BF16 outputs, correct guards, changed and restored replay, verified dispatch and 20 alternating graph timings per arm. Review `measurements.loop-down.comparisons` for median microseconds per launch, ratios to each control, both orders and wins. Preserve the raw data privately under `decode/loop-down/device/controller`. This job starts no server and cannot enable a dispatch.

**Additional evidence.** For jobs 30–32 retain private raw components. The redacted `shape_wins` rows contain streams, output, input, tile, warps, split flag, reuse wins, rotating wins and eligibility in manifest order. Both 4608 × 64 groups stay on control at each width. Keep the [linear-only case](../scripts/mini_linear_case.py) separate. It needs fresh 15-sample receipts, ten wins and a 3% reduction in each condition. Rebuild and verify the guarded dispatch site for that later trial. The sealed grouped queue retains its original controller and wheels.

Job 29 checks 16 fixtures per group, including C2 visits with eight live rows. Compare the mean of fixture medians among arms valid throughout each group to the five-pattern ranking. Preserve rejected arms privately. Never feed this evidence into job 22 or report it as application timing. See the [seven CPU findings](../MINI-CPU-1216.md) and [deferred work](../MI210-PLAN-1216.md#cpu-findings-and-deferred-work). The separate optional packed-loader study in `prompts/mi210-expert-loaders.md` does not gate this plan.

**Host checks.** Job 28 reads existing private records without starting a server. Compare `measurements.startup-audit.startup_by_job` with each job’s elapsed time. Expect 20 starts for jobs 1–19, two for successful captures and four for each selected trial. Keep missing and failed jobs separate. Job 35 builds and authenticates the ordered block index, then times whole-file SHA, eight readers, eight readers and whole-file SHA. Review `measurements.weight-recheck.abba_s`, both medians and `index_seconds`. Use the [admission audit](../MI210-ADMISSION.md) for interpretation. Do not substitute this pilot for any existing authentication, change the timed arms or overlap it with GPU work.

## Eager and graph coverage

Use `--short-eager` for routine shared-backend work. The [model collection](../runs/mi210-routine-1216/coverage.json) keeps all 14 graph tests. The shortened eager suite requires that exact graph collection, passing JUnit results and a successful graph status on this build. It checks all 11 remaining cases by name, including all four tool choices, chat and JSON, tokenizer framing, numerical and streaming agreement, batch and chunk isolation and cache replay and reset with prefix caching off and on.

| Job | Routine check | What changes |
| --- | --- | --- |
| 3–4 | Both response policies run on fresh ordinary decode-graph servers | Keep all 28 requests. Require matching modes, cache off and at least two live width-one FULL replays per server. |
| 10 and 16 | Run the long application cases on graphs | Omit only three eager loops covering 11 low-effort and 22 effort-none responses. |
| 17–19 | Keep smoke and fixed DSpark proof v2 | Keep both starts per method, three warmups and five measured requests per start, recovery and cross-mode token parity. |
| 20–35 | Keep seven proposals for every DSpark trial | No new model server after job 24. |

The [saved-output comparison](../runs/mi210-routine-1216/schedule.json) matched request, prompt and generated-token hashes for **33 of 33** application responses across modes on 15–16 December. Those eager repeats produced 3,220 tokens. Removing them gives up direct eager coverage of those long answers on the new build. The fixed DSpark graph test still reads and checks the fresh eager reference. Removing that reference would invalidate the comparison.

For release qualification, changes to the ordinary serving path or baseline response semantics, or a suspected mode-specific regression, use a fresh [full eager plan](../runs/mi210-seven-1216/final/standard-next.json) or [focused full eager plan](../runs/mi210-seven-1216/final/standard-focused.json). Those separate plans omit both `--seven-hour` and `--short-eager`. Use `--focused` only for the focused variant and bind its own hashes. Both responses then use eager and both model suites run all 14 tests. Keep any failed graph evidence and resolve it before qualification. Never mix receipts across plans.

In the [15–16 December measurements](../runs/wiline-mi210-20261215T203532Z-overnight/REPORT.md), four jobs with eager in their names took **42 min 42 s** in total. The paired timing control accounted for 18 min 32 s of that. The response probe, unsplit trace and check, chunking and smoke test also used eager. Together the nine jobs occupied **1 h 09 min 33 s** including startup and evidence checks. Only the paired control measured a speedup. The other jobs checked correctness or diagnosed response behaviour. The new zero-budget probe is additional.

## Session budget

Use the shortest of seven hours, the authorised window and the project deadline. Protect the final 75 minutes. At the full allowance the work cutoff is **T+5:45:00**. The [replay](../runs/mi210-seven-1216/final/schedule.json) includes ten minutes for actual closure inside that reserve. Run serially, check elapsed time after each job and close promptly.

| Pace | Setup | Gates complete | Expert C2 | Both loaders | Controller done | Jobs run | With cleanup |
|---|---:|---:|---:|---:|---:|---:|---:|
| Quick | 25 min | 2:01:07 | 3:23:43 | 3:33:43 | 3:35:43 | 35 | 4:13:27 |
| Planning | 38 min | 2:18:07 | 3:51:43 | 4:11:43 | 4:16:43 | 35 | 5:18:29 |
| Slower | 45 min | 2:48:20 | 4:53:34 | 5:23:34 | 5:31:34 | 29 | 5:45:44 |

Jobs 1–27 retain every dependency and timeout. Start only if the full timeout plus 90 seconds fits **strictly before** the work cutoff. The [job ledger](../MI210-PLAN-1216.md#decisions-while-running) lists latest starts. Each 55-minute trial must start before T+4:48:30 and the controller before T+5:33:30. The extra jobs have specific questions. Omit any that cannot fit and continue to the next independent check. The slower replay reaches both host checks only after the core.

For job 33 require more than 33 minutes of work time remaining, so start before T+5:12:00. Recheck job 34 separately and finish the pair before considering a new repair request. A refused first size leaves the second blocked. Report both states. All other blocked jobs, any failed or timed-out check and an unfinished started pair make the queue unsuccessful. Never shorten a benchmark, extend a deadline, restart a queue or add unplanned repeats to use the balance.

## CPU repair and GPU retest

1. **Triage each failure immediately.** Preserve the first failing input, hashes and smallest reproducible difference in private evidence. Check whether the fault is in the implementation, measurement, environment or guard. A slower correct result is useful evidence. A blocked job or deadline refusal is a scheduling outcome. If protection or device health fails, stop promptly.
2. **Fix on desktop CPU while the protected queue runs independent work.** Add a failing regression, make the smallest repair and rerun the affected tests. For responses, replay the fixed controls, positive budgets and both zero cases. For kernels, use the CPU reference, interpreter and offline gfx90a compilation. For graph failures, exercise both startup and live replay, including mixed and two-request recovery. Keep thresholds, inputs, parity, graph requirements and held-out cases unchanged. Repeat packaging, site checks and a fresh CPU rehearsal for changed code. A device-only defect may justify a narrow diagnostic when CPU replay cannot resolve it.
3. **Choose a useful retest.** Prefer a fix that restores correctness or unblocks shared DSpark work. Estimate the time from the end of the current job through cleanup, transfer, verification, fresh admission, the failed job and the dependent comparisons worth recovering. Use observed timings and the full timeout plus 90 seconds for each admission. Count cumulative bytes across attempts. A repeated unchanged test needs an identified transient cause. If the fix is unready or cannot fit, keep productive work running and record the next test for a future authorised session. Do not keep an idle paid VM running for CPU work.
4. **Use the next safe boundary.** A prepared CPU repair for a failure or timeout in jobs 1–27 may defer unstarted lower-priority work after job 27. Let independent expert jobs, both loaders and the controller finish. The last priority job is `loop-down`. In the seven-hour plan the first possible deferral is job 28. See [deferring later work](#deferring-later-work).
5. **Close and verify before retesting.** Verify the old final archive and record failed, blocked, refused and deferred jobs separately. Confirm the queue, watchdog and owned containers have exited. Use a fresh protected attempt on the same boot with new paths, verified archive and plan, fresh prerequisites and unchanged absolute deadlines. Never patch the active extraction, resume a previous queue or count a prior build's passes towards a changed build. Run the failed check first after its required controls where the plan permits, then the affected downstream comparisons. A diagnostic alone cannot qualify the build. Do not restart the VM or extend paid time.
6. **Report both attempts.** Update the chat and morning report with the failure, CPU reproduction, changes and tests, GPU outcome and any remaining gap. Retain the original result even when the fix passes. Report a CPU-only repair as pending device validation.

### Deferring later work

The [timing replay](../runs/mi210-seven-1216/final/schedule.json) gives `scenarios.<case>.comparisons.seven.states.<job>.fresh_window_s` for the entire fresh prefix, including setup, staging and admission. Add time to close the old attempt once. Keep the final reserve intact. Recalculate from observed times for a shorter retry. Select the last required dependent job when assessing a repair. Only the coordinator may request deferral, after inspecting the CPU report, verifying the replacement archive, checking that the retry is useful and confirming the remaining time and protections. Atomically place a small private `repair-ready.json` at the current run root, outside the source and results. Use exactly these fields.

| Field | Value |
| --- | --- |
| `tag`, `native_plan` | The running attempt's tag and full native plan digest |
| `failed_job` | The actual failed or timed-out job among the first 27 |
| `cpu_report_sha256`, `replacement_sha256` | SHA-256 of the reviewed CPU report and replacement archive |
| `required_seconds` | Whole seconds needed from the boundary, including staging, fresh checks, admission margins and the targeted work |

The request only defers unstarted lower-priority jobs. It cannot start a repair or certify a build. The wrapper checks the request against the running attempt, failure and remaining window. It leaves failed dependencies blocked and records the first deferral in `repair-deferred.json`. Keep both files in the private ledger. Deferred jobs appear as `refused` in the existing status format. The first queue remains unsuccessful. Recheck the actual replacement bytes, tests and protection separately before admission. No request means normal scheduling.

## Secondary prefetch measurements

The component jobs use the [reviewed benchmark](../MINI-PREFETCH.md#7-offline-compilation-and-device-handoff). They run nine paired comparisons per length, with 12 alternating pairs each. The 512-token IDs are 0, 11, 1, 4, 5, 6, 13, 20 and 14. The 256-token IDs are 21, 32, 22, 25, 26, 27, 34, 41 and 35. They include W13 and W2, one planner charge per paired sequence and separate tests with pairing held constant. Integer decoding applies to NVFP4. MXFP8 uses its existing decoder. The benchmark rejects changes in JIT text, incorrect pairing, bit differences and nonfinite output. Report these as component milliseconds with synthetic inputs. A full-model prefill throughput claim needs later real-prompt measurements.

**Deferred to a separate plan.** Predictive DSpark trials and repeat profiles are outside the seven-hour queue. The predictive trials use the unmodified bundled draft, seven proposals and the Mini parity control. A separate candidate remembers the two highest-ranked router IDs per verifier row. At each of the 24 repeated layer visits it reads the first 128-input fragment of the predicted NVFP4 W13 weights and scales before the current gate. The kernel skips duplicate IDs and writes a device checksum to keep the reads observable. The real gate, top eight, both expert projections and reductions are unchanged. This tests whether cache warming pays for itself. The earlier CPU transition-table precision estimate does not apply to this cheaper predictor.

Only eligible TP1 FULL verifier graphs at 8 or 16 rows can activate this path. All 24 dispatch keys must be observed. Each concurrency runs four isolated starts in control, candidate, candidate, control order, three repeats on 12 locked application prompts and 72 request pairs. Compare decode tokens/s, throughput, first-token and total latency and peak HBM. Check fresh starts, exact generated tokens, finishes, native proof v3, graph replays and matching acceptance counters. A slower but correct comparison is evidence and cannot promote itself.

## Sealed package

Verify [decode.tar.gz](../runs/mi210-seven-1216/final/decode.tar.gz) against its [sidecar](../runs/mi210-seven-1216/final/decode.tar.gz.sha256) and the full digest below. The [packager](../scripts/decode_package.py) uses the pinned routine prefetch archive. The new queue retains the same Mini parity and predictive sites, all 27 initial jobs and both prefill component definitions. Use `scripts/mi210/decode_queue.py` for this session. The older prefetch entry point still reproduces its historical width screen.

| Item | SHA-256 |
| --- | --- |
| Archive | `c37a76331462a21007094b2fd2f06e66e64fe044489a826df8c778dedc9f57a8` |
| [**Seven-hour run**](../runs/mi210-seven-1216/final/seven.json) | `39ce7d59aeb6eeb9570cafd3ff65e91c11ea0ec564935263c86e18815b23c5f8` |
| [Routine full](../runs/mi210-seven-1216/final/next.json) | `814c56c342e88230f9e9d3f9e1d3a91e3ecb26244bb4782692977168c542ae52` |
| [Routine focused](../runs/mi210-seven-1216/final/focused.json) | `41a1013c51f5cdf8e75fb0660776ada6d5316a753c1a064e869f960721be3e03` |
| [Full eager](../runs/mi210-seven-1216/final/standard-next.json) | `480d4ad0ee698ce5b51735883bbf8e9c728b2b515dc1f8305bdc2d427628e29f` |
| [Focused full eager](../runs/mi210-seven-1216/final/standard-focused.json) | `3d1f3923e81f01f964144392a56574ea1bb1c3d6780514e0380563d2777b5c07` |
| Mini parity site | `306a547c0d48cb3bb7a7e00dd4699c3b499bba05e7bb703a74cd5bccb0589ac4` |
| Predictive site | `81929776a062504fd912ebb1a47d56efc8455c08b2291dbae84057c979f0bc3b` |

Reproduce offline on Linux from the current repository root with the original control files in `runs/`. Use a new output directory. The [seven-hour rehearsal](../runs/mi210-seven-1216/final/seven-rehearsal.json), [full rehearsal](../runs/mi210-seven-1216/final/next-rehearsal.json), [focused rehearsal](../runs/mi210-seven-1216/final/focused-rehearsal.json) and both full-eager variants used simulated engines and an argument recorder. The rehearsal also runs the earlier prefetch control. No GPU evidence.

~~~bash
set -euo pipefail
root="$PWD"
out="$root/runs/mi210-seven-rebuild"
export PYTHONPATH=.:scripts UV_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES=''
python3 -B -m scripts.decode_package "$root/runs/mi210-routine-1216/prefetch.tar.gz" "$out"
python3 -B scripts/mi210/verify_decode_bundle.py "$out" --evidence "$root/runs" \
  --inputs "$root/runs/mi210-graph-only-20261214/inputs.private.json" --window 25200
~~~

The [final verification](../runs/mi210-seven-1216/final.log) covered 850 payload files, both sites, the original fixed definitions, every retained job by name and the common prefix. All five synthetic runs checked 72 pairs per eligible client, no eligible kernels, controller mounts and all 16 exported case shapes, independent failure paths, blocked dependencies, timeout, late admission and repair. The seven-hour rehearsal also exercised the host checks, paired prefill cutoff, skip handling and seven-hour limit. The [weight check](../runs/mi210-loop-1216/weight-check.json) matched the earlier full-snapshot study and rejected an altered digest.

Keep approved plans, private inputs and results outside the verified extraction. Set `run` and `checks` to absolute private directories. Use the same flags throughout. The commands below select the reviewed 35-job plan. The other variants in this archive are separate alternatives for comparison. Never switch flags mid-run.

~~~bash
set -euo pipefail
umask 077
export PYTHONPATH=.:tests:scripts/mi210 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 UV_OFFLINE=1
flags=(--reserve64-zero --short-eager --seven-hour)
sha256sum --check --quiet SHA256SUMS
python3 -B scripts/parity-handoff.py verify
python3 -B scripts/mi210/decode_queue.py plan "$run/inputs.private.json" "${flags[@]}" > "$checks/plan.json"
python3 -B scripts/mi210/rehearse_decode.py "$run/inputs.private.json" "$checks/rehearsal.json" "${flags[@]}"
~~~

Match the regenerated plan to the reviewed file before admission. Follow the [one-session protections](mi210-overnight-dspark.md#control-the-one-paid-session). The previous session and its shutdown exception have expired. Bind `fixed` as `reasoning` along with `reasoning_plan`, `native_plan`, base plan, archive, site and unchanged absolute deadlines. Only after fresh authorisation and verified independent shutdown protection, run the existing protected services with `python3 -B scripts/mi210/decode_queue.py watch "$run" "${flags[@]}"`, verify the armed heartbeat, then use the same command with `queue` in place of `watch` once. Never restart a live or interrupted queue.

Keep raw records under `$run/decode` and `$run/prefetch` private. Check the redacted incremental exports and final sidecar locally, then run `python3 -B scripts/mi210/decode_queue.py report "$run/exports/final.zip" --inputs "$run/inputs.private.json" "${flags[@]}"`. Check job states individually, including blocked dependencies, timeouts, deadline refusals, rejected arms and selection jobs without an eligible candidate. A diagnostic pass leaves independent accuracy and release qualification open.
