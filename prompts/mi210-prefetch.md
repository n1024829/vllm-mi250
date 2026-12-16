# MI210 grouped expert decode queue

**Use the [36-job plan](../runs/cpu16/final/next.json) for the next authorised Mini run on one retained MI210.** The [26-job focused plan](../runs/cpu16/final/focused.json) ends after the two standalone loaders. Select the plan before launch and use its own hash throughout. This handoff grants no authority to launch, transfer or spend.

Keep bundled DSpark at **seven proposals**. Park direct four, trimmed four, the width screen, finalist runs and 5/10-row projection tests. Revisit width at higher concurrency in a separate capacity-tested study with matched requests and sustained simultaneous decodes. The 8/16-row tests below both run seven proposals, with one/two clients respectively. Keep Small, Ergo, Mistral, Intuit, DFlash2 and multi-GPU work outside this session.

| Jobs | Work in execution order | Timeout per job |
| --- | --- | ---: |
| 1–19 | Preserve the 18 fixed controls and the independent [zero-budget diagnostic](mi210-reserve64-zero.md#results-to-review) at job 4 | Existing limits |
| 20–21 | `expert-routes-c1` and `expert-routes-c2` on the current Mini parity control | 20 min |
| 22 | `expert-verifier` with packed W13, packed W2, shared planning and sparse kernels | 20 min |
| 23–24 | `expert-dspark-c1` and `expert-dspark-c2` for eligible expert changes only | 55 min |
| 25–26 | `decode-packed16`, then `decode-exact16` against the lookup-table kernel | 15 min |
| 27–28 | Full plan only. Paired expert prefill and weight lookahead at 512 and 256 tokens | 15 min |
| 29–30 | Full plan only. Predictive W13 prefetch at one and two clients | 55 min |
| 31–32 | Full plan only. Separate DSpark and ordinary profiles | 20 min |
| 33–35 | Full plan only. Rotating BF16 projections at 8, 16 and 1 rows | 15 min |
| 36 | Full plan only. `expert-sensitivity` with six independently fitted groups | 40 min |

Every expert job requires the 18 fixed passes. A zero-budget failure stays visible and does not block the component tests. Each loader, route capture and verifier component job is independent after admission. The application trials require both fresh route captures and the verifier matrix. A failed standalone loader cannot block another loader or the separate verifier study. The prefetch jobs retain their own dependency chain. Keep results diagnostic and serving defaults unchanged.

## Grouped decode measurements

**Standalone loaders.** Use [the CPU-tested loader implementations](../runs/mini-decode-cpu-1215/A/REPORT.md) on the same pinned control. Check all 131,072 FP16 unpacked words, including subnormal intermediates, and all 2,304 output columns before timing. Require 28 correctness and 28 timing cases per loader, actual kernel symbols, denormal mode and distinct machine code. Compare NVFP4 W13 and W2 separately at 64/128 routed rows, corresponding to 8/16 verification rows × eight experts per row. Include repeated, skewed and dispersed routes. The eight-routed-row and MXFP8 fallback checks use control only. Report time per kernel, median control/candidate ratio, median absolute deviation and both launch orders from 20 alternating blocks of ten launches. Keep the rejected singleton shortcut disabled.

**Route captures and verifier.** Each capture uses three repeats of all twelve locked inputs. Verify native proof v3 and all 48 layer visits. Exclude prefill, mixed, partial, padded and retired calls. Keep per-visit records private. For the [verifier components](../MINI-VERIFIER.md#cpu-results), check real Mini weights, changed and restored route replay, full-column BF16 results and 15 timing rotations across both formats, both widths and five route patterns. Measure the cost of both projections and one routing plan. Record rejected arms. Packed W13 and W2 are separate verifier choices. Standalone loader timings alone cannot enable serving changes.

**Selection and application measurements.** Use the [existing selector](../scripts/verifier_select.py) and fresh route counts. Within each width and format require at least 3% lower weighted time, at least ten weighted wins out of fifteen, and no pattern slower than 1.03× control. Exclude an arm if any pattern rejected it. Keep linear dispatch and fusion unchanged. Use only 8-row choices at one client. At two clients allow both widths. If no eligible choice exists, the selection job returns zero requests and launches no timed engines. Record this outcome separately and make no speed claim.

For an eligible choice, build an isolated expert-only candidate from the verified parity control outside the extraction. Compare control → candidate → candidate → control with fresh starts, three repeats, greedy decoding and prefix caching off. Require the expected dispatch keys, full graph replay, matching token IDs, stops, recovery, native evidence and identical draft counters. Verify **72 paired requests per client count** against the matching capture. Report median control and candidate decode tokens/s, throughput, first-token and total latency, peak HBM and candidate/control ratios. Keep concurrency levels separate. Use only these uninstrumented application pairs for claims about decode speed.

**Additional evidence.** For jobs 33–35 retain private raw components. The redacted `shape_wins` rows contain streams, output, input, tile, warps, split flag, reuse wins, rotating wins and eligibility in manifest order. Both 4608 × 64 groups stay on control at each width. Keep the [linear-only case](../scripts/mini_linear_case.py) separate. It needs fresh 15-sample receipts, ten wins and a 3% reduction in each condition. Rebuild and verify the guarded dispatch site for that later trial. The sealed grouped queue retains its original controller and wheels.

Job 36 checks 16 fixtures per group, including C2 visits with eight live rows. Compare the mean of fixture medians among arms valid throughout each group to the five-pattern ranking. Preserve rejected arms privately. Never feed this evidence into job 22 or report it as application timing. See the [seven CPU findings](../MINI-CPU-1216.md) and [deferred work](../MI210-PLAN-1216.md#cpu-findings-and-deferred-work). The separate optional packed-loader study in `prompts/mi210-expert-loaders.md` does not gate either plan.

## Eager and graph coverage

Use `--short-eager` for routine shared-backend work. The [model collection](../runs/mi210-routine-1216/coverage.json) keeps all 14 graph tests. The shortened eager suite requires that exact graph collection, passing JUnit results and a successful graph status on this build. It checks all 11 remaining cases by name, including all four tool choices, chat and JSON, tokenizer framing, numerical and streaming agreement, batch and chunk isolation and cache replay and reset with prefix caching off and on.

| Job | Routine check | What changes |
| --- | --- | --- |
| 3–4 | Both response policies run on fresh ordinary decode-graph servers | Keep all 28 requests. Require matching modes, cache off and at least two live width-one FULL replays per server. |
| 10 and 16 | Run the long application cases on graphs | Omit only three eager loops covering 11 low-effort and 22 effort-none responses. |
| 17–19 | Keep smoke and fixed DSpark proof v2 | Keep both starts per method, three warmups and five measured requests per start, recovery and cross-mode token parity. |
| 20–36 | Run only seven-proposal application trials | The focused queue ends at job 26. |

The [saved-output comparison](../runs/mi210-routine-1216/schedule.json) matched request, prompt and generated-token hashes for **33 of 33** application responses across modes on 15–16 December. Those eager repeats produced 3,220 tokens. Removing them gives up direct eager coverage of those long answers on the new build. The fixed DSpark graph test still reads and checks the fresh eager reference. Removing that reference would invalidate the comparison.

For release qualification, changes to the ordinary serving path or baseline response semantics, or a suspected mode-specific regression, use a fresh [full eager plan](../runs/cpu16/final/standard-next.json) or [focused full eager plan](../runs/cpu16/final/standard-focused.json). Omit only `--short-eager` throughout and bind the chosen plan's own hashes. Both responses then use eager and both model suites run all 14 tests. Keep any failed graph evidence and resolve it before qualification. Never mix receipts across plans.

In the [15–16 December measurements](../runs/wiline-mi210-20261215T203532Z-overnight/REPORT.md), four jobs with eager in their names took **42 min 42 s** in total. The paired timing control accounted for 18 min 32 s of that. The response probe, unsplit trace and check, chunking and smoke test also used eager. Together the nine jobs occupied **1 h 09 min 33 s** including startup and evidence checks. Only the paired control measured a speedup. The other jobs checked correctness or diagnosed response behaviour. The new zero-budget probe is additional.

## Eight-hour forecast

Use the shorter of the authorised limit and eight hours. Preserve the final 75 minutes for collection and shutdown. Run serially. A job starts only if its entire timeout plus 90 seconds fits strictly before the work cutoff. Stop early when useful work ends.

The [synthetic schedule](../runs/cpu16/final/schedule.json) and [job ledger](../MI210-PLAN-1216.md) reproduce the [35-job control](../runs/mi210-decode-1216/next.json) and compare moving both loaders after the expert decision. The [26-job control](../runs/mi210-decode-1216/focused.json) remains sealed too. Verified the prior archive, sidecar, plans and rehearsals first. The older test1 trial has the same job definitions. No newer verified replacement was found.

| Routine estimate | Setup | Gates complete | Expert decision | Through both loaders | Full jobs run | Total with cleanup |
|---|---:|---:|---:|---:|---:|---:|
| Quick | 25 min | 2:01:07 | 3:23:43 | 3:33:43 | 36 | 5:25:29 |
| Planning | 38 min | 2:18:07 | 3:51:43 | 4:11:43 | 36 | 6:32:29 |
| Slower | 45 min | 2:48:20 | 4:53:34 | 5:23:34 | 33 | 6:26:18 |

**Planning checkpoints.** Expect captures by 2:35:43, verifier by 2:45:43, expert C1 by 3:18:43 and C2 by 3:51:43. That brings the decision forward 20 minutes without changing cost for equal coverage. After the loaders check for repairs. Expect prefill by 4:31:43, predictive C2 by 5:37:43, profiles and rotations by 5:57:29 and sensitivity by 6:22:29. Allow ten minutes of the reserve for final verification and cleanup, then shut down promptly. Focused planning ends at 4:21:43 including cleanup. Keep the full reserve even when expecting an early finish.

Each 55-minute trial must start before T+5:48:30 in an eight-hour window. For the optional predictive pair require both timeouts and both margins before starting C1, strictly before T+4:52:00. Recheck C2 separately. Slower refuses predictive C1, blocks C2 and refuses sensitivity. Moving predictive ahead of loaders can strand one concurrency. Defer five-repeat confirmation until both initial comparisons justify the cost. No new width, fusion, larger response or cache trial in this queue.

## CPU repair and GPU retest

1. **Triage each failure immediately.** Preserve the first failing input, hashes and smallest reproducible difference in private evidence. Check whether the fault is in the implementation, measurement, environment or guard. A slower correct result is useful evidence. A blocked job or deadline refusal is a scheduling outcome. If protection or device health fails, stop promptly.
2. **Fix on desktop CPU while the protected queue runs independent work.** Add a failing regression, make the smallest repair and rerun the affected tests. For responses, replay the fixed controls, positive budgets and both zero cases. For kernels, use the CPU reference, interpreter and offline gfx90a compilation. For graph failures, exercise both startup and live replay, including mixed and two-request recovery. Keep thresholds, inputs, parity, graph requirements and held-out cases unchanged. Repeat packaging, site checks and a fresh CPU rehearsal for changed code. A device-only defect may justify a narrow diagnostic when CPU replay cannot resolve it.
3. **Choose a useful retest.** Prefer a fix that restores correctness or unblocks shared DSpark work. Estimate the time from the end of the current job through cleanup, transfer, verification, fresh admission, the failed job and the dependent comparisons worth recovering. Use observed timings and the full timeout plus 90 seconds for each admission. Count cumulative bytes across attempts. A repeated unchanged test needs an identified transient cause. If the fix is unready or cannot fit, keep productive work running and record the next test for a future authorised session. Do not keep an idle paid VM running for CPU work.
4. **Use the next safe boundary.** A prepared CPU repair for a failure or timeout in jobs 1–26 may defer unstarted lower-priority work after job 26. Let independent expert jobs and both loaders finish. The last priority job is `decode-exact16`. The focused plan ends at that boundary. See [deferring later work](#deferring-later-work).
5. **Close and verify before retesting.** Verify the old final archive and record failed, blocked, refused and deferred jobs separately. Confirm the queue, watchdog and owned containers have exited. Use a fresh protected attempt on the same boot with new paths, verified archive and plan, fresh prerequisites and unchanged absolute deadlines. Never patch the active extraction, resume a previous queue or count a prior build's passes towards a changed build. Run the failed check first after its required controls where the plan permits, then the affected downstream comparisons. A diagnostic alone cannot qualify the build. Do not restart the VM or extend paid time.
6. **Report both attempts.** Update the chat and morning report with the failure, CPU reproduction, changes and tests, GPU outcome and any remaining gap. Retain the original result even when the fix passes. Report a CPU-only repair as pending device validation.

### Deferring later work

The [timing replay](../runs/cpu16/final/schedule.json) gives `scenarios.<case>.comparisons.primary.states.<job>.fresh_window_s` for the entire fresh prefix, including setup, staging and admission. Add time to close the old attempt once. Keep the final reserve intact. Recalculate from observed times for a shorter retry. Select the last required dependent job when assessing a repair. Only the coordinator may request deferral, after inspecting the CPU report, verifying the replacement archive, checking that the retry is useful and confirming the remaining time and protections. Atomically place a small private `repair-ready.json` at the current run root, outside the source and results. Use exactly these fields.

| Field | Value |
| --- | --- |
| `tag`, `native_plan` | The running attempt's tag and full native plan digest |
| `failed_job` | The actual failed or timed-out job among the first 26 |
| `cpu_report_sha256`, `replacement_sha256` | SHA-256 of the reviewed CPU report and replacement archive |
| `required_seconds` | Whole seconds needed from the boundary, including staging, fresh checks, admission margins and the targeted work |

The request only defers unstarted lower-priority jobs. It cannot start a repair or certify a build. The wrapper checks the request against the running attempt, failure and remaining window. It leaves failed dependencies blocked and records the first deferral in `repair-deferred.json`. Keep both files in the private ledger. Deferred jobs appear as `refused` in the existing status format. The first queue remains unsuccessful. Recheck the actual replacement bytes, tests and protection separately before admission. No request means normal scheduling.

## Secondary prefetch measurements

The component jobs use the [reviewed benchmark](../MINI-PREFETCH.md#7-offline-compilation-and-device-handoff). They run nine paired comparisons per length, with 12 alternating pairs each. The 512-token IDs are 0, 11, 1, 4, 5, 6, 13, 20 and 14. The 256-token IDs are 21, 32, 22, 25, 26, 27, 34, 41 and 35. They include W13 and W2, one planner charge per paired sequence and separate tests with pairing held constant. Integer decoding applies to NVFP4. MXFP8 uses its existing decoder. The benchmark rejects changes in JIT text, incorrect pairing, bit differences and nonfinite output. Report these as component milliseconds with synthetic inputs. A full-model prefill throughput claim needs later real-prompt measurements.

The DSpark trials use the unmodified bundled draft, seven proposals and the Mini parity control. A separate candidate remembers the two highest-ranked router IDs per verifier row. At each of the 24 repeated layer visits it reads the first 128-input fragment of the predicted NVFP4 W13 weights and scales before the current gate. The kernel skips duplicate IDs and writes a device checksum to keep the reads observable. The real gate, top eight, both expert projections and reductions are unchanged. This tests whether cache warming pays for itself. The earlier CPU transition-table precision estimate does not apply to this cheaper predictor.

Only eligible TP1 FULL verifier graphs at 8 or 16 rows can activate this path. All 24 dispatch keys must be observed. Each concurrency runs four isolated starts in control, candidate, candidate, control order, three repeats on 12 locked application prompts and 72 request pairs. Compare decode tokens/s, throughput, first-token and total latency and peak HBM. Check fresh starts, exact generated tokens, finishes, native proof v3, graph replays and matching acceptance counters. A slower but correct comparison is evidence and cannot promote itself.

## Sealed package

Verify [decode.tar.gz](../runs/cpu16/final/decode.tar.gz) against its [sidecar](../runs/cpu16/final/decode.tar.gz.sha256) and the full digest below. The [packager](../scripts/decode_package.py) uses the pinned routine prefetch archive. The new queue retains the same Mini parity and predictive sites, all 19 initial jobs and the four prefetch definitions. Use `scripts/mi210/decode_queue.py` for this session. The older prefetch entry point still reproduces its historical width screen.

| Item | SHA-256 |
| --- | --- |
| Archive | `975aec87700e9d899b6e76a7fbb2fcbc2412b7c95b9403f1c7bde210236e6961` |
| [Routine full](../runs/cpu16/final/next.json) | `5cd22fecb04b3a828d211e6d59f5bcb6ec36fa705450f2a0086624df17d0726a` |
| [Routine focused](../runs/cpu16/final/focused.json) | `a8168ce688721f2f666cf0b195a3466ba57ded9d6de48a8d28ddb8b6f764f0ca` |
| [Full eager](../runs/cpu16/final/standard-next.json) | `cc5fec6e717c63b9561152480de28dff888a9b1e00da600936fd5efa152d2cfc` |
| [Focused full eager](../runs/cpu16/final/standard-focused.json) | `7ff3c6067cddc4eda8f4a903c4256cfd65a7aa016d046e5c9c0e0eed4d4dff53` |
| Mini parity site | `306a547c0d48cb3bb7a7e00dd4699c3b499bba05e7bb703a74cd5bccb0589ac4` |
| Predictive site | `81929776a062504fd912ebb1a47d56efc8455c08b2291dbae84057c979f0bc3b` |

Reproduce offline on Linux from the original repository root with the branch in `staging/cpu16`. Use a new output directory. After integration omit the directory change. The [full rehearsal](../runs/cpu16/final/next-rehearsal.json), [focused rehearsal](../runs/cpu16/final/focused-rehearsal.json) and both full-eager variants used simulated engines and an argument recorder. The rehearsal also runs the earlier prefetch control. No GPU evidence.

~~~bash
set -euo pipefail
root="$PWD"
out="$root/runs/cpu16/rebuild"
cd staging/cpu16
export PYTHONPATH=.:scripts UV_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES=''
python3 -B -m scripts.decode_package "$root/runs/mi210-routine-1216/prefetch.tar.gz" "$out"
python3 -B scripts/mi210/verify_decode_bundle.py "$out" --evidence "$root/runs" \
  --inputs "$root/runs/mi210-graph-only-20261214/inputs.private.json" --window 28800
~~~

The initial overlay failed controller parity. Its results remain in `runs/cpu16/verify1`. Sensitivity now uses a separate read-only scripts mount with the sealed measurement function. The final verification covered 843 payload files, both sites, the original fixed definitions, every retained job by name and the common prefix. The four synthetic runs checked 72 pairs per eligible client, no eligible kernels, independent failure paths, blocked dependencies, timeout, late admission and repair.

From the fresh verified extraction, keep the approved plans, private inputs and results outside the source tree. Set `run` and `checks` to absolute private directories. Use the same flags for every command. Append `--focused` for the 26-job queue. Omit `--short-eager` only for a reviewed full-eager alternative.

~~~bash
set -euo pipefail
umask 077
export PYTHONPATH=.:tests:scripts/mi210 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 UV_OFFLINE=1
flags=(--reserve64-zero --short-eager)
sha256sum --check --quiet SHA256SUMS
python3 -B scripts/parity-handoff.py verify
python3 -B scripts/mi210/decode_queue.py plan "$run/inputs.private.json" "${flags[@]}" > "$checks/plan.json"
python3 -B scripts/mi210/rehearse_decode.py "$run/inputs.private.json" "$checks/rehearsal.json" "${flags[@]}"
~~~

Match the regenerated plan to the reviewed file before admission. Follow the [one-session protections](mi210-overnight-dspark.md#control-the-one-paid-session). The previous session and its shutdown exception have expired. Bind `fixed` as `reasoning` along with `reasoning_plan`, `native_plan`, base plan, archive, site and unchanged absolute deadlines. Only after fresh authorisation and verified independent shutdown protection, run the existing protected services with `python3 -B scripts/mi210/decode_queue.py watch "$run" "${flags[@]}"`, verify the armed heartbeat, then use the same command with `queue` in place of `watch` once. Never restart a live or interrupted queue.

Keep raw records under `$run/decode` and `$run/prefetch` private. Check the redacted incremental exports and final sidecar locally, then run `python3 -B scripts/mi210/decode_queue.py report "$run/exports/final.zip" --inputs "$run/inputs.private.json" "${flags[@]}"`. Check job states individually, including blocked dependencies, timeouts, deadline refusals, rejected arms and selection jobs without an eligible candidate. A diagnostic pass leaves independent accuracy and release qualification open.
