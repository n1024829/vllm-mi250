# Completed MI210 session · 256K, graph memory and wave64

**Archived on 18 December 2026.** The session is closed. The [private report](../runs/mi210-combined/REPORT.md) includes the corrected wave64 runtime check and the additional prefill comparison. Use the [current checklist](../TASKS.md) and [decision audit](project-decision-audit.md) to plan follow-up work. The commands below document the original plan. Its booking and shutdown exception have expired.

**Use one boot with an 11-hour ceiling. Stop as soon as the eligible tests finish.** The [combined queue](../scripts/mi210/combined_next.py) runs the BF16 256K diagnostic first. The [memory probes](../GRAPH-MEMORY.md) share its deadline. After collection and review, switch to the separately sealed [wave64 benchmark](../MINI-WAVE64.md). The two experiments share a supervisor lock, clock, transfer and disk limits and one shutdown reserve. Each job needs a separate launch. This plan grants no permission to start hardware or change serving defaults.

## Why this test

The [last GPU run](../runs/wiline-mi210-20261218T122100Z-long/REPORT.md) verified complete output parity across the 4,096 and 4,112 windows. With 16 spare positions at 256K the 512-token suffix also passed. The first 32-token branch then hit 245,760 tokens. Reuse the short evidence and spend one cold fill testing the unresolved branch.

The [CPU replay](../runs/mini-cache-prep-1218/HANDOFF.md) reproduced all six long admissions without eviction. The shorter sibling needed 31 draft pages before the shared boundary and only 16 were available. The [diagnostic](../scripts/mini_headroom.py) retains the draft tail at 262,144 as well as the producer's normal boundaries. All ten simulated branches then hit 262,144. The previous GPU trace lacks group-level evidence, so the proposed mechanism still needs device confirmation.

## Before booking

1. Reconcile pending billing against the [last ledger](../runs/wiline-mi210-20261218T122100Z-long/ledger.md) and confirm the retained machine is stopped against all three identifiers. Require fresh permission for one boot, the combined workload, the absolute UTC deadline and verified shutdown protection. The prior exception expired. The prepared launcher requires explicit permission for a one-boot guest poweroff fallback. Guest poweroff cannot guarantee a provider billing stop.
2. Follow the [private combined handoff](../runs/mi210-combined/HANDOFF.md). Run `python -B -m scripts.mi210.combined_next` and compare with the [frozen queue](../runs/mi210-combined/queue.json). Check the [ready launcher](../runs/mi210-combined/ready/) and its eight-member payload. The two earlier 330-minute launchers cannot run this queue.
3. From the pre-start reservation, allow 90 minutes for startup and preflight, 165 for 256K including graph checks, 15 for the wave64 component benchmark, 270 for six serving launches, 45 for transitions and reviews, and **75 for collection and shutdown**. These are ceilings. Check remaining time, upcoming maintenance, protection, disk, GPU health and idle state before each launch. Never move the end after reservation.
4. Verify the new boot identity, clock and timer before transfer. Use one MI210 with the pinned image and read-only model and separate draft mounts. Use a fresh offline container per job. Stop immediately if protection fails. On uncertain transport, monitor the existing job and never relaunch.

## Acceptance criteria

Keep one MI210, TP1, packed NVFP4 W13/W2, BF16 target and draft KV, seven greedy DSpark proposals, standard rejection and the sampled target. Keep the 262,928 window, 4,096 scheduler budget and 16,384 retention interval.

- Require recovery, isolation, known answer, the 32 → 24 → 16 → 8 drain and 16K reuse. Check one cold fill and all four retrievals, including answers, repeated tokens, score tolerances and hits of 0, 262,144, 262,144 and 262,624.
- Save the 512-token warm suffix at seed 121700 before the 32-token branches. For each of seeds 121705 and 121706, run one reader and four concurrent readers. Require 262,144 hits and 256 committed outputs on every warm and branch request.
- Match all 15 long lookups to scheduler admissions. Require full target replay on pure decode, draft replay when requested, no clipping or preemption and at most 168 rows per multi-reader step. Give mixed prefill/decode steps no target graph credit. On a miss, preserve the validated warm result and inspect the bound, history-key comparison and individual target and draft group hits. A failed branch stays failed. Diagnostic timings cannot qualify stock throughput.

After the long server closes successfully, the launcher automatically starts the 4K memory checks in fresh processes. It skips starts with less than 630 seconds left and stops the sweep on the first failure. Inspect the compact file's `graph_memory` separately from the long verdict. Report missing cases and any stop reason. Never retry a failed start in this job.

## Wave64 on the same boot

Review the locally verified 256K and graph summary before requesting `micro`. A failed long diagnostic, missing evidence or graph error stops the queue. A graph sweep shortened solely by its time budget is eligible. Confirm cleanup and idle health. The [wave64 package](../runs/wave64/release/mini-wave64.zip) has its own manifest and extraction. Only the micro result is mounted read-only into the serving jobs. Each gets fresh caches and output storage.

Review each checked result before starting the next job. Require 90 minutes remaining for micro, then at least 210, 165 and 120 minutes respectively before each arm of either trio, including the shutdown reserve. Leave additional time for reviews and cleanup. If a full trio cannot fit, skip it. Keep single-order results provisional.

| Order | [Wave64 jobs](../MINI-WAVE64.md) | Time ceilings |
| --- | --- | --- |
| 1 | micro with parity and graph replay | 15 min |
| 2 | bf16-0 → argmax-0 → packed-0 → compare | 45 min per launch |
| 3 | packed-1 → argmax-1 → bf16-1 → compare | 45 min per launch |

Require a passing micro receipt before serving. Compare fresh 4K greedy runs at one, two and four clients using fixed-length and application prompts. Verify outputs, graph evidence and selector dispatch in both launch orders. Report each trio in bf16, argmax, packed order. Each BF16 control also measures aggregate throughput, refill throughput, decode overlap and latency relative to a single client. Inspect the spread between these two controls before interpreting a small router gain. The 256K run uses a sampled target and cannot serve as the control.

After both trios, run the [offline order comparison](../scripts/mi210/wave_compare.py) with `python -B -m scripts.mi210.wave_compare runs/mi210-combined/ready`. It verifies both compact checksums, compares the second BF16 control with the first and flags ratios that cross 1 between orders. Higher throughput and lower latency are favourable. Treat reversals as inconclusive. The two seeds per order are exploratory.

Keep mixed KV deferred. Small, Ergo and Nano still need a separately qualified Mini study. Reserve a separate experiment for [four versus seven proposals](../MINI-LOAD.md) if the control shows a concurrency bottleneck.

## Closeout

End work by T+585 minutes. Verify compact checksums and idle hardware. Keep raw evidence private and request normal provider Stop promptly, by T+630 at latest. The fallback is T+640 and the hard end is T+660. Prioritise shutdown over retrieval. Verify Activity success and fleet Stopped, preserve disk and address and reconcile usage.

## Historical Mini study and component gates · 18 December 2026

This earlier plan is retained for reference. Its jobs are outside the combined session above.

**The previous session is closed.** Read the [measured results](../MI210-RESULTS-1216.md), [CPU handoff](../MINI-STUDY.md), [study plan](../TASKS.md#mini-work-before-another-gpu-booking) and latest private ledger before proposing another run. Leave Mini GPU work paused for several weeks. No start, extension or fallback exception carries forward.

For the next separately authorised study, follow the [staged selection plan](../TASKS.md#mini-work-before-another-gpu-booking). Freeze eligible builds, workload groups, seeds, decision margins and deadlines before booking. Rehearse all branches offline. Start with packed NVFP4 W13 and W2, seven bundled proposals and BF16 draft KV. Skip mixed KV if it cannot run on packed DSpark. Keep `ahead128`, BF16 projection tuning and unpacked comparisons parked.

Require fresh checks on each build. Carry the winning short cache into the sampler comparison and the winning sampler into 256K. Keep one and four clients on the same server per configuration. Verify actual sampling, graph replay, overlap, cache hits and recovery. Record the choice and skipped work at every stage. Allow a single disputed short comparison in reverse order. Report absolute finalist measurements separately from screening. Stop early when no remaining test can affect the decision. Leave release qualification and defaults unchanged.

After the completed Mini study passes its evidence audit including BF16 256K and all servers exit, run the [Small and Ergo component checks](mi210-components.md) in a separate container on the same MI210. Budget 35 minutes including setup. Keep Mini's timing and decisions independent.

Once that container exits, use a fresh container for the [Mistral 5 Nano checks](mi210-nano.md). Allow 30 minutes from the first transfer for MXFP8, experts, recurrent state and the full vocabulary. Require more than 105 minutes remaining at Nano start, including the protected 75 minutes. Skip work that cannot fit, record omissions and keep the original deadline. Full Small TP8, Ergo serving, the full Nano target and Flash remain outside this run.

The [16 December package](mi210-prefetch.md) is historical. Its stock compiler check, response policy and prefill launcher need the documented repairs. Use a new reviewed plan, verify identity and allowance, arrange shutdown protection and leave the final 75 minutes for collection and shutdown. Preserve any failures and use the [CPU repair procedure](mi210-prefetch.md#cpu-repair-and-gpu-retest) during independent work.

## Historical 13 December procedure

The package, order and commands below belong to the earlier session. They cannot admit the new queue.

Use the integrated Mini and DSpark build to answer two questions. Does the new attention path fix the score errors at positions 2 and 6 while preserving batch isolation? If ordinary Mini passes, does DSpark replay on real requests and improve decode speed on that same build?

Run only the authorised session. This file grants no permission to start a VM or spend money. Keep Ergo, Tiny Ergo, Inkling 2 Small, DFlash2, multi-GPU work and long-context experiments out of scope. Keep serving defaults unchanged. Never execute generated tool calls.

## Prepare locally

1. Read [the previous results](../READINESS.md#mini-and-dspark-on-13-december), [the test procedure](mi210-parity.md) and the latest private ledger. Preserve ongoing work. Use the verified `staging/mi210-mini-dspark-20261213-preflight.tar.gz` and matching SHA-256 sidecar. The source is `789569fdfec8858e86dd36f5d100a1b6215e3413` plus the scoped diff recorded in the private preflight report. Check its digest and the archive against that report. A plain export of the base lacks the fixes. Avoid packaging the working directory while Small is under development. Record the commit, archive digest, both site hashes and runtime pin.
2. Verify a clean extraction with `sha256sum -c SHA256SUMS` and `PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=. python3 scripts/parity-handoff.py verify` before writing anything into it. Require 17 jobs and `execution_authorized=false`. Reject older plans that include `test_expert_paths.py`, other drafts or other models. Run the [DSpark-only synthetic rehearsal](../TESTING.md#mini-parity-and-dspark) using a fresh output path outside the extraction.
3. Review the bundled `scripts/mi210/control.py`, `gates.py`, `exporter.py` and `bin/docker`. Bind a new sequential supervisor with a lock, job timeouts, a persistent heartbeat, telemetry, labelled container cleanup and a separate watchdog. Rehearse a failed prerequisite, a deadline refusal, a reconnect and a redacted export. Never run the job list as an unconditional loop. Keep the results, kernel cache and logs outside the extraction.

## Control the rental

Use only the existing privately identified MI210 and the start, stop and time allowance explicitly authorised for this session. Reconcile provider state, machine ID, name and the remaining project budget first. Keep credentials and identifiers private. Preserve the disk and IP. Do not create, replace, restart or extend a VM.

Record the absolute UTC end time using the earliest authorised limit. Reserve the final 75 minutes for export and shutdown. Request a normal provider stop at least 30 minutes before the end, with an independently verified graceful provider stop by 20 minutes before the end. Confirm that protection survives a lost chat, PC or SSH connection. Previous exceptions and guest timers have expired. If protection or time is insufficient, stay offline. Stop early when no eligible measurement can change the decision.

## Run in dependency order

1. Verify host identity and idle health, the cached pinned vLLM 0.35.0 / ROCm 10.1 image, the Mini SHA checks and the extracted archive. Use one 64 GiB MI210, TP1, BF16 KV, 4,096 context and offline containers with read-only model mounts. Check the separate 54-tensor MTP before DSpark. Missing MTP blocks only the draft steps. Keep at least 20 GiB disk free. Cap evidence and cumulative transfers at 8 GiB each or the lower authorised limit.
2. Follow `plan.json` and [the detailed gates](mi210-parity.md#decisions). Run runtime checks and registration, then the ten attention witnesses. Inspect the 832/833-key split boundary, 144-row teacher, eight-query verification and 2,049-key tail. Require the GPU tests and the rest of the scoped architecture suite, including all twelve live planner transitions. Reject skips, missing receipts, wrong workers and incomplete JUnit. Use measured E only as a separate negative control when needed.
3. With `mini-parity`, run eager, graph and unsplit probes and their fixed-input replays, the 512-token chunk probe and both model modes. Require all 16 greedy, streamed and teacher winners, score gaps strictly below 0.02 and isolation gaps strictly below 0.10. Check both cache settings, all 11 low-effort cases including the unchanged 1,710/256 recall request, and all four tool choices. Use the vLLM 0.35.0 native contract. A complete forced named call must end with `stop`, automatic and required calls with `tool_calls`, and none with `stop` and visible text. Reject truncation. Inspect redacted frame summaries, convolution history and the unsplit comparison. Keep the 128-token no-tool request and 1,710/256 recall unchanged. Record the first differing layer, operation and position, especially positions 2, 5 and 6. Preserve failed evidence. Complete independent diagnostics and block dependants.
4. Only after every ordinary prerequisite passes, run the paired DSpark smoke, eager and graph jobs in order. Require exactly `none` and `dspark`, seven proposals, cache off, two prompts in reversed engine order, three warmups and five timed requests per full start, each with 1,024 input and 128 output tokens. Verify recovery, both slot orders, exact output IDs, positive acceptance counters and unchanged eager evidence. Check live proposal paths by phase separately from target FULL replay. Any live eager fallback in graph mode or missing replay blocks a speed claim.
5. If eligible and time permits, compare candidate overhead on matched workloads before considering a separate 1, 2, 4 and 16 user curve. Require ordinary correctness and capacity first. Never compare against a historical speed as if it were a paired control. Keep production qualification open without independent calibrated scores.

## Finish

Monitor through completion. Export redacted evidence after each phase and verify hashes and member checksums locally. Leave private logs, raw tensors, prompts, credentials and weights on the retained disk. Prefer shutdown over retrieval. Confirm provider **Stopped**, update the private ledger and report any unconfirmed billing exposure immediately. Finish the report offline with pass, failure and blocked counts, first reproducible divergence, replay evidence, paired decode rates, first-token and total latency, peak HBM, draft acceptance by position and the next best experiment. Report unmeasured results as unavailable. Do not publish results or change defaults.
