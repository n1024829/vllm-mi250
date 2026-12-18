# Next MI210 session · Mini 256K followed by wave64

**Use two separate packages in this order on the same authorised boot.** Finish the BF16 256K diagnostic first. Close and review that experiment before starting the 4K router comparison. No rental, transfer, execution, extension or promotion is authorised by this plan.

| Order | Package | Jobs | Time ceilings |
| --- | --- | --- | --- |
| 1 | [cache1](../runs/mini-256k-prep-1218/cache1/release/mini-study.zip) | boundary → headroom → long-headroom | 30 + 30 + 165 min |
| 2 | [wave64](../runs/wave64/release/mini-wave64.zip) | micro, including parity and graph replay | 15 min |
| 3 | wave64 | bf16-0 → argmax-0 → packed-0 → compare | 45 min per launch |
| 4 | wave64 | packed-1 → argmax-1 → bf16-1 → compare | 45 min per launch |

### Before booking

Read the [latest diagnostic and shutdown record](../runs/wiline-mi210-20261218T122100Z-long/REPORT.md) and [ledger](../runs/wiline-mi210-20261218T122100Z-long/ledger.md). Reconcile pending billing. Require fresh authority, one supervisor lock, an independent verified shutdown mechanism and an absolute UTC end. The old timer exception expired. Keep the last 75 minutes for collection and shutdown. Pass the same hard end to both packages and enforce the earlier work cutoff externally.

Run `python -B -m scripts.mi210.mini_next` locally. This [offline check](../scripts/mi210/mini_next.py) verifies both ZIPs, every manifest member, plan identities, compatible model and runtime locks, and the private inputs. Use the [ordered queue](../runs/mi210-next/queue.json) and compare its pins with the fresh output. It never starts jobs. Check both deliveries independently before executing any archive code. Reject unrecognised files, links and unsafe extraction paths. Keep the ZIPs, extractions, writable caches and results in separate directories. Use a fresh network-disabled container for each job. Verify the retained image, vLLM 0.35.0+rocm101, Torch 2.13.0+rocm10.1.0, target, draft, hardware identity and idle state.

The combined ceilings total 585 minutes including the reserve, before setup and reviews. Allowing 30 minutes for those gives a conservative 10 h 15 min planning figure. Actual jobs may finish much earlier. Recheck time before each job. After 256K, the microbenchmark alone needs 90 minutes remaining including the reserve. Allow 225 minutes for micro plus one complete trio, or 360 for micro plus both trios, before overhead. Prioritise 256K, then micro, then a complete first comparison. Record omissions and keep the original end.

### 1. BF16 cache diagnostic

Use **cache1** from the table. The previous headroom handoff's `final` and `mixed2` archives have older probes. Take the manifest and canonical plan hashes from the cache1 entry. Keep seven greedy DSpark proposals, sampled target, packed NVFP4 projections and BF16 KV. Mount this extraction read-only at /study, verified Mini at /model, the draft at /mtp and the [private inputs](../runs/cpu18/inputs.private.json) at /inputs/inputs.private.json. Use a fresh /results, per-job writable cache paths, /study as cwd and PYTHONPATH, PYTHONDONTWRITEBYTECODE=1 and ROCR_VISIBLE_DEVICES=0. Set MODE from the queue and supply the cache1 MANIFEST, PLAN and absolute END_EPOCH.

~~~python
import os
from pathlib import Path
from cdna2.io import digest
from scripts.mini_headroom import settings_for
from scripts.mini_study_device import supervised
from scripts.mini_study_package import verified_plan

mode, manifest = os.environ["MODE"], os.environ["MANIFEST"]
plan = verified_plan(manifest)
if mode not in ("boundary", "headroom", "long-headroom") or plan["mixed"] or digest(plan) != os.environ["PLAN"]:
    raise ValueError("Wrong cache diagnostic")
if mode == "long-headroom":
    cfg = settings_for(plan["servers"]["long"]["bf16/greedy"], Path("/results/rebuild"))
    if cfg["site_sha256"] != "3d0fce7b6780c25d738d9e578076ce1b2277ec31a04552dfd8352608de038215":
        raise ValueError("Wrong cache probe")
supervised(Path("/inputs/inputs.private.json"), Path("/results")/mode,
           end=int(os.environ["END_EPOCH"]), manifest=manifest, diagnostic=mode)
~~~

Review the expected 3,840 + 256 exact-fit clipping separately. Require the 3,824 control and both 4,112-window cases to pass and compare both complete output digests with `compare_short`. Check recovery, the shrinking replay, 16K reuse and one cold 256K fill at 262,928. Require retrieval hits of 0, 262144, 262144 and 262624. Preserve the validated 512-token suffix before checking the 32-token branches at one and four readers for both seeds. Require 262,144 hits for each warm request. Keep diagnostic.json, warm-512.private.json, the server's cache-lookups.jsonl, failure records and completed evidence private. Inspect the lookup bound, history key comparison and independent group lengths if the previous 245,760-hit miss recurs. A miss remains a failed branch.

### 2. Independent wave64 comparison

Close the 256K experiment, verify collection and review the outcome. Never chain directly from an error. An isolated cache miss can be recorded as a failed 256K result and reviewed separately from the 4K benchmark. Stop for unresolved execution errors, unsafe hardware, incomplete cleanup, lost supervision or insufficient time. Confirm all previous servers and containers exited and the GPU is healthy and idle. Keep the diagnostic out of router comparisons and component qualification.

Switch /study to the independently checked wave64 extraction and /results to a **fresh wave64 results root** shared across its own steps. Switch MANIFEST to the wave64 digest and set END to the same END_EPOCH. Follow the [wave64 commands](../MINI-WAVE64.md#stage-1--component-timing) for each job in the table. Only proceed to serving after the micro receipt passes. Use fresh 4K greedy runs at one, two and four clients. Each arm uses its own site and output directory. Report each trio in bf16, argmax, packed order. Require matching outputs, graph evidence and selector dispatch. Keep raw streams private.

Collect and verify both result sets separately. Shut down normally, verify provider Stopped, preserve disk and address and reconcile usage. Keep all serving defaults unchanged. The later Small, Ergo and Nano work still needs a separately qualified Mini study.

## Historical Mini study and component gates · 18 December 2026

The following earlier plan is retained for reference. It does not schedule extra jobs for the two-package session above.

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
