# Next GPU session · Inkling 2 Mini on one MI210

For any failure, start the [CPU repair and GPU retest procedure](mi210-prefetch.md#cpu-repair-and-gpu-retest) while independent work continues. Keep the first failure and the new attempt separate.

**Next fresh session.** Use the [seven-hour queue](mi210-prefetch.md) with `scripts/mi210/decode_queue.py` and `--reserve64-zero --short-eager --seven-hour`. Expect 5 h 18 min including setup and cleanup. Preserve the 18 gates, both response probes, all 14 graph and 11 eager model checks, and the fixed DSpark reference. Capture routes, verify kernels and compare eligible experts at one and two clients with seven bundled proposals. Run `packed16`, `exact16`, then **`loop-down` at job 27**.

Use the [remaining budget](../MI210-PLAN-1216.md#decisions-while-running) for the startup audit, route sensitivity, projection wins, paired prefill sizes and the host checksum pilot. Protect 75 minutes for shutdown and close early. Defer predictive application comparisons, repeat profiles, four-proposal trials and confirmation runs. Follow the [sealed package instructions](mi210-prefetch.md#sealed-package) for planning, rehearsal, supervision and reporting. New authorisation is required.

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
