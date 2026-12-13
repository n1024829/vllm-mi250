# Historical MI210 session for Inkling 2 Mini

The December 12 session has ended. Its authorisation, timers and budget are expired. For a new run, use the [Mini and DSpark session prompt](mi210-next.md). Keep machine identifiers and the current ledger private.

When I explicitly ask you to execute this prompt, run one session from this checkout. I will be completely unavailable for the first eight hours. Work autonomously through that period and continue beyond it when needed to reach a useful stopping point. Finish early if the evidence is complete or further progress requires a decision. This file alone gives no authority to spend money.

Focus on ordinary Inkling 2 Mini and DSpark. **Park DFlash2 for the entire session**, including after I return. Leave its implementation and existing files intact. Do not transfer its checkpoint, mount it, run its dedicated tests, benchmark it, debug it or use it as a fallback. This scope takes precedence over older runbooks and launchers.

## Scope and clock

Use only the existing WiLine VM with one 64 GiB MI210, TP1. Verify its name and ID against the private ledger in the provider account. The original session allowed one start from Stopped, a one-time scheduled graceful stop, an earlier normal stop and status checks. Preserve its disk and IP. No other machine, restart, extension, force stop, deletion, new API key, paid add-on or public endpoint. If already running and unrelated to this session, leave it alone.

Record T0 in UTC when you receive the execution request. At T0 + 8 hours, if still running, send a brief progress update with the current experiment, evidence so far, remaining budget and expected stopping point. Keep working without waiting for a reply. Do not wake or restart a completed session for this update.

**Stop on evidence.** The main deliverables are a fresh ordinary Mini correctness result, a reproducible explanation or smallest witness for each failure, and a matched DSpark verdict or precise blocker. Complete the eligible follow-ups below. At each milestone, name the next question and the measurement that can answer it. Beyond eight hours, finish a comparison already in progress, verify a specific fix, or complete a high-value confirmation on fresh engines. Avoid starting an open-ended tuning sweep. If only offline analysis, unchanged failures, missing external evidence or speculative ideas remain, export and stop immediately.

Use 12 hours as a conservative emergency ceiling for this session. Count preparation, boot, idle time, retries, transfers and shutdown. Reconcile the latest ledger and provider events with the project ceiling before starting. Set H to T0 plus the smaller of 12 hours and the remaining authorised budget. Save these absolute UTC cutoffs locally and on the VM. Never reset them on resume. If no useful job fits, leave the VM stopped.

| Latest time | Required action |
|---|---|
| H − 75 min | End all experiments, including retries. Begin final export immediately if still running. |
| H − 30 min | End transfers and request a normal WiLine stop even if export is incomplete. |
| H − 20 min | Independent provider stop fallback must fire by this time if still running. |
| H | Confirm provider state and record any unresolved exposure. Never extend or restart for retrieval. |

Before incurring charges, verify a way to issue the normal stop and arrange a stop that survives loss of this chat, the PC and SSH. Prefer a one-time provider schedule. An existing authorised scheduler that issues a graceful provider API stop for this exact VM is also acceptable. Check that its access lasts through the stop time. If the stop can only be armed after boot, verify that capability and access beforehand, then arm and read it back immediately on start. If arming fails, issue the normal stop immediately. A timer that outlasts this window, a previous session's temporary key, a guest poweroff or a job watchdog alone is insufficient. Use existing authorised access only. If no reliable provider stop is available, finish the offline preparation and report that blocker without starting. Never expose credentials. Confirm the stop target and UTC time, including any date rollover.

## Prepare before starting the VM

1. Read `TASKS.md`, `REVIEW.md`, `REVIEW-RUNBOOK.md`, `TESTING.md` and the latest `runs/wiline-mi210-*/ledger.md` and `REPORT.md`. Earlier rental prompts, budgets and stop times are historical. Preserve all working changes. Create a unique local `runs/wiline-mi210-<UTC>-overnight/` with a ledger, immutable plan, commands and resumable job status.
2. Verify `staging/mi210-review-20261212.tar.gz` against its sidecar and SHA-256 `d82cfe400b08ad23fcc69bd640c794c136891f6c680f9f3ee9b169b5ac289fd0`. Use a fresh extraction. It includes the full tests and `staging/verify-{stock,graph-control,measured}-1/site`. Use measured E as the diagnostic control and graph-control A for comparison. Check the manifests, launch settings and source against the extraction. Keep the snapshot frozen even if this checkout changes. Run the scoped offline CPU tests. For the synthetic rehearsal use the `fake` helper in `scripts/dspark-rehearse.py` with `method="dspark"` explicitly for smoke, eager and graph. Its default includes both drafts.
3. Prepare and rehearse a single sequential queue in the new run directory. The generic campaign runner and `scripts/mini-queue.sh` each cover only part of this work. Use the review runbook commands under a persistent VM-side supervisor with a separate deadline watchdog. Verify a simulated failure allows the next independent step, an overlong step is refused, a disconnect cannot duplicate work and the exporter preserves failure records. Use a lock, explicit HOME and working directory, per-job logs, exit codes, heartbeat, device telemetry and uniquely labelled owned containers. Check evidence permissions, including root-written files. Bound every operation. Admit a job only if its timeout plus cleanup fits before the work cutoff. Stop only this run's processes and containers.

## On the verified host

Use existing SSH with strict host-key checks. Verify hostname, clocks, idle GPU, device identity, free HBM, RAM, disk, Docker, ROCm and a writable persistent evidence path. Check the independent stop and watchdog before launching. Keep at least 20 GiB disk free. Limit new evidence to 8 GiB and cumulative transfers to 8 GiB or any stricter existing allowance. Track usage, leave room for export and skip oversized traces. Use the cached pinned vLLM 0.35.0 / ROCm 10.1 image and verified Mini snapshot. No image pulls, target download, upgrades or full Small/Ergo runs.

Transfer only the verified bundle, session helpers, needed offline test dependencies and, if missing, the DSpark config and MTP from `staging/dspark-mini-mtp` on this PC. Verify digests at the destination and keep MTP separate from Mini. A missing or invalid MTP blocks only DSpark. Use offline, isolated Docker runs and read-only weight mounts. Never execute generated tool calls.

Once the first job has started, send me one short update with the VM, verified stop mechanism and UTC cutoffs, queue heartbeat and results path. Keep working without waiting for a reply. If a new permission is needed while the VM is running, continue safe independent work and stop early if blocked. Never leave it running to wait for me.

## Run in priority order

Use fresh result paths for every mode and attempt. Set `CDNA2_PLUGIN_SITE` explicitly, set `INKLING2_MINI_CHECKPOINT` to the verified target and unset `INKLING2_DFLASH2_CHECKPOINT` for the entire queue. Retain the standard shared plugin registration and parser checks, which reference multiple supported profiles without loading draft weights.

For each pytest tier, pass explicit files from the extracted root. Build the argument list with the following Python snippet for each `tier` in `cpu`, `runtime_cpu`, `gpu`, `architecture` and `model`. Append the arguments to the appropriate local or container Python command. Record intentional exclusions and report the actual coverage. The repository's collection hook can override pytest's ignore glob.

~~~python
from pathlib import Path
files = sorted((Path("tests/tiers") / tier).glob("test_*.py"))
if tier == "cpu":
    files += sorted(Path("tests").glob("test_*.py"))
selected = [p.as_posix() for p in files if not p.name.startswith("test_dflash")]
assert selected
pytest_args = ["-m", "pytest", "--tier", tier, *selected]
~~~

1. **Setup and device checks.** Follow Host preflight in the runbook. Verify Mini with `python3 -m cdna2 doctor --checkpoint "$INKLING2_MINI_CHECKPOINT" --verify-sha`. Run the installed parser, runtime_cpu, registration with `--gfx90a`, gpu and architecture tiers. Record skips and failures. If the no-device parser fails specifically on device visibility as before, preserve that failure and check the device-visible parser and plugin separately. Verify actual worker dispatch, quantisation, three passes and 48 visits before trusting model results.
2. **Ordinary Mini correctness.** On E, run the TP1 model tests in eager and decode-graph modes, with the original cache-off and cache-on cases. Capture JUnit and raw diagnostics. Check all 16 streamed and teacher IDs, absolute logprob gaps below 0.02, isolation below 0.10, tool choices and all 11 application cases. Run ordinary and unsplit layer probes. Trace positions 2 and 6 through layer 0 attention and layer 5 convolution, including split partials, history and rounding. Replay the unchanged 1,710-input, 256-output low-effort recall case. Keep effort and token-limit controls separate. Use the eager 512-token chunk probe if host RAM allows. Preserve the first failing example and exact replay. A missing calibrated independent reference leaves qualification open.
3. **DSpark versus ordinary Mini.** Use the commands below. The bundled `scripts/dspark-mi210.sh` requires both drafts, so do not launch it. Confirm the DSpark runtime and kernel tests passed. Select E, set `INKLING2_DSPARK_CHECKPOINT` to the verified MTP directory and use a fresh absolute `CDNA2_RESULTS` shared by these three steps. Queue each separately with its own timeout and require the previous step to pass. The control is included automatically.

   ~~~sh
   bash scripts/rocm-python.sh -m cdna2.spec_bench --method dspark --mode eager --smoke --output /results/smoke
   bash scripts/rocm-python.sh -m cdna2.spec_bench --method dspark --mode eager --output /results/eager
   bash scripts/rocm-python.sh -m cdna2.spec_bench --method dspark --mode decode-graph --eager-results /results/eager --output /results/graph
   ~~~

   Require exactly `none` and `dspark` in the plan, greedy TP1, seven proposals, BF16 KV, cache off and 1,024 input / 128 output tokens. Check exact control IDs including warmups, rejection recovery, both slot orders and held-out text, verified bindings and positive acceptance counters. Require matching eager evidence before graph and verify target and draft replay separately. Never report speedups for failed pairs. On divergence retain the earliest witness and check capture visits, KV slots and rejected suffixes. Unset `INKLING2_DSPARK_CHECKPOINT` before subsequent ordinary work.

4. **Targeted follow-up.** Prioritise a reproducible cause of an ordinary or DSpark failure. Use the 256 and 1,024 chunk budgets to test a specific hypothesis. If expert arithmetic passes, compare `waves-3` with `waves-3-nv16` using `cdna2.packed_timing --schedule` on E. Require identical projection bits before interpreting timing. Profile separately. Keep 37.66 tokens/s as historical context. Never claim a fresh speedup against it.
5. **Throughput and confirmation.** Only after ordinary correctness, isolation and capacity checks pass, run `cdna2.bench curve` at 1, 2, 4 and 16 concurrent users, three trials then five for confirmation if feasible. Record per-user and aggregate rates, first-token latency, overlap, context controls, replay and peak HBM. Run the bounded mixed test once if eligible. Reject starvation, preemption, missing observations and partial cohorts. If the comparison is justified and fits as a complete set, run the A0, E0, E1, A1 serial comparison from Profile decision with two fresh starts, held-out input, six warmups and ten timed requests per build.

## Failure handling and finish

Monitor the VM-side queue through completion. After reconnecting, inspect the existing lock, heartbeat, timers and receipts first. Retry a transient failure once after diagnosis. Preserve failures and continue independent tests. Existing score or recall failures allow isolated draft diagnostics against a healthy same-build control. New isolation failures, corrupted state or wrong dispatch block dependent work. On an unhealthy device or loss of shutdown protection, stop work and request a normal provider stop immediately. Never relax thresholds, skip checks to manufacture a pass or change serving defaults. If evidence isolates a defect, test one minimal reversible fix in a separate copy with a new build identity. Save the diff and rerun the original failing case and relevant regressions. Keep the original results intact. No commits, pushes or publishing.

Checkpoint results after each phase. Copy small redacted evidence bundles back early and verify SHA-256 and member checksums locally. Include command lines, hashes, test failures, draft counters, replay, timing, telemetry and the next-run queue. Check the export list explicitly for new diagnostics. Keep private prompts, raw tensors, unrestricted traces, credentials and weights out of exports. If transfer fails, preserve the exact remote recovery paths on the retained disk. Shutdown takes priority.

Verify WiLine shows **Stopped** for the exact machine and record the stop event and time. Remove only this session's pending fallback after confirmed stop. If unconfirmed, report the last observed state and possible billing exposure promptly. Update the local budget ledger conservatively. Finish analysis offline and write `REPORT.md` with measured results, failed and unrun tests, evidence locations, transfer verification, shutdown status and the single best next experiment. For each valid comparison report sample counts, decode tokens/s, first-token and total latency, peak HBM, exact token parity and draft acceptance by position where applicable. Distinguish diagnostic results from qualification. Keep default settings unless separately authorised.
