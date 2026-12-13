# D · Prepare the reversed scheduler comparison

Follow the [shared CPU instructions](README.md#shared-instructions-for-every-task). Work on `codex/cpu-scheduler`. This task can start immediately.

**Build a dry plan and offline comparison command for the next scheduler sweep.** The [first scan](../mi210-diagnostics.md#prefill-scan-results) used one launch per budget. The leading two settings differed by just 22 ms to first token at 8K.

Read `scripts/mi210/prefill_scan.py`, `scripts/mi210/short_pair.py`, `tests/tiers/cpu/test_mini_prefill_scan.py` and the original checkout’s redacted `scan/audit.json` if available. Keep this separate from the fixed 512-token kernel comparison in E.

1. Produce a deterministic, non-executing plan for **512 → 4,096 → 2,048 → 8,192**, one fresh server per setting, same build, 8,320 context, one client, TP1, BF16 and cache off. Use the existing profile and request schedule, including one warmup and three measured streams per input length, 1,024 and 8,192, with 32 outputs. Generate configuration data only.
2. Reuse scan validation and comparison. Require the full expected order for a completed repeat and separate historical and repeat records. Check warmup and measured prompt/output digests, effective scheduler, replay evidence, launch identity and peak memory coverage. Explicitly list any evidence missing from existing receipts. Do not fabricate a repeat from the original five settings.
3. Report median first-token time, total latency, decode rate and peak memory by length and setting. Show the marginal benefit over 512 and 4,096. Flag inconsistent ordering, mismatched builds or IDs, and inconclusive differences. Keep results from separate launches distinct from within-launch repetitions.
4. Test complete synthetic sweeps, ties, reversed rankings, missing controls, duplicates, wrong order, missing memory, changed warmup output, skipped replay and mixed 16K data. A partial or mismatched run cannot select a winner. Leave the launcher defaults unchanged.

**Own only** `scripts/cpu_scheduler.py`, `tests/tiers/cpu/test_cpu_scheduler.py` and `prompts/parallel-cpu/results/D-scheduler.md`. Run your new tests plus `test_mini_prefill_scan.py` and `test_mini_short_pair.py` from the CPU tier. Include the dry-plan invocation and decision table.
