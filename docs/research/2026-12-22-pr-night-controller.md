# R1.10 · Draft controller checks · 22 December 2026

The [controller](../../scripts/pr_night.py) now keeps other contributors’ assignments out of authored mode. It reads the start and completion lines separately from the short log excerpt. A long error can move the start line outside the excerpt. A success still requires a matching commit, probe, successful Slurm state and zero exit code. Local home names containing spaces are removed from the filtered text.

## Desktop validation

Run `python -m pytest --tier cpu tests/cpu/test_pr_night.py`. All 28 checks passed on Windows using simulated commands, synthetic data and temporary files. Linux runs the retry test with a real directory symlink. The Windows fixture simulates creation of that link and checks its intended destination and the attempt's commit. No cluster, inference, credentials or GitHub writes were used in these tests.

The cancellation tests model a job that stays visible, an unavailable queue, delayed release and an ambiguous submission response. Only a confirmed release clears the active record. A failed check can leave a record even if the scheduler has already released the job.

## Controller verification and rollback

No kernel, profile or model changed. GPU qualification is unnecessary for these controller-only changes. Before unattended use, install the controller and worker together and follow the [operator guide](../guides/pr-night.md). Compare `pr-night list` with `pr-night list --authored` on the intended account. Confirm that drafts assigned exclusively to another contributor stay excluded. For an eligible boundary draft, use `pr-night preview --pr 7 --probe boundary` to check checkout and scheduling without allocating a GPU.

The queue regression test simulates 36 hours waiting for an allocation. It requires the controller to keep tracking the original job through completion. Slurm still limits execution time once the job starts.

If separately exercising the operating path, budget 15 minutes for one MI250 boundary job plus queue time. Use one attempt with repairs disabled. This involves paid inference and a planning comment. Inspect the matching head and worker log, require exact peer isolation in both orders, and verify successful accounting. A missing completion line fails the check. Never treat the probe as full model evidence.

Use `pr-night stop` to interrupt a pending campaign. Verify release using the recorded name and job ID with `squeue --me` and `sacct`. If an active record remains, inspect the job and worker before following manual recovery. Restore the prior controller and worker together only after confirming that no campaign is active. Keep private evidence outside Git.
