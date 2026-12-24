# R1.19 · Review interrupted allocations

On 24 December MI210 job 12078 ended `FAILED 0:9` while its peer
12077 ended `FAILED 1:0`. The signal identifies SIGKILL. Accounting
alone cannot attribute it to host memory, device memory or the peer.

Use a private empty directory and one verified numeric job ID. Capture
both commands successfully in the same cluster and account. Discard
both files on error. Check submission time and ownership separately.

```sh
squeue --me -h -o '%i|%T' > all.queue &&
awk -F'|' -v job="$JOB" '$1 == job' all.queue > job.queue &&
sacct -nP -j "$JOB" -o JobIDRaw,State,ExitCode > job.accounting &&
python "$CHECKOUT/scripts/slurm_accounting.py" "$JOB" job.queue job.accounting
```

Only ordinary single jobs are supported. An empty filtered queue can
also mean stale or incomplete data. A live COMPLETING row takes priority
over terminal accounting. If cleanup persists beyond the site's normal
window, give the operator both snapshot times and the job ID privately.
Confirm release with the scheduler before touching a worker or claim.
Refresh ambiguous snapshots manually. Check step accounting, MaxRSS,
cgroup events and the earliest worker failure before attributing a kill.
An OOM state on a step warrants investigation even with a clean parent.

No controller integration, qualification, retry or resource release.
Keep the original workload and device evidence gates. Roll back by
omitting this optional offline report.
