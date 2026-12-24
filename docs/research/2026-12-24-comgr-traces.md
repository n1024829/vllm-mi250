# R1.22 · Compiler initialization in private loader traces

The [12079 experiment](https://github.com/n1024829/vllm-mi250/pull/50)
compared two import orders. Its diagnostic printed selected glibc loader
initializations and a separate tail. The same initialization can appear
twice. Counting library names across processes also conflates distinct
interpreters. The [12081 failure](https://github.com/n1024829/vllm-mi250/pull/50#issuecomment-8034133172)
has no corresponding per-child trace.

Replaying the two sections of the 12079 excerpt separately, the baseline
had three matching lines but only two distinct paths in one process.
The torch-first section had three matching processes with one path each.
This agrees with the original order comparison. It cannot resolve the
later TP2 failure.

Run `python scripts/comgr_traces.py "$TRACE"` locally on a private,
already collected glibc `LD_DEBUG=libs` trace. Use one invocation per
capture and PID namespace. Never concatenate jobs, restart attempts or
reused PIDs. Preserve the original privately. No collection or retry occurs.

Count only absolute `calling init:` paths for `libamd_comgr.so` and its
numeric versions. Repeated identical paths count once per PID. A process
with multiple paths warrants checking file identities and loader order.
Aliases can refer to one file, a truncated trace can omit a provider, and
initializations can occur at different times. The counts cannot establish
concurrent mappings, attribute an abort or qualify a job.

Exit 0 reports observations, 1 means no matching initialization, and 2
withholds results on unreadable or ambiguous input. Limits: 8 KiB per line
and 256 matching processes. No paths or process IDs in the report.
Rollback by omitting this offline tool. No runtime or GPU change.
