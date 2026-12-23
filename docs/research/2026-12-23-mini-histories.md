# M1.2 · Exercise sustained Mini 256K chats and shared-prefix readers on one gfx90a die · 23 December 2026

**Pending GPU evidence.** [Runner](../../scripts/mini_histories.py) · [Slurm job](../../scripts/mini-histories.sh) · [Desktop contracts](../../tests/cpu/test_mini_histories.py)

The [previous MI210 study](2026-12-19-mi210-results.md#inkling-2-mini) measured one short burst. Run these as two separate jobs on one MI210 or MI250 gfx90a die. MI250 performance remains unqualified and is tracked as [M1.7](../../ROADMAP.md). Use the current [independent](../../configs/mini-256k.yaml) and [shared](../../configs/mini-shared-256k.yaml) profiles without overrides. Both use probabilistic DSpark, temperature 1, seven proposals and standard rejection. The historical shared run used greedy proposals. Compare only within a profile.

- **Independent chats**. Fill two different 262,144-token histories serially. Require zero cold hits and each history's own planted six-digit answer. Feed the actual output IDs back into each conversation for three overlapping two-client turns with 32 input tokens and 64, 64 and 512 forced outputs respectively. Require each cached prefix to include at least its prior prompt and match its own scheduler admission. Reverse conversation order in a fresh server. The final request uses 262,912 positions with 16 spare for in-flight verification.
- **Shared readers**. Fill a separate 262,144-token document plus the required 512-token producer suffix. Check retrieval, then run three solo groups and three groups of four with distinct 32-token suffixes and 256 forced outputs. Require exactly 262,144 cached tokens on every branch, correct recall, overlap and at most 168 scheduled rows for multi-reader calls. Reverse the load order in a fresh server.
- **Sampled recall**. Temperature 1 can occasionally omit every six-digit number without producing another conversation's code. A missing answer is retried with the same prompt and fresh fixed seeds for at most five retries, outside the timing groups; a clean answer with no foreign code is still required for every branch. A foreign code fails immediately, and exhausted retries fail the job. The first cold fill still requires zero cached tokens; recall retries may reuse the cached prefix. Each `complete.json` lists each branch's passing attempt; failed attempts remain in their private phase files.
- **Evidence boundary**. The synthetic keys give a known-answer retrieval check at early, middle and late positions across the three documents. They do not establish independent full-logit agreement, natural stopping or answer quality. Inspect the private outputs for cross-history contamination and grade generated code without executing it. The window cannot fit a longer answer at the final history length. Test longer natural answers with separately qualified headroom.

Inspect both `forward/complete.json` and `reverse/complete.json` per job. Report cold prefill and warm hit counts, first token, decode, total time and throughput separately per turn or reader count. Reject any cache miss, clipping, cross-chat answer, preemption, missing overlap or graph fallback. Require two clean passes with memory attributed to the allocated die before considering a second die. This job does not enable two-die serving.

## Run the draft head

Budget **60–100 for chats and 35–65 for shared readers GPU minutes** plus queue time. Cold weight reads, graph capture, cache pressure and admission order can affect completion. Use a clean checkout at the SHA recorded in the draft PR. Build the [pinned Apptainer image](../../deploy/apptainer/README.md) from that checkout and retain the build log including the wheel SHA-256. Set `HEAD_SHA` to the recorded SHA, `SIF` to that image, `WEIGHTS` to the locked Mini directory with the original bundled `mtp.safetensors`, and `SCRATCH` to a new private directory on shared storage outside Git. Use absolute paths and leave the checkout fixed for the job.

~~~bash
set -eu
umask 077
export HEAD_SHA WEIGHTS SIF SCRATCH
mkdir -m 700 "$SCRATCH"
~~~

Submit from the checkout root with Apptainer on PATH. Keep port 18080 free on the compute node. Run the second command after checking the first allocation has released.

~~~bash
sbatch --partition=MI210 --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 \
  --time=02:30:00 --no-requeue --output="$SCRATCH/histories-%j.log" \
  --export=PATH,HOME,HEAD_SHA,SIF,WEIGHTS,SCRATCH scripts/mini-histories.sh chats
sbatch --partition=MI210 --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 \
  --time=02:00:00 --no-requeue --output="$SCRATCH/histories-%j.log" \
  --export=PATH,HOME,HEAD_SHA,SIF,WEIGHTS,SCRATCH scripts/mini-histories.sh shared
~~~

The [worker checks](../../tests/helpers/mini_live.py) require one visible gfx90a, the pinned vLLM build, locked weights, BF16 target and draft KV and matching worker dispatch. Check the default target's 16 teacher winners, every gap strictly below 0.02 nat and identical streamed IDs before collecting timings. Verify live draft replays and target FULL widths. Observer and telemetry overhead remains in these diagnostics.

Keep raw inputs, outputs, traces and logs private. Record commit, wheel, SIF digest, job, hardware, flags, coverage, medians and min–max separately per order in a dated follow-up. Confirm sampled memory against the allocated device. Missing or ambiguous memory data cannot qualify capacity. A nonzero exit or missing order report is incomplete. Stop on drift, missing evidence or a device fault. Cancel a stuck job with `scancel`, check release with `squeue` and `sacct`, then restore the previous image and default settings. No serving defaults change.
