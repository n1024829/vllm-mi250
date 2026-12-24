# M1.2 · Exercise sustained Mini 256K chats and shared-prefix readers on one gfx90a die · 23 December 2026

**MI210 qualification passed; MI250 repeat tracked as M1.7.** [Runner](../../scripts/mini_histories.py) · [Slurm job](../../scripts/mini-histories.sh) · [Desktop contracts](../../tests/cpu/test_mini_histories.py)

The [previous MI210 study](2026-12-19-mi210-results.md#inkling-2-mini) measured one short burst. Run these as two separate jobs on one MI210 or MI250 gfx90a die. MI250 performance remains unqualified and is tracked as [M1.7](../../ROADMAP.md). Use the current [independent](../../configs/mini-256k.yaml) and [shared](../../configs/mini-shared-256k.yaml) profiles without overrides. Both use probabilistic DSpark, temperature 1, seven proposals and standard rejection. The historical shared run used greedy proposals. Compare only within a profile.

- **Independent chats**. Fill two different 262,144-token histories serially. Require zero cold hits and each history's own planted six-digit answer. Feed the actual output IDs back into each conversation for three overlapping two-client turns with 32 input tokens and 64, 64 and 512 forced outputs respectively. Require each cached prefix to include at least its prior prompt and match its own scheduler admission. Reverse conversation order in a fresh server. The final request uses 262,912 positions with 16 spare for in-flight verification.
- **Shared readers**. Fill a separate 262,144-token document plus the required 512-token producer suffix. Check retrieval, then run three solo groups and three groups of four with distinct 32-token suffixes and 256 forced outputs. Require exactly 262,144 cached tokens on every branch, correct recall, overlap and at most 168 scheduled rows for multi-reader calls. Reverse the load order in a fresh server.
- **Sampled recall**. Temperature 1 can occasionally omit every six-digit number without producing another conversation's code. A missing answer is retried with the same prompt and fresh fixed seeds for at most five retries, outside the timing groups; a clean answer with no foreign code is still required for every branch. A foreign code fails immediately, and exhausted retries fail the job. The first cold fill still requires zero cached tokens; recall retries may reuse the cached prefix. Each `complete.json` lists each branch's passing attempt; failed attempts remain in their private phase files.
- **Evidence boundary**. The synthetic keys give a known-answer retrieval check at early, middle and late positions across the three documents. They do not establish independent full-logit agreement, natural stopping or answer quality. Inspect the private outputs for cross-history contamination and grade generated code without executing it. The window cannot fit a longer answer at the final history length. Test longer natural answers with separately qualified headroom.

Inspect both `forward/complete.json` and `reverse/complete.json` per job. Report cold prefill and warm hit counts, first token, decode, total time and throughput separately per turn or reader count. Reject any cache miss, clipping, cross-chat answer, preemption, missing overlap or graph fallback. Require two clean passes with memory attributed to the allocated die before considering a second die. This job does not enable two-die serving.

## MI210 qualification · 24 December 2026

**Passed on one MI210 gfx90a die.** Both jobs ran at commit `8663815d0902ea4fbba8342f843484cc7f113df1` with SIF SHA-256 `ed0b77652d68b0220999e0e351dfb83476cadad24b7992cae3090e965a634a62`, wheel SHA-256 `2b38facc8688600839cde9e4d7eb93439be0d6161fc0e9f41b6df56dd29f7223`, site/build SHA-256 `2eb225eeea596061955428f91d71b46d5097b87cf0634c09afb766762dc73576`, MTP SHA-256 `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`, revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`, one AMD Instinct MI210 gfx90a device with 68,702,699,520 visible bytes. Both jobs passed the locked content check; their per-job stat-based snapshot identity digests were `03a024a92c69291372e1143d393b05f92eaf92e57f66f22ff5a07e12dc611044` (shared job `12025`) and `8374e56896d9f42d93e502b20d0a7fce377da6a370fecedfa6c27b06a1c06d52` (chats job `12026`). Both exited `0:0` with both order reports and complete graphs, memory and private evidence. The earlier job `12013` failed when one temperature-1 shared sample emitted no digits; the bounded same-prompt recall retry above resolved it, with all branches passing in both final orders.

- **Independent chats (job `12026`, `electra019`, 41m22s).** Cold fills had zero cached tokens: forward cold-0/cold-1 first token `473.70`/`479.16` s and total `475.22`/`480.90` s for 32 tokens; reverse cold-0/cold-1 `479.99`/`472.89` s first token and `481.55`/`474.63` s total. Both cold recalls passed on attempt 1. Warm two-client turns reused `262,144`, `262,208` and `262,304` cached tokens on both members (forced outputs 64, 64 and 512 respectively); no stops, preemptions, clipping, cross-chat codes, cache misses or graph fallback. Sampled peak HBM on the allocated die at PCI bus `0000:23:00.0` was `66,427,756,544` bytes forward and `66,427,764,736` bytes reverse (about 66.43 GB of 68.70 GB visible; telemetry also lists a separate host PCI device at bus `0000:83:00.0` peaking at 10,977,280 bytes).

| Order | Turn / cap | Hits | First token s, median (min–max) | Decode tokens/s, median (min–max) | Elapsed s, median (min–max) | Aggregate tokens/s, median (min–max) |
|---|---:|---|---:|---:|---:|---:|
| forward | 0 / 64 | 262144, 262144 | 1.15 (0.82–1.47) | 17.50 (17.26–17.73) | 4.75 (4.47–5.02) | 25.48 (25.48–25.48) |
| forward | 1 / 64 | 262208, 262208 | 0.92 (0.60–1.23) | 24.12 (21.74–26.50) | 3.55 (2.98–4.13) | 30.99 (30.99–30.99) |
| forward | 2 / 512 | 262304, 262304 | 0.86 (0.61–1.11) | 24.13 (23.63–24.63) | 22.04 (21.35–22.73) | 45.05 (45.05–45.05) |
| reverse | 0 / 64 | 262144, 262144 | 0.73 (0.56–0.90) | 18.18 (17.62–18.75) | 4.20 (3.92–4.48) | 28.57 (28.57–28.57) |
| reverse | 1 / 64 | 262208, 262208 | 0.82 (0.61–1.04) | 24.26 (21.32–27.20) | 3.46 (2.92–4.00) | 32.02 (32.02–32.02) |
| reverse | 2 / 512 | 262304, 262304 | 0.85 (0.60–1.11) | 24.13 (23.65–24.61) | 22.04 (21.36–22.71) | 45.09 (45.09–45.09) |

- **Shared readers (job `12025`, `electra025`, 29m41s).** The cold producer filled a 262,656-token prompt with zero hits in `468.09`/`469.24` s first token/total forward and `466.74`/`467.88` s reverse, emitting 32 tokens. All 16 recall branches per order passed within at most 3 fixed-seed attempts (10 retries per order, recorded outside timing groups; no foreign code). Every read branch hit exactly 262,144 cached tokens, every cohort overlapped, and multi-reader admissions peaked at 104 scheduled rows (limit 168). No stops, preemptions or graph fallback. Sampled peak HBM on the allocated die at PCI bus `0000:27:00.0` was `65,347,964,928` bytes forward and `66,409,152,512` bytes reverse (about 65.35/66.41 GB of 68.70 GB visible).

| Order | Readers | Requests | First token s, median (min–max) | Decode tokens/s, median (min–max) | Elapsed s, median (min–max) | Aggregate tokens/s, median (min–max) |
|---|---:|---:|---:|---:|---:|---:|
| forward | 1 | 3 | 0.33 (0.33–0.34) | 65.39 (38.18–65.95) | 4.23 (4.21–7.01) | 60.53 (36.54–60.83) |
| forward | 4 | 12 | 0.97 (0.47–1.22) | 18.57 (12.29–34.08) | 14.81 (8.71–21.25) | 48.24 (48.18–71.02) |
| reverse | 1 | 3 | 0.33 (0.32–0.33) | 65.68 (38.29–66.14) | 4.21 (4.18–6.98) | 60.86 (36.65–61.23) |
| reverse | 4 | 12 | 0.98 (0.47–1.70) | 17.00 (12.51–34.02) | 15.75 (8.50–21.37) | 50.07 (47.92–67.94) |

Draft surplus and FULL replay evidence cover widths `8` and `16` for chats and `8`, `16`, `24` and `32` for shared readers. Serving defaults and profiles are unchanged. This qualifies one MI210 die only; repeating both jobs on one MI250 die remains [M1.7](../../ROADMAP.md), and two-die serving remains untested.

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
