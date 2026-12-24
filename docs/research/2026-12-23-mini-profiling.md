# M1.3 · Inkling 2 Mini profiling, 23 December 2026

**Profile the one-token tail at 513 as well as the 256-token tail at 768 on one MI210 die.** Keep the 512-token default. In the archived single-order run, 1,024 reduced paired median first-token time above 512, while decode and total deltas changed sign across pairs. The counterbalanced reverse launch and kernel traces were collected on MI210 in the 25 December run below; any MI250 comparison stays separate under M1.7.

## What the 72 archived streams show

I replayed the [21 December target-only fallback](2026-12-21-mi210-followup-results.md#inkling-2-mini--independent-25-target-fallback) with the [new reducer](../../scripts/mini_profile.py). Both workers recorded one MI210, vLLM 0.35.0+rocm101, the same plugin hash, BF16 KV, no draft and no fusion. The private `streams.json` SHA-256 is `b6cef416d8ea2b6f27f0a118972740c20f1fa70d34f562c21bad5dea28f4ea04`. Run `python -m scripts.mini_profile report "$STREAMS"` with this file and the installed wheel to reproduce the table.

Each cell gives the median and range in milliseconds of **1,024 budget minus 512 budget**. Pair each of three exact prompts in ascending and descending length sweeps before taking the median. Negative means faster with 1,024. All 18 prompt identities and eight-token continuations matched. The earlier workers always launched 512 first.

| Input tokens | Client first token | Server prefill | Client per output token after first | Client total |
|---:|---:|---:|---:|---:|
| 511 | +1.63 (−1.13 to +4.90) | +1.54 (−0.80 to +2.55) | +24.93 (−12.75 to +35.79) | +175.28 (−87.56 to +252.36) |
| 512 | +1.87 (+1.42 to +11.63) | +2.06 (+1.33 to +5.17) | +26.78 (+23.56 to +35.06) | +188.97 (+166.46 to +249.67) |
| 513 | −174.63 (−190.10 to −172.25) | −178.53 (−189.38 to −173.63) | +13.06 (+1.13 to +19.34) | −90.03 (−164.32 to −39.90) |
| 767 | −48.54 (−58.72 to −39.86) | −50.64 (−58.18 to −47.51) | −8.59 (−18.63 to +6.33) | −111.47 (−181.92 to −3.59) |
| 768 | −55.51 (−72.96 to −45.71) | −58.40 (−72.28 to −52.73) | −8.26 (−13.70 to +16.76) | −113.36 (−168.81 to +71.59) |
| 769 | −48.34 (−65.07 to −42.31) | −48.52 (−65.07 to −41.90) | −14.80 (−28.56 to −4.45) | −160.55 (−247.62 to −74.95) |

At 768 the first-token gain tracks server prefill, and both neighbours also improved. This comparison cannot isolate a 256-row kernel regression. The [earlier tuned prefill study](2026-12-19-mini-chunks.md) changed expert dispatch. Here only the scheduler budget changes. Compare the recorded chunk sizes, projection and expert calls, attention kernels and gaps before proposing a kernel change. Look at decode separately at 512 and 768. Summed kernel times can overlap, and gaps alone do not identify a host stall.

## Requested MI210 GPU run

Use a clean checkout of the pushed draft SHA and [build the pinned Apptainer image](../../deploy/apptainer/README.md) from it. Record the commit, installed wheel digest from the build log and SIF SHA-256 in the PR. Keep the checkout fixed until completion. Use one MI210 die (`--partition=MI210`, gfx90a), TP1, default eager target, 4K context, BF16 KV, prefix caching off and greedy outputs, with no draft and no fusion. Allow **45–60 GPU minutes** for eight fresh starts, checks, 144 timed streams, 16 traces and cleanup. Cold checkpoint reads and trace export are uncertain. Reserve 90 minutes within site limits. Confirm the MI210 partition, one-device allocation and memory entitlement before launch and check existing jobs and receipts first. Never submit a batch that can route to MI250; any MI250 comparison remains separate under M1.7.

Set `HEAD_SHA` to the exact revision in the PR, `SIF` to its image, `WEIGHTS` to the locked Mini snapshot and `SCRATCH` to a fresh private shared directory outside Git. Use absolute paths. From the checkout root submit this job with Apptainer on PATH.

~~~bash
set -eu
umask 077
export HEAD_SHA SIF WEIGHTS SCRATCH
mkdir -m 700 "$SCRATCH"
sbatch --partition=MI210 --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 \
  --time=01:30:00 --no-requeue --output="$SCRATCH/mi-profile-%j.log" \
  --export=PATH,HOME,HEAD_SHA,SIF,WEIGHTS,SCRATCH <<'JOB'
#!/usr/bin/env bash
set -euo pipefail
umask 077
[[ ${SLURM_JOB_PARTITION:-} == MI210 ]]
test "$(git rev-parse HEAD)" = "${HEAD_SHA:?}"
test -z "$(git status --porcelain)"
git rev-parse HEAD
sha256sum "$SIF"
export TRITON_CACHE_DIR=/scratch/triton TORCHINDUCTOR_CACHE_DIR=/scratch/inductor
export VLLM_CACHE_ROOT=/scratch/vllm HF_HOME=/scratch/hf HF_HUB_OFFLINE=1
export PYTHONDONTWRITEBYTECODE=1 VLLM_NO_USAGE_STATS=1
args=(--rocm --cleanenv --pwd /study)
for key in ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL; do
  if [[ -v $key ]]; then args+=(--env "$key=${!key}"); fi
done
args+=(--bind "$WEIGHTS:/models:ro,$SCRATCH:/scratch,$PWD:/study:ro")
args+=(--env "SLURM_JOB_ID=$SLURM_JOB_ID,SLURM_JOB_PARTITION=$SLURM_JOB_PARTITION")
apptainer exec "${args[@]}" "$SIF" python -m scripts.mini_profile run --checkpoint /models --output /scratch/study
JOB
~~~

Leave scheduler device visibility intact and keep port 18080 free on the compute node. The runner verifies the checkpoint, installed build on each worker, pinned runtime, single MI210 gfx90a and unfused target dispatch. The two initial workers must pass the [16 teacher decisions](2026-12-22-mini-untuned.md) with matching winners and gaps strictly below 0.02 nat, all singles and both batch orders. Every subsequent worker repeats the teacher and singles checks. Continuations must match IDs and pass the existing isolation limit of less than 0.10 nat.

1. Time **512 → 1,024** and **1,024 → 512** in four fresh unprofiled workers. Each worker runs both length directions. Report the median and range for each budget and paired difference by length in each order, including queue, prefill, first token, time per subsequent token and total. Rebuild using `report forward.json` and `report reverse.json --reverse` in the same CLI. A useful follow-up requires lower paired median first-token time at 768 in both orders. The review flags order reversals for all five metrics, positive median regressions for queue, prefill, decode and total, and missing first-token improvement at 768. Treat any reversal or median queue, prefill, decode or total regression at a boundary as a reason to keep the default.
2. Use two separate profiled workers for attribution. Capture the first prompt per length with one output for prefill, then seven decode steps at 512 and 768. Require the exact scheduler steps for each budget, no graph launches and timed GPU kernels. Inspect both `trace-*/kernels.json` files and check the underlying trace symbols before assigning a cause.
3. A missing `complete.json`, failed job or partial pair is incomplete. Preserve partial records privately, correct the cause and restart in a fresh directory. Stop on drift, device failure, missing evidence or changed weights. Cancel a stuck job with `scancel`, verify release with `squeue` and `sacct`, restore the previous image and restart with default settings. No production configuration changes here. Confirm exit `0:0`, successful Slurm accounting and an `inventory.json` with one supported MI210 gfx90a device, the job ID, build identity and locked checkpoint identity before attributing results.
4. Keep evidence, logs, image hashes and build records private. After GPU qualification work for the PR is complete, remove unnecessary Apptainer sandboxes, temporary rootfs directories and `.sif` images from the run directory; images remain rebuildable from the recorded commit.

## MI210 qualification · 25 December 2026

Slurm job `12189` on `electra019` (`--partition=MI210`, 4 CPUs, 1 GPU) was submitted 2026-12-24T23:35:29, ran 2026-12-24T23:50:51–2026-12-25T00:11:58, and ended `COMPLETED` with exit `0:0` in 00:21:07. It tested clean commit `f89ea0e88e9b9ca6bff92c94457c12c0991e4b83`. The pinned SIF SHA-256 was `cc799fc32de283f9c9d39e9cb14d619172a47665f521aa9e51b129db27e33c03` (built from `f89ea0e`); the installed wheel SHA-256 from the build log was `7dcb5400a44dd5b19e5c91a8366e472284925449ddad56bf3809c5fd23f06056`.

The job completed all eight fresh server starts (check, forward, reverse and trace at 512 and 1,024), 18 references, 144 timed streams and 16 Kineto traces. `inventory.json` recorded one AMD Instinct MI210 gfx90a device of 68,702,699,520 bytes, build SHA-256 `ac01aa43a2f2a4d736852fb13ee9302bbd58c82cd13dd1dfb736ef685685f7dc`, checkpoint revision `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` (snapshot repository commit) and checkpoint identity `8374e56896d9f42d93e502b20d0a7fce377da6a370fecedfa6c27b06a1c06d52` (`catalog.checkpoint_identity`, hashing locked file metadata), worker eager target rank 0, BF16 KV, no draft or fusion and `graph_replay_verified: false`. All eight server logs contain standard warnings: unknown `VLLM_CDNA2_*` environment variables, forced eager and disabled Inductor compilation, development-endpoint security and sampler-override warnings, optional Mooncake import warnings, and profiler warnings in the two trace logs. Post-shutdown shared-memory `resource_tracker` cleanup warnings appear in six logs (`check-512`, `check-1024`, `forward-1024`, `reverse-1024`, `reverse-512`, `trace-512`); `trace-512` also has a `ShmRingBuffer.__del__` exception and semaphore cleanup warnings. None is fatal.

The offline `python -m scripts.mini_profile review "$STUDY"` check passed reconstruction of both orders, reference checks, saved-summary equality and traces. Its review JSON SHA-256 was `74fc02d966a3cfed5cd5c2d5efd3e20d0ec66a320cb7e353ad080eed2cd1cbb6`; `complete.json` and `references.json` SHA-256s were `da91871e14c57f892b9b21b941fe7adb0b1a8c64d549a6a68674c72ee35fb40e` and `53c4146e7d895436d487d6f8cf488d8c2da36b7773ccbb2b3ac482e7d0c4a02b`. Review action: `retain default`. The expanded warning gate reported 22 warnings: 11 order reversals and 11 matching positive reverse-order regressions, covering queue at 511, 512, 513, 767 and 768, prefill at 511 and 512, `tpot` at 511 and 512, and `elapsed` at 511 and 512. Queue changes are all below 0.01 ms; the prefill, decode and total reversals are the small positive reverse-order medians at 511 and 512. No forward-order regression or missing first-token improvement warning occurred. The fixed review command passes under the repository Python 3.11 environment and system Python 3.10 outside the removed sandbox; trace-summary comparison requires exact structure and identity while allowing up to 1e-9 absolute drift in float aggregates for Python summation-order differences.

**Execution deviation.** The job executed in a persistent Apptainer sandbox (`runs/pr37/sandbox-f89ea0e`) unpacked from the exact pinned SIF on shared storage rather than directly from the SIF. The job still verified `sha256sum "$SIF"`; the Slurm log records commit `f89ea0e` and SIF `cc799f...`. Two earlier direct-SIF attempts on compute nodes, jobs `12182` and `12186`, failed during later server startups with missing extracted-sandbox files: `No module named 'tokenizers.tokenizers'` after 12m02s in reverse-1024, and `Could not find rocm library 'amd_comgr'` after 12m24s in trace-512. Both are consistent with compute-node `/tmp` cleanup of old-mtime files extracted from the SIF. Neither is a result; their partial evidence is preserved privately under `runs/pr37/attempts/12182` and `runs/pr37/attempts/12186`. The persistent sandbox prevented the failure in job `12189`.

Each table cell gives the median and range in milliseconds of **1,024 budget minus 512 budget**. Negative means faster with 1,024. Six pairs contribute to each cell.

**Forward launch order `[512, 1024]`**

| Input tokens | Queue | Server prefill | Client first token | Client per output token after first | Client total |
|---:|---:|---:|---:|---:|---:|
| 511 | −0.00 (−0.00 to +0.00) | −0.16 (−0.41 to +0.17) | −0.17 (−2.97 to +0.79) | −2.91 (−2.97 to −1.60) | −20.21 (−21.08 to −14.16) |
| 512 | −0.00 (−0.01 to +0.00) | −0.14 (−0.41 to −0.03) | −0.58 (−2.96 to +0.03) | −2.56 (−2.94 to −2.02) | −18.55 (−21.31 to −15.43) |
| 513 | −0.00 (−0.00 to +0.01) | −23.36 (−23.79 to −22.78) | −23.35 (−23.77 to −19.56) | −15.18 (−15.41 to −14.45) | −128.53 (−131.39 to −122.88) |
| 767 | −0.00 (−0.00 to −0.00) | −32.07 (−36.38 to −27.72) | −32.07 (−37.45 to −26.54) | −2.73 (−3.36 to −2.24) | −50.93 (−56.14 to −43.52) |
| 768 | −0.00 (−0.00 to +0.00) | −34.04 (−38.46 to −29.36) | −31.89 (−38.96 to −29.99) | −2.53 (−3.26 to −2.45) | −49.71 (−59.38 to −48.18) |
| 769 | −0.00 (−0.00 to +0.01) | −33.55 (−37.86 to −30.04) | −33.96 (−37.76 to −29.85) | −3.31 (−4.35 to −2.54) | −57.00 (−68.08 to −47.60) |

**Reverse launch order `[1,024, 512]`**

| Input tokens | Queue | Server prefill | Client first token | Client per output token after first | Client total |
|---:|---:|---:|---:|---:|---:|
| 511 | +0.00 (−0.01 to +0.01) | +0.10 (−0.28 to +0.38) | −0.26 (−2.14 to +0.85) | +1.06 (−0.62 to +1.98) | +7.23 (−6.46 to +14.01) |
| 512 | +0.00 (−0.01 to +0.01) | +0.07 (−0.20 to +0.33) | −0.12 (−6.03 to +4.07) | +0.17 (−2.91 to +2.45) | +1.20 (−16.28 to +15.33) |
| 513 | +0.00 (−0.00 to +0.00) | −23.32 (−23.64 to −22.60) | −20.07 (−23.15 to −18.44) | −12.37 (−13.06 to −9.46) | −106.42 (−111.55 to −88.65) |
| 767 | +0.00 (−0.00 to +0.01) | −32.07 (−36.55 to −27.18) | −29.49 (−37.68 to −19.85) | −0.62 (−1.46 to +1.24) | −30.14 (−39.63 to −23.27) |
| 768 | +0.00 (−0.00 to +0.00) | −33.91 (−38.30 to −29.65) | −31.52 (−35.77 to −27.28) | −0.17 (−0.64 to +0.72) | −31.79 (−35.13 to −30.70) |
| 769 | −0.00 (−0.00 to +0.00) | −33.62 (−38.52 to −30.18) | −32.02 (−40.07 to −26.10) | −0.16 (−0.81 to +0.76) | −34.05 (−38.98 to −24.05) |

The 16 Kineto traces recorded these summed prefill and decode kernel spans in milliseconds:

| Budget | Prefill 511 | Prefill 512 | Prefill 513 | Prefill 767 | Prefill 768 | Prefill 769 | Decode 512 | Decode 768 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 328.32 | 313.22 | 359.86 | 486.16 | 487.82 | 493.15 | 1059.16 | 1049.65 |
| 1,024 | 311.40 | 312.18 | 316.40 | 452.26 | 451.39 | 457.19 | 1038.79 | 1054.61 |

Scheduled steps matched: the 512 budget splits 513 as `[512, 1]` and 767/768/769 as `[512, 255/256/257]`; the 1,024 budget uses one chunk for all lengths. Inputs 511 and 512 use one chunk under both budgets. The traced workers recorded no graph launches.

**Conclusion: retain the 512-token serving default.** Only 513–769 show clear repeatable first-token, prefill and total gains in both launch orders: their medians improve in both orders and the prefill and total gains are large relative to their ranges. At 511 and 512, first-token medians are also slightly negative in both orders, but their ranges cross zero; prefill, decode (`tpot`) and total (`elapsed`) medians reverse sign across launch orders, with small positive reverse-order medians and ranges that include zero, which requires keeping the default. These results make no MI250 claim; any MI250 comparison remains separate under M1.7. **Rollback:** keep the 512-token default and make no serving-default or production changes.

## Other unfinished tests

For R1.14, run `python -m scripts.mini_profile review "$STUDY"` on the original private directory. This reconstructs both orders from the 144 streams, verifies references, re-parses 16 worker traces and checks the saved summaries. The command reports paired medians and ranges, order reversals and boundary regressions without copying prompts or generated IDs. For the 144 timed streams, seven output intervals must fit inside the client clock after the first token (`start < first < last <= end`, with `ttft_s`, `tpot_s` and `elapsed_s` matching the token timestamps). The 16 trace capture rows omit `elapsed_s`, and one-token prefill trace rows have no `tpot_s`; they are checked by stream identity and token checks plus the trace scheduler-step, graph-launch and kernel gates instead of `check_clock`. The review path needs only the repository modules and the Python standard library, and the fixed command passes outside the removed sandbox under the repository Python 3.11 environment and system Python 3.10. Trace-summary comparison keeps structure and identity exact while allowing at most 1e-9 absolute float drift for Python summation-order differences. A favourable result only identifies a follow-up for review. Check successful Slurm accounting and inventory independently before attributing a change. Six pairs per length do not support a tail-latency claim. This analysis takes zero GPU minutes. To roll back, keep the original per-order reports and default budget.

| Separate experiment | Evidence still needed |
|---|---|
| [4K fusion under normal scheduling](2026-12-19-mi210-results.md#4k-optimisation-results--19-december-2026) | Compare packed BF16 control and fused W13 in both launch orders at one, two and four clients. Keep the 12 application prompts separate from fixed outputs. Record first token, decode, total, peak memory and graph replay. Check IDs, stops, accepted positions and verifier steps per request. Unequal four-client work disqualifies a speed comparison. |
| [Probabilistic drafting and frozen-prefix rollback](2026-12-19-probabilistic-dspark-serving.md) | Hold target sampling, prompts, seeds and caps fixed. Verify rollback and cache ownership through rejection and shrinking batches. Compare natural completions, blind correctness and latency separately from fixed-length speed. Keep greedy if completions fall or first-token latency rises over 5%. |
| [Long histories and attention](2026-12-19-mi210-results.md#what-still-needs-testing) | Measure independent and shared 256K turns separately, including long answers, retrieval, independent scores, cold fill, warm hits, concurrency, memory and preemptions. Inspect local and full attention spills on the pinned compiler. Verify one MI210 die before two; keep any MI250 comparison separate under M1.7. Keep mixed INT8 KV on hold. |

The eager probe cannot qualify these workloads. The [M1.1 parity fix](2026-12-22-mini-untuned-resolution.md) is already merged in current main and this draft baseline; build the exact pushed draft SHA and collect fresh MI210 measurements.
