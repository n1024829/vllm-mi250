# M1.3 · Inkling 2 Mini profiling, 23 December 2026

**Profile the one-token tail at 513 as well as the 256-token tail at 768 on one MI210 die.** Keep the 512-token default. In the archived single-order run, 1,024 reduced paired median first-token time above 512, while decode and total deltas changed sign across pairs. The counterbalanced reverse launch and kernel traces remain to be collected on MI210; any MI250 comparison stays separate under M1.7.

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

Leave scheduler device visibility intact and keep port 18080 free on the compute node. The runner verifies the checkpoint, installed build on each worker, pinned runtime, single gfx90a and unfused target dispatch. The two initial workers must pass the [16 teacher decisions](2026-12-22-mini-untuned.md) with matching winners and gaps strictly below 0.02 nat, all singles and both batch orders. Every subsequent worker repeats the teacher and singles checks. Continuations must match IDs and pass the existing isolation limit of less than 0.10 nat.

1. Time **512 → 1,024** and **1,024 → 512** in four fresh unprofiled workers. Each worker runs both length directions. Report the median and range for each budget and paired difference by length in each order, including queue, prefill, first token, time per subsequent token and total. Rebuild using `report forward.json` and `report reverse.json --reverse` in the same CLI. A useful follow-up requires lower paired median first-token time at 768 in both orders. Treat any reversal or median decode or total regression at a boundary as a reason to keep the default.
2. Use two separate profiled workers for attribution. Capture the first prompt per length with one output for prefill, then seven decode steps at 512 and 768. Require the exact scheduler steps for each budget, no graph launches and timed GPU kernels. Inspect both `trace-*/kernels.json` files and check the underlying trace symbols before assigning a cause.
3. A missing `complete.json`, failed job or partial pair is incomplete. Preserve partial records privately, correct the cause and restart in a fresh directory. Stop on drift, device failure, missing evidence or changed weights. Cancel a stuck job with `scancel`, verify release with `squeue` and `sacct`, restore the previous image and restart with default settings. No production configuration changes here. Confirm exit `0:0`, successful Slurm accounting and an `inventory.json` with one supported MI210 gfx90a device, the job ID, build identity and locked checkpoint identity before attributing results.
4. Keep evidence, logs, image hashes and build records private. After GPU qualification work for the PR is complete, remove unnecessary Apptainer sandboxes, temporary rootfs directories and `.sif` images from the run directory; images remain rebuildable from the recorded commit.

## Other unfinished tests

For R1.14, run `python -m scripts.mini_profile review "$STUDY"` on the original private directory. This reconstructs both orders from the 144 streams, verifies references, re-parses 16 worker traces and checks the saved summaries. The command reports paired medians and ranges, order reversals and boundary regressions without copying prompts or generated IDs. Seven output intervals must fit inside the client clock after the first token. A favourable result only identifies a follow-up for review. Check successful Slurm accounting and inventory independently before attributing a change. Six pairs per length do not support a tail-latency claim. This analysis takes zero GPU minutes. To roll back, keep the original per-order reports and default budget.

| Separate experiment | Evidence still needed |
|---|---|
| [4K fusion under normal scheduling](2026-12-19-mi210-results.md#4k-optimisation-results--19-december-2026) | Compare packed BF16 control and fused W13 in both launch orders at one, two and four clients. Keep the 12 application prompts separate from fixed outputs. Record first token, decode, total, peak memory and graph replay. Check IDs, stops, accepted positions and verifier steps per request. Unequal four-client work disqualifies a speed comparison. |
| [Probabilistic drafting and frozen-prefix rollback](2026-12-19-probabilistic-dspark-serving.md) | Hold target sampling, prompts, seeds and caps fixed. Verify rollback and cache ownership through rejection and shrinking batches. Compare natural completions, blind correctness and latency separately from fixed-length speed. Keep greedy if completions fall or first-token latency rises over 5%. |
| [Long histories and attention](2026-12-19-mi210-results.md#what-still-needs-testing) | Measure independent and shared 256K turns separately, including long answers, retrieval, independent scores, cold fill, warm hits, concurrency, memory and preemptions. Inspect local and full attention spills on the pinned compiler. Verify one MI210 die before two; keep any MI250 comparison separate under M1.7. Keep mixed INT8 KV on hold. |

The eager probe cannot qualify these workloads. The [M1.1 parity fix](2026-12-22-mini-untuned-resolution.md) is already merged in current main and this draft baseline; build the exact pushed draft SHA and collect fresh MI210 measurements.
