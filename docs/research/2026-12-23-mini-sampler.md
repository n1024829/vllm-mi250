# M1.5 · Compare Mini DSpark sampling and rejection recovery at one and four clients · 23 December 2026

**MI210 screen complete; probabilistic drafting rejected, greedy retained.** [Runner](../../scripts/mini_sampler.py) · [Slurm job](../../scripts/mini-sampler.sh) · [Desktop contracts](../../tests/cpu/test_mini_sampler.py)

The [previous sampled screen](2026-12-19-mi210-results.md#mini-with-sampling-at-4k) gained four-client throughput but added 6.6% to first-token latency and lost a natural completion. [PR #8](https://github.com/n1024829/vllm-mi250/pull/8) reports MI210 greedy parity and recovery. This run tests a sampled target at temperature 1, top-p 1, top-k disabled with seven proposals, standard rejection, cache off and no fusion. Qualification accepts one gfx90a die on either the MI210 or MI250 partition; MI250 performance remains unqualified and is tracked as [M1.7](../../ROADMAP.md).

1. Run the [sampling law tests](../../tests/gpu/test_mini_sampling.py) on equal, disjoint, overlapping and near-equal distributions plus draft arithmetic and paged attention. The MI210 registration assertion runs only on MI210.
2. For each fresh worker, generate each of the four fixed prefixes one at a time twice around a separate shrinking batch. Running one prefix at a time keeps the seeded temperature-one replay on a fixed batch shape; the shrinking probe and comparison cohorts keep their real four-client loads. Require identical IDs and stops for each replayed prefix, a nonterminal rejection from the frozen or shrinking probe histories, correct computed positions, no stale ownership and draft graph replay at four, three, two and one clients. This verifies rollback of speculative positions with BF16 KV. Frozen-prefix weight or cache compression is outside this run.
3. Use greedy then probabilistic proposals at seed 181211. Reverse both launch and input order at seed 181212. Each start covers the eight non-tool development prompts at C1 and C4, once at 32 forced tokens and once with natural stops at original caps. The two sampler-specific shrinking probes have different caps and stay outside the comparison.

Inspect both `order-*.json` files. Match inputs, seed, caps and load within each order. Different proposals can change the committed output, acceptance and step count, so per-owner histories normally differ (`matched_histories: 0` here); treat those results as end-to-end sampling behaviour only. Missing matched inputs or groups, rather than differing sampled histories, make a comparison incomplete. For C1 compare elapsed time on joint completions. For C4 count each cohort once. Never combine fixed and natural results. Blindly grade natural answers locally against the original tasks before adoption; never execute generated calls or code.

Retain greedy unless both orders preserve completions and correct answers, first-token ratios are at most 1.05 at both loads, the primary C4 gain is at least 5% and C1 loses at most 5%. Empty pairs, missing matched inputs or groups, missing review or a reversal leave adoption open. Each seed has only one order. Replicate each seed in both orders before attributing a difference to order alone.

## MI210 results · 24 December 2026

**Retain greedy.** Slurm job `12019` ran on one AMD Instinct MI210 at commit `9b92d7d53f9d9006ce36ef86d15fcc93c6e0abd1`. SIF SHA-256 was `64d437eb9f5f3c24771fc7e79dcfbbf0eb860f3957d5d0d664f07e7d1ae097da`; wheel SHA-256 was `977530fc4af5b1156dc472ce005d427393a0bdb3573a3e280f72902501932326`; site/build SHA-256 was `37ef222cb25b1602f30f53a2d7bfbc950cb9d1fb119388f5b86c0fa68cd22abe`; checkpoint/MTP SHA-256 were `03a024a92c69291372e1143d393b05f92eaf92e57f66f22ff5a07e12dc611044` / `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`. All 14 GPU sampling/recovery tests passed. Both orders wrote complete reports; order 0 failed the mandatory first-token gate, so the runner deliberately exited with `Sampling gate failed; retain greedy` after preserving the evidence.

| Order (seed) | Load | Greedy first token s, median (min–max) | Probabilistic first token s, median (min–max) | Ratio P/G | Greedy / probabilistic throughput, median (min–max) | Stops G/P |
|---|---|---:|---:|---:|---|---|
| greedy → probabilistic (`181211`) | fixed C1 | 0.1250 (0.1235–0.1288) | 0.1311 (0.1302–0.1363) | 1.049 | 57.54 / 63.26 decode tokens/s (51.51–103.07 / 44.72–88.46) | 0 / 0 |
| greedy → probabilistic (`181211`) | fixed C4 | 0.2476 (0.1263–0.2482) | 0.2626 (0.1342–0.2635) | 1.061 | 117.50 / 119.66 aggregate tokens/s (111.17–123.83 / 108.90–130.43) | 0 / 0 |
| greedy → probabilistic (`181211`) | natural C1 | 0.1256 (0.1229–0.1633) | 0.1321 (0.1311–0.1353) | 1.053 | 50.53 / 54.00 decode tokens/s (42.50–67.91 / 42.92–73.25) | 2 / 2 |
| greedy → probabilistic (`181211`) | natural C4 | 0.2459 (0.1287–0.2523) | 0.2612 (0.1338–0.2632) | 1.063 | 75.18 / 85.77 aggregate tokens/s (66.13–84.24 / 78.22–93.32) | 2 / 2 |
| probabilistic → greedy (`181212`) | fixed C1 | 0.1307 (0.1296–0.1312) | 0.1285 (0.1278–0.1297) | 0.983 | 59.81 / 77.18 decode tokens/s (41.59–91.60 / 44.86–104.67) | 0 / 0 |
| probabilistic → greedy (`181212`) | fixed C4 | 0.2605 (0.1332–0.2613) | 0.2553 (0.1302–0.2569) | 0.980 | 118.95 / 129.81 aggregate tokens/s (99.77–138.14 / 109.38–150.23) | 0 / 0 |
| probabilistic → greedy (`181212`) | natural C1 | 0.1257 (0.1214–0.1347) | 0.1308 (0.1294–0.1318) | 1.040 | 48.71 / 60.90 decode tokens/s (42.68–68.46 / 49.33–80.40) | 3 / 4 |
| probabilistic → greedy (`181212`) | natural C4 | 0.2520 (0.1301–0.2527) | 0.2573 (0.1316–0.2607) | 1.021 | 72.03 / 90.82 aggregate tokens/s (68.40–75.65 / 79.02–102.63) | 3 / 4 |

Order 0 blocked `fixed-4`, `natural-1` and `natural-4` first-token ratios above 1.05 (`1.061`, `1.053`, `1.063`); order 1 passed all four ratios. Both orders met the C4 gain threshold (`1.141×` and `1.261×`) and lost no completions. Joint natural C1 elapsed ratios (probabilistic/greedy) were median `0.9885` (0.9883–0.9888, n=2) in order 0 and `0.7489` (0.6968–1.0031, n=3) in order 1. Per-owner histories differed in every sampled cell (`matched_histories: 0`), as expected when proposals and committed tokens can change; throughput gains are end-to-end sampling effects, not equal-work kernel speedups. Blind natural-answer grading was not performed; the mandatory first-token gate already rejects adoption, and grading remains required before any future sampler change. `quality_review` remains `pending` and `merge_eligible` remains false in the reports.

Every arm preserved frozen-prefix before/after replay and nonterminal rejection, correct positions, no stale ownership, and FULL graph replay at widths `8`, `16`, `24` and `32`. Sampled peak HBM was about 63.87 GB of 68.70 GB visible on the MI210 (greedy peaks 63,871,877,120–63,871,885,312 bytes; probabilistic peaks 63,873,228,800–63,873,232,896 bytes) with no preemptions. Serving defaults remain greedy; MI250 repetition remains [M1.7](../../ROADMAP.md).

## Run the draft head

Budget **35–55 GPU minutes** plus queue time. Cold weight reads, graph capture, cache pressure and admission order can affect completion. Use a clean checkout at the SHA recorded in the draft PR. Build the [pinned Apptainer image](../../deploy/apptainer/README.md) from that checkout and retain the build log including the wheel SHA-256. Set `HEAD_SHA` to the recorded SHA, `SIF` to that image, `WEIGHTS` to the locked Mini directory with the original bundled `mtp.safetensors`, and `SCRATCH` to a new private directory on shared storage outside Git. Use absolute paths and leave the checkout fixed for the job.

~~~bash
set -eu
umask 077
export HEAD_SHA WEIGHTS SIF SCRATCH
mkdir -m 700 "$SCRATCH"
~~~

Render the applications once with the pinned [vLLM source](../../src/vllm_cdna2/data/runtime.lock.json) checked out at the locked commit in `UPSTREAM`. This CPU step uses a read-only snapshot, the wheel and the original [manifest](../../src/vllm_cdna2/data/dspark-workloads.json). The runner checks the rendered digest before accessing the GPU. The desktop rehearsal reproduced all twelve prompts. Supply offline pytest wheels in `TEST_WHEELS` if pytest is absent from the image.

~~~bash
export APPLICATIONS="$SCRATCH/applications.json"
apptainer exec --cleanenv --env VLLM_TARGET_DEVICE=cpu,VLLM_CDNA2_ENABLE=0,HF_HUB_OFFLINE=1 \
  --bind "$UPSTREAM:/upstream:ro,$WEIGHTS:/model:ro,$SCRATCH:/scratch,$PWD:/study:ro" \
  "$SIF" python -m vllm_cdna2.models.inkling2_mini.dspark_workloads \
  /study/src/vllm_cdna2/data/dspark-workloads.json /upstream /model /scratch/applications.json
~~~

Submit from the checkout root with Apptainer on PATH. Keep port 18080 free on the compute node.

~~~bash
sbatch --partition=MI210 --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 \
  --time=01:30:00 --no-requeue --output="$SCRATCH/sampler-%j.log" \
  --export=PATH,HOME,HEAD_SHA,SIF,WEIGHTS,SCRATCH,APPLICATIONS,TEST_WHEELS scripts/mini-sampler.sh
~~~

The [worker checks](../../tests/helpers/mini_live.py) require one visible gfx90a, the pinned vLLM build, locked weights, BF16 target and draft KV and matching worker dispatch. Check the default target's 16 teacher winners, every gap strictly below 0.02 nat and identical streamed IDs before collecting timings. Verify live draft replays and target FULL widths. Observer and telemetry overhead remains in these diagnostics.

Keep raw inputs, outputs, traces and logs private. Record commit, wheel, SIF digest, job, hardware, flags, coverage, medians and min–max separately per order in a dated follow-up. Confirm sampled memory against the allocated device. Missing or ambiguous memory data cannot qualify capacity. An unexpected nonzero exit before both complete order reports, or a missing order report, is incomplete. After both reports are written, `mini_sampler.py` deliberately exits nonzero when any order's automatic gate blocks; that is the retain-greedy rejection signal, not missing collection. Stop on drift, missing evidence or a device fault. Cancel a stuck job with `scancel`, check release with `squeue` and `sacct`, then restore the previous image and default settings. No serving defaults change.
