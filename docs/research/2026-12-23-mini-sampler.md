# M1.5 · Compare Mini DSpark sampling and rejection recovery at one and four clients · 23 December 2026

**Pending GPU evidence.** [Runner](../../scripts/mini_sampler.py) · [Slurm job](../../scripts/mini-sampler.sh) · [Desktop contracts](../../tests/cpu/test_mini_sampler.py)

The [previous sampled screen](2026-12-19-mi210-results.md#mini-with-sampling-at-4k) gained four-client throughput but added 6.6% to first-token latency and lost a natural completion. [PR #8](https://github.com/n1024829/vllm-mi250/pull/8) reports MI210 greedy parity and recovery. This run tests a sampled target at temperature 1, top-p 1, top-k disabled with seven proposals, standard rejection, cache off and no fusion. Qualification accepts one gfx90a die on either the MI210 or MI250 partition; MI250 performance remains unqualified and is tracked as [M1.7](../../ROADMAP.md).

1. Run the [sampling law tests](../../tests/gpu/test_mini_sampling.py) on equal, disjoint, overlapping and near-equal distributions plus draft arithmetic and paged attention. The MI210 registration assertion runs only on MI210.
2. For each fresh worker, generate the deterministic replay twice on the same four fixed prefixes around a separate shrinking batch. Use greedy target sampling for the frozen replay so concurrent admissions cannot change sampled tokens; the shrinking probe and comparison cohorts keep temperature one. Require identical IDs and stops across the replay, a nonterminal rejection from the frozen or shrinking probe histories, correct computed positions, no stale ownership and draft graph replay at four, three, two and one clients. This verifies rollback of speculative positions with BF16 KV. Frozen-prefix weight or cache compression is outside this run.
3. Use greedy then probabilistic proposals at seed 181211. Reverse both launch and input order at seed 181212. Each start covers the eight non-tool development prompts at C1 and C4, once at 32 forced tokens and once with natural stops at original caps. The two sampler-specific shrinking probes have different caps and stay outside the comparison.

Inspect both `order-*.json` files. Match inputs, seed, caps and load within each order. Compare per-owner histories before claiming equal work. Different proposals can change the committed output, acceptance and step count. Treat those results as end-to-end sampling behaviour only. For C1 compare elapsed time on joint completions. For C4 count each cohort once. Never combine fixed and natural results. Blindly grade the natural answers locally against the original tasks. Never execute generated calls or code.

Retain greedy unless both orders preserve completions and correct answers, first-token ratios are at most 1.05 at both loads, the primary C4 gain is at least 5% and C1 loses at most 5%. Empty pairs, unmatched work, missing review or a reversal leave the decision open. Each seed has only one order. Replicate each seed in both orders before attributing a difference to order alone.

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

Keep raw inputs, outputs, traces and logs private. Record commit, wheel, SIF digest, job, hardware, flags, coverage, medians and min–max separately per order in a dated follow-up. Confirm sampled memory against the allocated device. Missing or ambiguous memory data cannot qualify capacity. A nonzero exit or missing order report is incomplete. Stop on drift, missing evidence or a device fault. Cancel a stuck job with `scancel`, check release with `squeue` and `sacct`, then restore the previous image and default settings. No serving defaults change.
