# M1.6 · Check Mini DSpark fusion under normal scheduling at one to four clients · 23 December 2026

**Pending GPU evidence.** [Runner](../../scripts/mini_fusion.py) · [Slurm job](../../scripts/mini-fusion.sh) · [Desktop contracts](../../tests/cpu/test_mini_fusion.py)

The [older 4K comparison](2026-12-19-mi210-results.md#4k-optimisation-results--19-december-2026) controlled request order to match verifier work. [PR #8](https://github.com/n1024829/vllm-mi250/pull/8) reports a short MI210 comparison. This run uses ordinary scheduler admission and fresh starts. It compares the current wheel's unfused BF16-KV control with [fusion A](../../src/vllm_cdna2/models/inkling2/backend/moe.py), which combines activation and W2 input preparation. The historical packed W13 epilogue is a different implementation. Do not transfer its throughput claim. Qualification accepts one gfx90a die on either the MI210 or MI250 partition; MI250 performance remains unqualified and is tracked as [M1.7](../../ROADMAP.md).

1. Keep TP1, greedy target and draft, seven proposals, standard rejection, cache off and the same original Mini snapshot. Set both fusion flags to A only in candidate workers. First use two dedicated profiled workers to check a warmed four-request batch. Require equal outputs and stops and timed `_mini_prepare` kernel events only on A; record each pilot's per-owner verification histories in `pilot.json`. Concurrent arrivals can split scheduler admission differently across fresh workers; record those histories without gating the pilot on their equality.
2. Run unfused → A, then A → unfused in four fresh unprofiled workers. Reverse the application list for the second order. Each start has a separate fixed warmup at each load plus two passes over all 12 native application prompts at C1, C2 and C4. This gives 24 requests per load and 288 measured requests overall. Clients launch together without forcing a scheduler order.
3. Keep both `order-*.json` reports. Reject changed prompts, continuations, stops or missing graph evidence. Single-client pairs must also match per-owner verification histories; withhold a C1 mismatch. In C2/C4 pairs, ordinary scheduler admission can split the first arrivals or mix a fresh prefill with a decode step. That can change only the accepted-step grouping while outputs and stops remain equal, even within one arm. Keep those histories and report mismatch counts as `history_variation`, but retain the load's timing and do not treat benign grouping variation as drift. Withhold any load whose outputs, stops or graph evidence differ. Review individual histories and admissions; never discard a losing cohort.

Report single-client median decode and first-token latency, C2 and C4 cohort throughput, cap counts, memory and range in both orders. A useful candidate improves median C1 decode in both orders with no first-token or multi-client regression. Keep fusion off on a reversal, missing evidence or workload mismatch. The final control also tests restoration of unfused dispatch.

## Run the draft head

Budget **50–75 GPU minutes** plus queue time. Cold weight reads, graph capture, cache pressure and admission order can affect completion. Use a clean checkout at the SHA recorded in the draft PR. Build the [pinned Apptainer image](../../deploy/apptainer/README.md) from that checkout and retain the build log including the wheel SHA-256. Set `HEAD_SHA` to the recorded SHA, `SIF` to that image, `WEIGHTS` to the locked Mini directory with the original bundled `mtp.safetensors`, and `SCRATCH` to a new private directory on shared storage outside Git. Use absolute paths and leave the checkout fixed for the job.

~~~bash
set -eu
umask 077
export HEAD_SHA WEIGHTS SIF SCRATCH
mkdir -m 700 "$SCRATCH"
~~~

Render the applications once with the pinned [vLLM source](../../src/vllm_cdna2/data/runtime.lock.json) checked out at the locked commit in `UPSTREAM`. This CPU step uses a read-only snapshot, the wheel and the original [manifest](../../src/vllm_cdna2/data/dspark-workloads.json). The runner checks the rendered digest before accessing the GPU. The desktop rehearsal reproduced all twelve prompts.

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
  --time=02:00:00 --no-requeue --output="$SCRATCH/fusion-%j.log" \
  --export=PATH,HOME,HEAD_SHA,SIF,WEIGHTS,SCRATCH,APPLICATIONS scripts/mini-fusion.sh
~~~

The [worker checks](../../tests/helpers/mini_live.py) require one visible gfx90a, the pinned vLLM build, locked weights, BF16 target and draft KV and matching worker dispatch. Check the default target's 16 teacher winners, every gap strictly below 0.02 nat and identical streamed IDs before collecting timings. Verify live draft replays and target FULL widths. Observer and telemetry overhead remains in these diagnostics.

Keep raw inputs, outputs, traces and logs private. Record commit, wheel, SIF digest, job, hardware, flags, coverage, medians and min–max separately per order in a dated follow-up. Confirm sampled memory against the allocated device. Missing or ambiguous memory data cannot qualify capacity. A nonzero exit or missing order report is incomplete. Stop on drift, missing evidence or a device fault. Cancel a stuck job with `scancel`, check release with `squeue` and `sacct`, then restore the previous image and default settings. No serving defaults change.
