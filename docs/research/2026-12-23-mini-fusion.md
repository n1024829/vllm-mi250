# M1.6 · Check Mini DSpark fusion under normal scheduling at one to four clients · 23 December 2026

**MI210 qualification passed; fusion A candidate, default remains off, MI250 repeat tracked in M1.7.** [Runner](../../scripts/mini_fusion.py) · [Slurm job](../../scripts/mini-fusion.sh) · [Desktop contracts](../../tests/cpu/test_mini_fusion.py)

The [older 4K comparison](2026-12-19-mi210-results.md#4k-optimisation-results--19-december-2026) controlled request order to match verifier work. [PR #8](https://github.com/n1024829/vllm-mi250/pull/8) reports a short MI210 comparison. This run uses ordinary scheduler admission and fresh starts. It compares the current wheel's unfused BF16-KV control with [fusion A](../../src/vllm_cdna2/models/inkling2/backend/moe.py), which combines activation and W2 input preparation. The historical packed W13 epilogue is a different implementation. Do not transfer its throughput claim. Qualification accepts one gfx90a die on either the MI210 or MI250 partition; MI250 performance remains unqualified and is tracked as [M1.7](../../ROADMAP.md).

1. Keep TP1, greedy target and draft, seven proposals, standard rejection, cache off and the same original Mini snapshot. Set both fusion flags to A only in candidate workers. First use two dedicated profiled workers to check a warmed four-request batch. Require equal outputs and stops and timed `_mini_prepare` kernel events only on A; record each pilot's per-owner verification histories in `pilot.json`. Concurrent arrivals can split scheduler admission differently across fresh workers; record those histories without gating the pilot on their equality.
2. Run unfused → A, then A → unfused in four fresh unprofiled workers. Reverse the application list for the second order. Each start has a separate fixed warmup at each load plus two passes over all 12 native application prompts at C1, C2 and C4. This gives 24 requests per load and 288 measured requests overall. Clients launch together without forcing a scheduler order.
3. Keep both `order-*.json` reports. Reject changed prompts, continuations, stops or missing graph evidence. Single-client pairs must also match per-owner verification histories; withhold a C1 mismatch. In C2/C4 pairs, ordinary scheduler admission can split the first arrivals or mix a fresh prefill with a decode step. That can change only the accepted-step grouping while outputs and stops remain equal, even within one arm. Keep those histories and report mismatch counts as `history_variation`, but retain the load's timing and do not treat benign grouping variation as drift. Withhold any load whose outputs, stops or graph evidence differ. Review individual histories and admissions; never discard a losing cohort.

Report single-client median decode and first-token latency, C2 and C4 cohort throughput, cap counts, memory and range in both orders. A useful candidate improves median C1 decode in both orders with no first-token or multi-client regression. Keep fusion off on a reversal, missing evidence or workload mismatch. The final control also tests restoration of unfused dispatch.

## MI210 qualification · 24 December 2026

**Passed on one MI210 gfx90a die.** Slurm job `12027` ran on `electra019` in 20m15s, exit `0:0`, at commit `2819e0d62c774bd697c5f7544c62792366149f80`. SIF SHA-256 was `767df485617358f837b55c290839fd4b7192dbffb1b014e50b0a09b486c9d154`; wheel SHA-256 was `fc3f50f446fa37784f2b4c7eea4d37a961e596d8a9e39127be4fa77cec2d4f47`; site/build SHA-256 was `2eb225eeea596061955428f91d71b46d5097b87cf0634c09afb766762dc73576`; MTP SHA-256 was `7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2`; revision was `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. The content check passed; the per-job stat-based snapshot identity was `8374e56896d9f42d93e502b20d0a7fce377da6a370fecedfa6c27b06a1c06d52`. Both pilot traces matched signature `d16c8510fa7b8b55f1b855458ebf6320a88be5704d33a59f7c648401fa29abb6` and per-owner histories; control ran 71,978 kernels with 0 `_mini_prepare`, A ran 57,626 with 1,104.

Both order reports were complete and passed all gates (`candidate: true`, no blocking). All 288 paired requests matched prompts, continuations and stops; stops were 16 per arm per load in both orders. Order 0 recorded one C4 accepted-step grouping variation (`app-4-1-2`) under ordinary scheduler admission; order 1 recorded none. One C4 mismatch is retained in `history_variation` with timing kept after reviewing the histories; C1 and C2 histories matched in both orders. The order-1 final control also restored unfused dispatch and timing.

| Order | Load | Control first token s, median (min–max) | Fusion A first token s, median (min–max) | Control throughput, median (min–max) | Fusion A throughput, median (min–max) |
|---|---|---:|---:|---:|---:|
| control → A | C1 | 0.128 (0.127–0.130) | 0.119 (0.118–0.122) | 63.32 decode tokens/s (45.02–84.17) | 66.38 decode tokens/s (47.23–88.28) |
| control → A | C2 | 0.132 (0.126–0.254) | 0.124 (0.120–0.239) | 73.54 aggregate tokens/s (54.95–98.36) | 77.36 aggregate tokens/s (57.63–96.28) |
| control → A | C4 | 0.254 (0.131–0.299) | 0.239 (0.121–0.347) | 91.69 aggregate tokens/s (80.87–125.47) | 95.51 aggregate tokens/s (83.19–130.07) |
| A → control | C1 | 0.143 (0.139–0.150) | 0.116 (0.114–0.127) | 63.24 decode tokens/s (44.98–84.29) | 66.25 decode tokens/s (47.14–88.02) |
| A → control | C2 | 0.145 (0.128–0.276) | 0.120 (0.117–0.232) | 73.71 aggregate tokens/s (54.57–92.24) | 77.57 aggregate tokens/s (57.76–96.75) |
| A → control | C4 | 0.256 (0.132–0.336) | 0.236 (0.120–0.321) | 91.33 aggregate tokens/s (80.79–122.22) | 94.56 aggregate tokens/s (84.12–130.00) |

Fusion A raised median C1 decode by 4.84% (order 0) and 4.75% (order 1), raised C2 aggregate throughput by 5.19%/5.24% and C4 aggregate throughput by 4.17%/3.54%, with lower first-token medians at every load. Sampled peaks on the allocated die at PCI bus `0000:23:00.0` were 64,184,492,032–64,355,823,616 bytes across the four arms (about 64.18–64.36 GB of 68.70 GB visible; telemetry also lists a separate host PCI device at bus `0000:83:00.0` peaking at 10,977,280 bytes). Graphs covered widths `8`, `16`, `24` and `32` in every arm; no preemptions or fallback occurred.

The experimental flags remain off by default and no serving configuration changed; fusion A is an opt-in candidate on one MI210 die. MI250 repetition remains [M1.7](../../ROADMAP.md).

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
