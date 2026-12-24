# M1.1 · Mini untuned score drift, 22 December 2026

The [21 December MI210 comparison](2026-12-21-mi210-followup-results.md#20--profile-selection) reproduced the earlier Mini failure. On the desktop CPU I compared all 16 teacher/decode records from each of four untuned launches (both orders on main and [historical #20, now #1](https://github.com/n1024829/vllm-mi250/pull/1)) with the archived December 12–13 ordinary eager trace. **All 64 records matched exactly**, including scores, winners, tokens and differences. Profile switching is an unlikely cause. Keep the stock control intact.

## Where the paths diverge

I reanalysed the historical layer and detail records using [drift.py](../../src/vllm_cdna2/models/inkling2_mini/drift.py). The December 21 jobs supplied scores only for this comparison. The older traces have a different build and cannot establish a new device verdict. See the [historical review](2026-12-14-review.md) and [readiness report](2026-12-17-readiness.md).

| Incremental vs teacher | Position 2 | Position 5 | Position 6 |
|---|---:|---:|---:|
| Ordinary absolute log probability gap | 0.164523 | 0.002213 | 0.054758 |
| Ordinary layer 0 gated BF16 words changed | 16 | 139 | 115 |
| Unsplit absolute gap | 0 | 0.001755 | 0.044079 |
| Unsplit layer 0 gated words changed | 0 | 0 | 0 |

At each position the recorded layer 0 query, keys, values, relative bias, gate and sinks matched. In [stock attention](../../src/vllm_cdna2/kernels/common/attention/untuned.py), teacher prefill uses a running maximum across 64-key tiles. Split decode can use a separate maximum for each tile. The numerator rounds exponential weights to BF16 before the value product. Combining FP32 partials later cannot restore the discarded precision. Position 2 has 129 visible keys and starts the third tile.

I also checked the archived MI210 replay summaries. On 16- and 64-token pages the hardware replay reproduced all captured partials and gated outputs. With matching inputs, the historical FP64 calculation with BF16 probability rounding predicted all changed coordinates at positions 2, 5 and 6. It reproduced both endpoint values for 16/16, 138/139 and 115/115 respectively. Removing that rounding left a maximum absolute gap of 1.11e-16. The one position 5 miss limits the claim to a sensitivity analysis.

Forcing the stock prefill reader for decode cleared position 2. At position 6 the first remaining difference was layer 5 attention convolution. Its current input, taps and lags zero, two and three matched. Lag one differed in 183 channels, the same count as the previous input at position 5. Thirteen rounded outputs differed. In the historical eager and graph replays, each path matched its own cached history. Substituting just lag one removed all 13 differences. Substituting any other single lag left all 13. This points to propagation from position 5. A blanket unsplit change would still fail the strict 0.02 limit.

The private replay summaries have SHA-256 digests `dc26e8209b983baf4a5a2b83875ddca9b411d006ae48c5ce2398664b0300569e` (attention) and `5882b2cd7de32b23b564e34b32456132aa603f0c2e4c60e085119432fafff5e6` (history). The procedure below generates fresh evidence independently.

## Desktop rounding check

[mini-rounding.cpp](../../scripts/mini-rounding.cpp) isolates one numerator channel with 1,024 deterministic samples per length. Each tile has a known peak. Both arms use the same FP32 denominator arithmetic within their scale and restore a common scale. The flat-peak control must agree exactly. The FP32 control permits at most 0.000002 absolute difference. The test requires at least one rounded difference per length and identical rounded endpoints on host and device. It omits QK, MFMA, gate, sink, learned values and full-model logits.

~~~sh
g++ -std=c++20 -O2 -ffp-contract=off scripts/mini-rounding.cpp -o /tmp/mini-cpu
/tmp/mini-cpu
hipcc -std=c++20 -O2 -ffp-contract=off --offload-arch=gfx1201 scripts/mini-rounding.cpp -o /tmp/mini-rx
/tmp/mini-rx
~~~

At `eebfdac88e50ca46fd951198d10341b5e2fa05e1` I ran the standalone test on the desktop CPU and AMD Radeon RX 9070 under WSL with HIP 7.14.60850. The HIP executable checked both rounded endpoints against its host calculation. All 3,072 pairs agreed, and the flat control matched throughout. No model or production kernel ran on the RX 9070.

| Keys | CPU changes | gfx1201 changes | Maximum FP32 gap on either |
|---:|---:|---:|---:|
| 129 | 282/1024 | 282/1024 | 1.19209e-7 |
| 132 | 289/1024 | 289/1024 | 9.31323e-8 |
| 133 | 283/1024 | 283/1024 | 9.31323e-8 |

## Reproduce on one MI250 die

Use a clean checkout of [the M1.1 squash commit](https://github.com/n1024829/vllm-mi250/commit/0c4c8f77efb51b9e7bef97ceb1cc64fcb7512995) and the [locked Mini snapshot](../../src/vllm_cdna2/data/models.lock.json). The [Apptainer recipe](../../deploy/apptainer/README.md) builds the installed wheel from this checkout. Record the commit, build log including wheel SHA-256 and SIF digest. Use a fresh SIF path outside Git.

~~~sh
set -eo pipefail
: "${SCRATCH:?private writable directory}" "${WEIGHTS:?locked Mini snapshot}"
mkdir -p "$SCRATCH"
git rev-parse HEAD
export VLLM_CDNA2_SIF="$SCRATCH/mini-drift.sif"
test ! -e "$VLLM_CDNA2_SIF"
bash scripts/build-container.sh --apptainer 2>&1 | tee "$SCRATCH/build.log"
sha256sum "$VLLM_CDNA2_SIF"
~~~

Run the following inside an allocated single-die gfx90a job with the same paths available. Allow an estimated 45 minutes for six fresh TP1 eager workers, repeated checkpoint verification and teardown. Keep local port 18080 free. Use a new private scratch directory per job and preserve scheduler device visibility.

~~~sh
set -e
unset VLLM_CDNA2_FUSION VLLM_CDNA2_DSPARK_FUSION VLLM_TARGET_DEVICE
export TRITON_CACHE_DIR=/scratch/triton TORCHINDUCTOR_CACHE_DIR=/scratch/inductor
export VLLM_CACHE_ROOT=/scratch/vllm HF_HOME=/scratch/hf HF_HUB_OFFLINE=1
apptainer exec --rocm --bind "$WEIGHTS:/models:ro,$SCRATCH:/scratch" \
  "$SCRATCH/mini-drift.sif" python -m vllm_cdna2.models.inkling2_mini.drift \
  --checkpoint /models --output /scratch/trace
~~~

The runner uses the existing [layer probe](../../src/vllm_cdna2/models/inkling2_mini/layer_probe.py) with prefix caching off and prompt IDs 2 through 129. It runs default, untuned and untuned with forced unsplit attention, then the reverse. A broken control or changed generated IDs stops the experiment. Expected teacher failures remain visible and produce a nonzero exit after collection. Read `trace/drift.json` and each `attribution.json`. An absent final report means incomplete evidence. Compare first differences, split counts, layer 0 inputs and gated outputs, layer 5 history, replay misses and single-lag substitutions. Check for zero cache and replay misses. Keep tensors, prompts and raw logs private.

For each ordinary untuned trace, the runner performs a CPU FP64 sensitivity calculation on the newly captured layer 0 tensors. If inputs differ, `matched_inputs` is false and the rounding attribution is withheld. Otherwise compare measured and predicted changes, coordinate overlap, exact endpoint matches and residual without BF16 probability rounding. Inspect any disagreement before suggesting changes. The unsplit arm tests the separate history mechanism.

A clean numerical result requires repeatable observations, identical IDs and teacher winners, and every gap strictly below 0.02. This diagnostic cannot qualify serving, isolation or performance. No timing is requested. Stop the job on a device failure, release the allocation and restore the prior image and default profile. No model or production settings change.

## Device reproduction on one MI250 GCD · 22 December 2026

Slurm job `11867` ran the procedure on one gfx90a GCD of `electra018` (AMD Instinct MI250X / MI250, 104 CUs, 68.7 GB visible memory; PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, Triton 3.8.0) in 11m02s. The SIF was built from branch commit `3d0a3b3` (`vllm-cdna2-0.2.0.sif` SHA-256 `b78f62d45051602bb5a50752c4ad35886d054112ccb66343c4916aabaeaa9658`; installed wheel SHA-256 `2f1b34eb4ac51505eaae61570355e01a4e97680f466cb1c04a4960642d163c1c`) and mounted the locked Mini snapshot read-only at `/models`. Raw evidence, including all per-arm tensors, traces and `drift.json`, remains outside Git at `runs/pr42/evidence/trace-11867/` (a first attempt, job `11859`, hit the 480 s server startup deadline during cold checkpoint prefetch and left only partial evidence under `trace-11859/`).

The six fresh TP1 eager workers ran default → untuned → unsplit and the reverse. All arms produced identical generated IDs and streams, every teacher winner matched, and the forward/reverse pairs were exactly repeatable (`stable: true`). All four lag-history cache miss counts and both replay miss counts were zero. The run exited nonzero only after writing the complete report because the documented untuned/unsplit score gaps exceed the 0.02 nat limit; the default control passed.

| Arm (both orders) | Bad positions | Max abs gap (nats) | First difference | Layer 0 gated words changed (2/5/6) | Stock splits |
|---|---:|---:|---|---|---:|
| default | none | 7.75e-06 | none | 0 / 0 / 0 | — |
| untuned | 2, 6 | 0.164523 | layer 0 attention, position 2 (36 words) | 16 / 139 / 115 | 17 |
| unsplit | 6 | 0.044079 | layer 5 attention_conv, position 6 (13 words) | 0 / 0 / 0 | 1 |

At position 2 the first layer-0 attention difference covered 36 words. The gated output differed in 16 words. On fresh layer-0 inputs the CPU FP64 replay predicted all 16, 139 and 115 changed gated words at positions 2, 5 and 6 respectively. Both rounded endpoints matched for 16, 138 and 115 of those words. Removing BF16 probability rounding reduced the FP64 residual to at most 1.110e-16.

For the forced-unsplit arm, clearing the layer-0 attention split cleared position 2 and reduced the only bad decision to position 6. Layer 5 had 183 changed lag-one words (other lags 0); substituting lag one left 0 changed rounded words while any other single-lag substitution left [13]. The stock-control replay had zero misses and the default profile's outputs and scores are unchanged.

These results reproduce the branch's MI210 findings on one MI250 GCD and support keeping the stock default control unchanged. This diagnostic makes no serving or performance claim; Mini untuned drift remains open for the separate M1.1 resolution.
