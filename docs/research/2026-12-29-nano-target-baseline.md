# Nano short target-only benchmark on one MI210

**The target-only benchmark cleared 20 tokens/s in both passes.** The eight candidate medians reached 22.667–22.707 tokens/s against 19.632–19.692 for the matched fused control. Enabling the short graph increased steady decode by 15.26–15.64%. Median TTFT fell 63.42–64.08%, and peak allocation fell by about 2 MiB. Both arms use the cached FP32 vocabulary head.

This result applies to the combined runtime below. The [faster one-row projections](https://github.com/n1024829/vllm-mi250/pull/286) ran in a separate experiment. Neither those projections nor speculative decoding contributed to these rates. The benchmark does not qualify serving or the 50 tokens/s goal.

## Workload and references

[Issue #104](https://github.com/n1024829/vllm-mi250/issues/104) fixes a single MI210, TP1, one request at a time and the [unscored request loop from #91](https://github.com/n1024829/vllm-mi250/blob/27d3e5a/scripts/nano_profiling.py). The [measurement code](../../scripts/nano_short_baseline.py) checks the loop SHA256 and the two prompt digests. Both inputs use raw Tekken IDs, six for English and seven for code. Greedy generation permits EOS and has a cap of 64 tokens. Each eligible trial needs all 64 committed outputs and a length stop. The decode rate divides 63 intervals by the time from the first to last token. Time to first token (TTFT) and total elapsed time are reported separately.

Each pass starts one official MTP worker and then four fresh target workers in G1 H1 H2 G2 order. G2 is a fresh rollback to the control. Each target worker checks the five short controls, verifies 64-token parity before timing and restores the short controls at the end. Require the exact greedy sequence and stop and at most 0.10 nat chosen-score error against the independent ordered reference. The parity request also checks token, chosen-score and top-two digests against the frozen GPU history. The [installed graph evidence](https://github.com/n1024829/vllm-mi250/blob/029f382/docs/research/2026-12-29-nano-installed-short.md) separately covers ordered residual, recurrent, routing and attention state. No change to arithmetic or model precision is part of this benchmark.

Reset caches and warm once per input and arm with scores enabled. The three timed trials collect no scores. Check graph identity, replay counters, dispatch and exact completion on every trial. Apply the 20 tokens/s threshold to each candidate median separately, without pooling or rounding. The [higher performance target](https://github.com/n1024829/vllm-mi250/issues/109) uses the same denominator. Two passes cover this benchmark only. They do not establish service reliability or authorize a default change.

## Configuration

- Use [95cda23](https://github.com/n1024829/vllm-mi250/commit/95cda23ba97bf64bd4e31ee0e654eddcf6b8d039), the integration of the benchmark on 8ef0b57 with [#262](https://github.com/n1024829/vllm-mi250/pull/262) and [#268](https://github.com/n1024829/vllm-mi250/pull/268). The tested source tree under `src` is `e8c097de0d76f9217dbd464b2d589e87ea9dbf99`. The two dependencies supply the cached vocabulary and the short graph. The benchmark itself adds no runtime selector.
- Use checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` and runtime image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. Use the default profile, 4,096 context, 512-token chunk budget, two available slots, scalar index, BF16 model dtype, memory fraction 0.94 and seed 121818. Disable prefix reuse. The engine is eager at the vLLM level and Nano replays its own model graphs.
- Target workers use depth zero and enable `VLLM_CDNA2_NANO_4K`, `VLLM_CDNA2_NANO_GRAPH_4K`, `VLLM_CDNA2_NANO_PREFILL_4K`, `VLLM_CDNA2_NANO_CONV_SILU`, `VLLM_CDNA2_NANO_GATED_RMS` and `VLLM_CDNA2_NANO_FUSED_ROUTER`. Both use `VLLM_CDNA2_NANO_VOCAB_HEAD=cached_fp32`. Only H sets `VLLM_CDNA2_NANO_SHORT_GRAPH=1`. Leave the separate residual and parallel projection experiments out of both arms.
- Verify native depth one independently with `VLLM_CDNA2_NANO_MTP_GRAPH=1` and `VLLM_CDNA2_NANO_MTP_BATCH_GDP=1`, using its own two-row graph. Disable the target-only prefill and graph switches, fusions, short graph and cached vocabulary. Check repeated decisions, proposal and verification counts, stops and chosen-score error. Report acceptance separately.

## Counter reconciliation

The original offline reader rejected job 12885. It assumed the lifetime number of warm-ups and captures must be equal even before measurement. The installed engine can execute one warm-up before the worker [invalidates the graph](https://github.com/n1024829/vllm-mi250/blob/95cda23/src/vllm_cdna2/models/mistral5_nano/decode_graph.py#L121-L137). Invalidation releases the graph and preserves dispatch counters. Both installed arms of the earlier job 12869 recorded one warm-up, zero captures and zero replays before the study.

For job 12885 the initial state is reconstructed from the first recorded counters. Five eight-output controls require 34 replays after the first warm-up. Two scored 64-output requests add 126. G therefore enters with two warm-ups, one capture and 160 replays. H reuses six prompts totaling 37 additional rows after the first capture and enters with 197 replays. Both orders matched these exact counts on the convolution/RMS and router guards, and on the additional short graph guard in H. Every subsequent counter snapshot must start at the prior endpoint.

The corrected reader rejected 68 constant offsets to the initial counts in addition to the 688 original fault checks. Each measured request still requires zero captures, 63 head replays and either 63 body replays for G or 63 plus the prompt length for H. The scored warm-up is checked separately. No workload, timed sample, numerical rule or threshold changed.

## Measurements

Job 12885 completed in 22m29s and job 12892 in 22m40s. Both exited cleanly with no overlapping visible allocations on the node. Each job used the same four-core placement rule at startup and inference. Thread masks were checked and restored. The second pass reproduced the exact counter sequence above.

The cached router guard merged in 24a3914. Locally integrating #268 into 1eb5765 reproduced the full tested source tree. Rechecking on 8c7edd7 found only a new standalone quality module in the Nano package. All inference files and the benchmark script matched byte for byte. All 56 focused CPU checks passed on that integration. Check the installed dependency again before merge.

Two clean passes met the 20 tokens/s threshold.

- Pass 1 used job 12885 and wheel `9569b08fb4bf7b3a4f1ceaef725813cbff4e7eb722370418f19bfb2fe86a3b26`.
- Pass 2 used job 12892 and wheel `d892a5083af2ff6115536c9943ab231f7b144c069b87f24d05859fda1224f723`.

G is the installed control and H enables the short graph. Each row gives a median and range from three trials. The threshold uses the unrounded candidate median. Memory columns give maxima in MiB.

| Pass | Prompt | Arm | Decode (tokens/s) | First (ms) | Last (s) | Elapsed (s) | Peak | Reserved | ≥20 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | english | G1 | 19.643 (19.641–19.644) | 688.610 (687.309–688.660) | 3.896 (3.894–3.896) | 3.896 (3.894–3.896) | 57669.93 | 57820.00 | — |
| 1 | english | H1 | 22.667 (22.662–22.669) | 248.874 (248.754–249.193) | 3.028 (3.028–3.029) | 3.028 (3.028–3.029) | 57667.99 | 57816.00 | pass |
| 1 | english | H2 | 22.698 (22.697–22.700) | 248.397 (248.352–248.709) | 3.024 (3.024–3.024) | 3.024 (3.024–3.024) | 57667.99 | 57816.00 | pass |
| 1 | english | G2 | 19.692 (19.692–19.696) | 683.548 (682.477–685.138) | 3.883 (3.881–3.884) | 3.883 (3.881–3.884) | 57669.93 | 57820.00 | — |
| 1 | code | G1 | 19.646 (19.641–19.647) | 793.523 (792.905–794.893) | 4.001 (4.000–4.002) | 4.001 (4.000–4.002) | 57669.98 | 57820.00 | — |
| 1 | code | H1 | 22.671 (22.665–22.674) | 288.798 (288.790–288.839) | 3.068 (3.067–3.068) | 3.068 (3.067–3.069) | 57667.99 | 57816.00 | pass |
| 1 | code | H2 | 22.701 (22.696–22.704) | 288.173 (288.173–288.640) | 3.063 (3.063–3.064) | 3.063 (3.063–3.064) | 57667.99 | 57816.00 | pass |
| 1 | code | G2 | 19.690 (19.688–19.692) | 787.695 (786.803–788.766) | 3.987 (3.987–3.988) | 3.987 (3.987–3.988) | 57669.98 | 57820.00 | — |
| 2 | english | G1 | 19.637 (19.636–19.642) | 691.262 (690.260–691.790) | 3.899 (3.899–3.900) | 3.899 (3.899–3.900) | 57669.93 | 57820.00 | — |
| 2 | english | H1 | 22.707 (22.704–22.707) | 248.288 (248.161–248.862) | 3.023 (3.023–3.023) | 3.023 (3.023–3.023) | 57667.99 | 57816.00 | pass |
| 2 | english | H2 | 22.691 (22.691–22.696) | 248.723 (248.607–248.830) | 3.025 (3.025–3.025) | 3.025 (3.025–3.025) | 57667.99 | 57816.00 | pass |
| 2 | english | G2 | 19.665 (19.662–19.666) | 690.336 (690.254–690.405) | 3.894 (3.894–3.894) | 3.894 (3.894–3.895) | 57669.93 | 57820.00 | — |
| 2 | code | G1 | 19.632 (19.626–19.639) | 795.990 (795.687–797.574) | 4.005 (4.005–4.006) | 4.006 (4.005–4.006) | 57669.98 | 57820.00 | — |
| 2 | code | H1 | 22.702 (22.700–22.706) | 288.236 (288.209–288.517) | 3.063 (3.063–3.064) | 3.063 (3.063–3.064) | 57667.99 | 57816.00 | pass |
| 2 | code | H2 | 22.694 (22.691–22.694) | 288.834 (288.440–289.154) | 3.065 (3.065–3.065) | 3.065 (3.065–3.065) | 57667.99 | 57816.00 | pass |
| 2 | code | G2 | 19.660 (19.658–19.665) | 795.703 (792.100–796.429) | 4.000 (3.997–4.001) | 4.000 (3.997–4.001) | 57669.98 | 57820.00 | — |

Candidate relative to control, separately by launch order.

| Pass | Prompt | Order | Decode | First | Last | Elapsed | Peak Δ MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | english | G → H | +15.392% | -63.858% | -22.270% | -22.270% | -1.95 |
| 1 | english | H → G | +15.262% | -63.661% | -22.117% | -22.117% | -1.95 |
| 1 | code | G → H | +15.395% | -63.606% | -23.318% | -23.318% | -1.98 |
| 1 | code | H → G | +15.294% | -63.416% | -23.172% | -23.172% | -1.98 |
| 2 | english | G → H | +15.631% | -64.082% | -22.460% | -22.459% | -1.95 |
| 2 | english | H → G | +15.385% | -63.971% | -22.314% | -22.313% | -1.95 |
| 2 | code | G → H | +15.639% | -63.789% | -23.522% | -23.522% | -1.98 |
| 2 | code | H → G | +15.434% | -63.701% | -23.379% | -23.378% | -1.98 |

The separate depth-one native MTP check counts accepted tokens only at reached verification positions. No speculative tokens contribute to the target-only timings.

| Pass | Prompt | Replays | Proposals | Accepted / reached | Rate | Max error (nat) |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | english | 39 | 40 | 24/38 | 63.16% | 0.00024724007 |
| 1 | code | 38 | 39 | 25/36 | 69.44% | 0.00021848083 |
| 2 | english | 39 | 40 | 24/38 | 63.16% | 0.00024724007 |
| 2 | code | 38 | 39 | 25/36 | 69.44% | 0.00021848083 |
