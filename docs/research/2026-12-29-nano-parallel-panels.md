# Nano one-row MXFP8 projections, 29 December 2026

**Retain for fused short-graph experiments.** On English and code the single-request model reached 24.173–24.277 tokens/s, up 6.42–6.63% against the matched graph with original projections. Time to first token fell 6.55–6.73%. All four comparisons passed with unchanged peak allocation and reservation. This is diagnostic evidence for a private graph substitution. The installed model and serving defaults stay unchanged.

## Parallel panels on one MI210

[Issue #269](https://github.com/n1024829/vllm-mi250/issues/269) asks whether independent waves can cover the latency of the serial additions in a one-row signed projection. For 3,072 outputs the control has just 192 wavefronts for the entire product. Each of the 13 or 39 panels starts from zero, so a wave can compute 16 rows for one panel without waiting for any other panel. A second kernel sums the FP32 partials left to right, 64 rows per wave. Only the final store converts to the output type. Inputs, MXFP8 bytes, scale codes, signed conversion and every addition boundary stay fixed.

The trade is one extra launch and a write and read of each partial. For example, 3,072 × 4,096 grows from 192 to 2,496 waves in the first kernel and needs 48 in the second. Its 159,744-byte scratch is about 1.2% of the weight and scale bytes. Rollback uses the original ordered projector. The trial excludes routers, experts, lookup, prefill tiles and multi-row products.

### Component screen

Job 12867 ran [e69e7e5](https://github.com/n1024829/vllm-mi250/commit/e69e7e5) on one MI210 (gfx90a), PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385 and Triton 3.8.0. Image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, wheel SHA256 `3a889eb26686f14575c57dedd2e33df176beeaf66dac4044dd3602d96e8a634e`.

Use seed 269 and eight independent aligned banks per shape. Each graph evaluates all eight. Verify warm-up and capture counts, change a replay input, restore it, then check outputs and hashes again after timing and rollback. The four shifted-operand GPU tests also check signed zeros, cancellation across and within panels, scale extremes, output guards and unchanged inputs. Both FP32 and BF16 words must match. Two cancellation fixtures have exact sum one and ordered result zero. The experiment preserves that rounding. Six CPU checks include a separate E4M3 calculation and gfx90a compilation.

A is the ordered kernel. B includes both launches. Each cell gives median (minimum–maximum) µs per BF16 result across nine paired event samples of 32 replays, each divided by 256 products. The final row weights each statistic separately by the number of sites. The resulting range bounds the weighted sum across the individual screens.

| Output × input | Sites | AB, A | AB, B | BA, A | BA, B |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096 × 3072 | 36 | 65.771 (65.712–65.823) | 29.695 (29.656–30.305) | 65.788 (65.724–65.876) | 30.023 (29.969–30.047) |
| 3072 × 4096 | 36 | 86.089 (85.981–86.235) | 35.627 (35.138–36.808) | 86.111 (86.045–86.633) | 35.728 (35.674–35.988) |
| 12288 × 3072 | 4 | 183.764 (183.610–184.641) | 167.257 (167.126–167.758) | 183.685 (183.345–184.275) | 167.506 (167.404–168.059) |
| 3072 × 12288 | 4 | 253.053 (252.915–253.198) | 208.413 (208.207–209.090) | 253.163 (252.972–253.604) | 208.504 (208.408–208.960) |
| Weighted | 80 | 7214.211 (7207.056–7225.459) | 3854.273 (3833.930–3923.442) | 7215.754 (7208.952–7241.839) | 3871.042 (3866.402–3885.315) |

Both orders saved more than the required 1,000 µs, with separated envelopes and no shape regression. The largest incremental allocation stayed below 1 MiB. The following triples are control / partials / fold. Active blocks are the HIP occupancy API limit per compute unit for the launch. Actual utilization was not measured. All binaries had zero spills and zero private segment bytes. Assembly checks excluded fused FP32 multiply-add and dot instructions.

| Output × input | Panels | Extra bytes AB / BA | Registers | LDS bytes | Active blocks |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4096 × 3072 | 10 | 163840 / 163840 | 46 / 44 / 17 | 1024 / 1024 / 0 | 32 / 32 / 32 |
| 3072 × 4096 | 13 | 159744 / 159744 | 46 / 44 / 19 | 1024 / 1024 / 0 | 32 / 32 / 32 |
| 12288 × 3072 | 10 | 491520 / 491520 | 46 / 44 / 17 | 1024 / 1024 / 0 | 32 / 32 / 32 |
| 3072 × 12288 | 39 | 479232 / 479232 | 46 / 44 / 47 | 1024 / 1024 / 0 | 32 / 32 / 32 |

### Full model

Job 12886 overlaid only the candidate script on the [#104 study](https://github.com/n1024829/vllm-mi250/tree/95cda23). Local integration `b17e79fc734a4f89267bedde97c4459e339b3f02`, same image, wheel SHA256 `e7cc31ff7cfc2faaedbdd099dab7ad71d8cc6b6ad963eaee823cae377be2da09`. Slurm reported no visible overlapping allocation on the node. Both arms use the [installed fused short graph](https://github.com/n1024829/vllm-mi250/pull/268) and cached FP32 vocabulary head with the same four-core placement. G keeps the original panels. H replaces only the 80 registered signed products during the active graph. Run G1 H1 H2 G2 in fresh workers. G2 tests rollback.

Fingerprint all 80 pairs of raw matrices and codes before and after each arm. Require one visit per site in each warm-up and capture, with register counts, shared memory, spills and both assembly hashes matching the screen. Check each warm-up result against the ordered kernel during the state audit. Repeat both prompts under two stale-state conditions. Compare recorded routing, recurrent, residual and attention histories, probabilities, output tokens, scores and top two. Run the five short controls before substitution and again after removal.

The reader accounts for the startup warm-up identified in jobs 12869 and 12885. Clearing the graph twice resets the fusion and router guards but preserves the short graph totals. Before measurement require one warm-up, one capture and 132 replays for fusion and router, and four warm-ups, three captures, 474 replays, nine reused prompts and 57 prompt rows for the short graph. Check continuity and all deltas separately.

Use the unscored target-only loop from #104, one excluded scored warm-up then three measured requests per arm and prompt. English has six input tokens and code has seven. Divide 63 decode intervals by the time from the first to the 64th output. Medians and ranges use all three trials. Memory is the maximum in MiB.

| Prompt | Arm | Decode (tokens/s) | First (ms) | Last (s) | Elapsed (s) | Peak | Reserved |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| english | G1 | 22.772 (22.768–22.774) | 247.644 (247.322–247.644) | 3.014 (3.014–3.014) | 3.014 (3.014–3.014) | 57668.05 | 57816.00 |
| english | H1 | 24.266 (24.265–24.268) | 231.416 (231.329–231.633) | 2.828 (2.827–2.828) | 2.828 (2.828–2.828) | 57668.05 | 57816.00 |
| english | H2 | 24.173 (24.172–24.174) | 232.295 (232.103–232.470) | 2.838 (2.838–2.839) | 2.839 (2.838–2.839) | 57668.05 | 57816.00 |
| english | G2 | 22.715 (22.713–22.720) | 248.580 (248.361–248.729) | 3.022 (3.021–3.022) | 3.022 (3.021–3.022) | 57668.05 | 57816.00 |
| code | G1 | 22.766 (22.766–22.769) | 287.563 (287.507–287.763) | 3.055 (3.055–3.055) | 3.055 (3.055–3.055) | 57668.06 | 57816.00 |
| code | H1 | 24.277 (24.274–24.279) | 268.210 (268.175–268.340) | 2.863 (2.863–2.864) | 2.863 (2.863–2.864) | 57668.06 | 57816.00 |
| code | H2 | 24.184 (24.183–24.184) | 269.609 (269.497–269.712) | 2.875 (2.875–2.875) | 2.875 (2.875–2.875) | 57668.06 | 57816.00 |
| code | G2 | 22.720 (22.710–22.720) | 288.687 (288.655–288.720) | 3.062 (3.062–3.063) | 3.062 (3.062–3.063) | 57668.06 | 57816.00 |

Require ≥2% higher median decode and separated ranges in every comparison, ≤5% median first-token regression, no median elapsed regression and ≤4 MiB extra peak allocation. Compare H to G in each order independently.

| Order | Prompt | Decode | First | Elapsed | Peak Δ MiB | Gate |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| G → H | english | +6.560% | -6.553% | -6.192% | +0.00 | pass |
| G → H | code | +6.634% | -6.730% | -6.268% | +0.00 | pass |
| H → G | english | +6.419% | -6.551% | -6.079% | +0.00 | pass |
| H → G | code | +6.444% | -6.608% | -6.104% | +0.00 | pass |

### Decision and limits

The observed step savings were 2.656–2.733 ms, about four fifths of the isolated 3.345–3.360 ms estimate. The isolated graph reuses eight banks of a single shape in a loop. The model interleaves many shapes, weights and other operations. These measurements cannot attribute the difference to cache behavior or overlap. Use the measured full-model result for further comparisons.

Both orders reproduced the exact audit digest and scored histories. The pre-study counter reconstruction was fixed before opening the timing comparison, following the [earlier startup discrepancy](https://github.com/n1024829/vllm-mi250/pull/284). The offline reader rejected 125 injected faults and 88 additional counter offsets. Both jobs completed with exit code zero. The integrated runtime matched the local merge of #268 onto main at 1eb5765, source tree `e8c097de0d76f9217dbd464b2d589e87ea9dbf99`. The [candidate script](../../scripts/nano_parallel_panels.py) matched e69e7e5 byte for byte.

Restore the ordered projection by removing the scoped call to `launch` and creating a fresh graph. Existing captured graphs must be discarded because replay bypasses the Python dispatcher. Keep #104 qualification separate. No concurrency, long-context, speculative decoding or serving gains are claimed.
