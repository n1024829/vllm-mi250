# Nano sensitivity to one arithmetic change

31 December 2026 UTC · [#405](https://github.com/n1024829/vllm-mi250/issues/405) · calibration

**No mixed policy advances.** All 312 single-site changes altered local words. Of these, 267 changed membership, 268 changed gains, 271 changed mixtures, 283 changed FP32 recurrent state at decode and 285 changed sampled logits. There were zero top-token flips in 1,872 boundary predictions, including zero high-margin flips. Worst KL was 0.0000125 nat, but some top tens shared only six entries. These are correlated observations of one forced history. They cannot establish answer quality or safety on a fresh history.

### Ranked decisions

1. **Keep W1 repair. Investigate it first if a new correction method is available.** Only 176 local W1 words differed across the 28 trials. Removing correction changed subsequent routing, mixture, state and logits at layers 18 and 45. Layer 45 had only seven local changes, yet 5,247 later rows changed expert membership. The other 26 W1 trials had no observed downstream differences. Each nevertheless failed local parity. Reducing the cost of exact W1 correction while retaining those words is the most promising lead. In four full chunks per layer the median estimate interval was 20.3 ms versus 37.9 ms including compact and repair. Neither these intervals nor the apparently quiet layers establish a combined gain. Do not select a layer mask from this prompt.
2. **Keep W2 repair and ordered GDP.** W2 had 11,169 local differences and changed mixtures and state at every layer. The repaired outputs agreed with all corresponding ordered comparisons for both W1 and W2 on this input. The empirical repair's historical counterexamples still apply. GDP K has the largest per-layer matrix opportunity, but all K and V changes reached state. The final Q at layer 70 changed 1,466 words with no observed downstream change. Its entire measured control interval was only 7.48 ms. A missing downstream route near the end of the network does not imply robustness.
3. **Keep all activation casts.** Every isolated bypass changed sampled logits. Only the final FFN W1 and W2 at layer 71 avoided state changes, with no later GDP layer to expose them. Both have less than 0.3 ms of measured prefill preparation per site. Keep outlier handling off.

Every row in the detailed table is excluded. No composite was run, registered or selected. Hold any new design to a prospectively frozen policy, independent calibration and fresh #401 evaluation. No serving changes, sustained rates, end-to-end speedup or peak-memory comparison follow from this screen.

## Comparisons

Use [the registered exclusions](https://github.com/n1024829/vllm-mi250/issues/405#issuecomment-8264382881). Require unchanged top ten membership, order, gains, mixed experts and recurrent state, no high-margin flip (0.05 nat), maximum KL at most 0.001 nat and preserved exact controls. A proposal also needs a credible route to 1% improvement for a complete phase and no regression above 2% elsewhere. A trial on one calibration prompt cannot qualify a site or estimate population effects.

- **Matrix** changes only one GDP Q, K or V in prefill. Reuse the [#147 FP32 MFMA kernel](https://github.com/n1024829/vllm-mi250/blob/5e60bb32b7a009c206cf994df762f61d0b857749/scripts/nano_prefill_mfma.py) on the original contiguous BF16 input and weights with the actual output width. Check 17 rows of constant products for all three shapes and require MFMA instructions. Compare every prefill word to the wide ordered projection on the same input. Decode stays ordered.
- **Estimate** passes the uncorrected [#215 estimate](../../scripts/nano_grouped_repair.py) at one W1 or W2 for the four full chunks. Replay the packed correction privately and compare both outputs to the ordered stream with the same IDs and rows. Keep repairs everywhere else. Tail and decode remain ordered. The estimate still computes its mask and absolute mass.
- **Operand** changes only one scaled input at one layer, including the corresponding decode call. Retain the activation and projector via [#442](https://github.com/n1024829/vllm-mi250/pull/442). Local replays use identical reference operands. Measure the outlier option separately at that site's first full chunk without feeding it downstream. Preserve original BF16 values with nonzero absolute magnitude at least 7/8 of the row peak, keeping the MX reconstruction elsewhere. Charge the row reduction, comparison and select on top of casting. No combined policy.
- Keep the router, gain normalization, residuals, nonlinearities, state update and pages unchanged. [#406](https://github.com/n1024829/vllm-mi250/blob/dc68bec/docs/research/2026-12-31-nano-conv-profile.md) attributes about 3.75–3.84 s to experts and 2.70–2.79 s to GDP linear on 4K. It establishes no separate large pointwise opportunity for these trials.

Keep the [#113 single-token failures](2026-12-27-nano-decode-gemv.md), [#147 direct failure at 17 rows and 78,336 missed adversarial words](https://github.com/n1024829/vllm-mi250/blob/5e60bb3/docs/research/2026-12-28-nano-prefill-mfma.md), [#215 empirical limitations](2026-12-28-nano-grouped-experts.md) and [#386 contraction cost miss](https://github.com/n1024829/vllm-mi250/blob/7718804/docs/research/2026-12-31-nano-bounded-fma.md). The 11,264 teacher and 58,130 free decisions for repaired K provide no guarantee for a direct projection.

## Reproduction

Use one MI210 with TP1, one active request, MTP and prefix reuse disabled. Pin Nano `734979ee6f2e51b194a223139ce58b00f7a6dde2`, source `40de956b64adc6b8c278db6dc79af46c7960b423` and ROCm vLLM 0.35.0 image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. Build the wheel and use the #442 model settings with 4,096 context, 512 maximum batched tokens, scalar index and `wide16_expert128_qkv`. Keep the fast signed panels, grouped full chunks, ordered tail and fused prefill convolution. Temporarily use eager decode for observation. Capture-only optimizations are outside the trial.

Stage the [#442 harness](https://github.com/n1024829/vllm-mi250/blob/cf3e21680cd51803d97e891418e3cefc1c98da6e/scripts/nano_operand_probe.py), #147 kernel and [layer probe](https://github.com/n1024829/vllm-mi250/blob/a3cf9e7ec4c53fbfe4f9153b144bffc5c7bd7296/scripts/nano_layer_probe.py) by original filenames on the module path. Run the draft CPU contracts, then `nano_layer_probe.screen()` on device before loading the model. Call `nano_layer_probe.run(llm, llm.apply_model(lambda m: m)[0], output_directory)` under Torch inference mode.

Use the S405 synthetic prefix of 2,432 tokens and two forced teacher tokens. Verify actual forwarded IDs and positions, the length stop, four 512-row chunks, one 384-row tail and the first one-row decode. Compare six unforced full-vocabulary logit vectors with #105, 168 route and mixture checkpoints and 192 FP32 states. Require reset of 72 logical stores before every replay and re-run the original after **each** trial, checking exact restored state, mixtures, route IDs, gains and logits. Retire this prompt from held-out use. No old evaluation draws or new natural answers are used.

### MI210 receipts

The first two allocations ended with signal 9 during overlapping CPU workloads. Keep these records separate. Job 13257 stopped during startup after 185 s, wheel SHA-256 `9c3c508c5459738021f166d8f644bc253f2de22f72ed9c49d46a5e765cdafb33`. Job 13266 stopped after 544 s, wheel `1bdffad04a55c954e27ba7d230e97fd493dc5269ff92d60ad7b3c05c59ae38c0`. All 11 complete records in the latter reproduced on the isolated run, excluding timing.

Job 13268 ran exclusively on a single-GPU MI210 node for 5,581 s, wheel SHA-256 `5b5befca2ae93ea456dcd1122639f66815a3903d6eb15e5640b38bec768d33d3`. All 312 replays completed with matching rollback. Prompt digest `9e1838549b2e3166336b11bc31b46fe4ddc98583bfd5a6114f8e8013fe254fb4`. SHA-256 of the 313 private JSON records concatenated in filename order `18a5e71adff6b13aec2ecea5110c3ec422d7b79e1302a318e8876c1526069d46`. The branch removes all live overrides and retains [offline checks](../../scripts/nano_layer_probe.py). Discard the worker and use the unmodified model for rollback.

## Sensitivity and cost

N counts layer trials. Local through logits count trials with at least one difference, including permutations with unchanged membership under Order. High and Near count flipped winners above or equal to 0.05 nat and below it respectively. KL is in nats. Device event milliseconds are medians (minimum–maximum) across layers, including launch gaps and cold outliers. These are diagnostic intervals, one sample per site and phase except paired operand replays. The cost ceiling is the measured control interval if the operation could be deleted for free. Do not combine intervals or infer net savings.

- GDP sums five projection calls, including the BF16 conversion. The matrix path follows ordered on each input. The first call of each shape includes compilation.
- Grouped sums four projections. Control counts estimate, compaction and correction, excluding the private comparison copy, ordered verification and shared alignment. Trial counts estimate alone. Actual model replay always executes the private check.
- Operand estimates preparation alone from the two control and two bypass intervals on the first full chunk, weighted four times, plus the tail. It assumes representative fixed-width preparation cost. Non-activated bypasses carry event and host overhead despite zero preparation launches. W2 retains the activation. Decode is excluded from all time columns.

| Change | Site | N | Local | Member | Order | Gain | Mixed | State | Decode state | Logits | High | Near | Max KL | Control ms | Trial ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| matrix | attention.wq | 32 | 32 | 29 | 29 | 29 | 29 | 31 | 31 | 31 | 0 | 0 | 9.29e-06 | 7.46 (7.41–7.64) | 1.03 (1.03–117) |
| matrix | attention.wk | 32 | 32 | 29 | 29 | 29 | 29 | 32 | 32 | 32 | 0 | 0 | 1.08e-05 | 20.5 (20.3–20.5) | 2.81 (2.8–110) |
| matrix | attention.wv | 32 | 32 | 29 | 29 | 29 | 29 | 32 | 32 | 32 | 0 | 0 | 1.01e-05 | 10.7 (10.5–10.8) | 1.53 (1.53–107) |
| estimate | experts.w1 | 28 | 28 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 0 | 0 | 2.84e-06 | 37.9 (35.9–41.6) | 20.3 (18.2–24) |
| estimate | experts.w2 | 28 | 28 | 26 | 26 | 27 | 28 | 28 | 28 | 28 | 0 | 0 | 7.29e-06 | 28.9 (26.7–32.1) | 20.1 (18–23.5) |
| operand | ffn.ffn.w1 | 4 | 4 | 2 | 2 | 2 | 2 | 3 | 3 | 4 | 0 | 0 | 6.55e-06 | 0.118 (0.118–0.119) | 0.033 (0.0323–0.0334) |
| operand | ffn.ffn.w2 | 4 | 4 | 2 | 2 | 2 | 2 | 3 | 3 | 4 | 0 | 0 | 7.33e-06 | 0.295 (0.295–0.297) | 0.218 (0.217–0.22) |
| operand | attention.wq | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 0 | 0 | 5.58e-06 | 0.119 (0.118–0.12) | 0.0325 (0.0324–0.0334) |
| operand | attention.wk | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 0 | 0 | 1.17e-05 | 0.117 (0.116–0.118) | 0.0328 (0.0324–0.0334) |
| operand | attention.wv | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 0 | 0 | 5.84e-06 | 0.117 (0.116–0.118) | 0.0326 (0.0322–0.0334) |
| operand | attention.wo | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 0 | 0 | 5.56e-06 | 0.133 (0.132–0.135) | 0.0328 (0.0314–0.0329) |
| operand | attention.indexer.wq_b | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 8 | 0 | 0 | 5.26e-06 | 0.116 (0.115–0.118) | 0.0329 (0.0322–0.0337) |
| operand | shared_experts.w1 | 28 | 28 | 27 | 27 | 27 | 27 | 28 | 28 | 28 | 0 | 0 | 1.04e-05 | 0.119 (0.117–0.121) | 0.0328 (0.0318–0.0333) |
| operand | shared_experts.w2 | 28 | 28 | 27 | 27 | 27 | 27 | 28 | 28 | 28 | 0 | 0 | 7.88e-06 | 0.147 (0.145–0.149) | 0.119 (0.117–0.121) |
| operand | experts.w1 | 28 | 28 | 27 | 27 | 27 | 28 | 28 | 28 | 28 | 0 | 0 | 1.25e-05 | 0.0767 (0.0754–0.0785) | 0.0325 (0.032–0.0334) |
| operand | experts.w2 | 28 | 28 | 27 | 27 | 27 | 28 | 28 | 28 | 28 | 0 | 0 | 6.93e-06 | 0.818 (0.815–1.01) | 0.578 (0.569–0.632) |

## Outlier handling

Across the first 512 rows of each site there were 225,404,702 unequal values versus the unrounded activation. Restoring 385,652 selected elements eliminated only 356,174 differences (0.158%). The added operation was slower than the cast in 159 of 160 observations. The other cast took 80.8 ms on first use. These are local value counts, without error weighting or an inferred downstream quality effect. There is no cost case for adding this separate dispatch to the same arithmetic.

Cast measures MX preparation on the already activated input. Rescue measures the extra magnitude, maximum, threshold, mask and selection operations. Even just reading raw and rounded values and writing the result touches three BF16 arrays of 1,599,078,400 logical bytes each across these sites, excluding intermediate reductions and masks. Actual HBM transactions were not measured. Table times show median (minimum–maximum) across layers.

| Site | Sites | Kept values | MX errors | Remaining | Cast ms | Rescue ms |
|---|---|---|---|---|---|---|
| ffn.ffn.w1 | 4 | 3324 | 5897719 | 5894638 | 0.0246 (0.024–0.025) | 0.0789 (0.0768–0.0819) |
| ffn.ffn.w2 | 4 | 5297 | 7307715 | 7302778 | 0.0554 (0.0552–80.8) | 0.186 (0.184–0.328) |
| attention.wq | 8 | 10166 | 11797277 | 11787715 | 0.0245 (0.0243–0.0246) | 0.0787 (0.0773–0.0802) |
| attention.wk | 8 | 10166 | 11797277 | 11787715 | 0.0238 (0.0238–0.024) | 0.0791 (0.0766–0.0803) |
| attention.wv | 8 | 10166 | 11797277 | 11787715 | 0.024 (0.0237–0.0242) | 0.079 (0.0781–0.0803) |
| attention.wo | 8 | 20392 | 15688558 | 15669721 | 0.0278 (0.0274–0.0288) | 0.0899 (0.0891–0.0917) |
| attention.indexer.wq_b | 8 | 10206 | 11796546 | 11786997 | 0.0234 (0.0232–0.0238) | 0.0791 (0.0776–0.0806) |
| shared_experts.w1 | 28 | 23222 | 41283474 | 41261727 | 0.0245 (0.0242–0.025) | 0.0789 (0.0766–0.0802) |
| shared_experts.w2 | 28 | 25599 | 27665452 | 27642071 | 0.0279 (0.0266–0.0285) | 0.0911 (0.0898–0.102) |
| experts.w1 | 28 | 54908 | 10320971 | 10269504 | 0.0155 (0.0152–0.0162) | 0.0693 (0.0677–0.071) |
| experts.w2 | 28 | 212206 | 70052436 | 69857947 | 0.152 (0.151–0.152) | 0.455 (0.449–0.462) |

## Layer exclusions

Use checkpoint layer indices. Local counts changed BF16 words across the exposed projections. For operand changes count only the first full chunk, tail and one-row decode on identical inputs. Expert operand comparisons use the final mixed result. Membership, order-only and gains count changed token–layer rows. Mixes and states count changed tensors at layer boundaries. First route gives the first differing membership or order in chunk/layer/row order, then control and trial tenth-to-eleventh biased score gaps. First state gives chunk/layer. Chunks 0–3 are full, 4 is the tail and 5 is decode. A dash indicates no observed divergence. State Δ is maximum absolute error. Decode KL uses the distribution after consuming the first forced token.

<details>
<summary>All 312 trials and per-site ceilings</summary>

| Change | Layer | Site | Local | Membership | Order | Gains | Mixes | States | First route and gaps | First state | Peak state Δ | Max KL | Decode KL | High | Ceiling ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| estimate | 5 | experts.w1 | 5 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 38 |
| estimate | 7 | experts.w1 | 7 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 41.1 |
| estimate | 9 | experts.w1 | 5 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 38.1 |
| estimate | 12 | experts.w1 | 8 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 37.5 |
| estimate | 14 | experts.w1 | 13 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 38.7 |
| estimate | 16 | experts.w1 | 6 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 37.3 |
| estimate | 18 | experts.w1 | 12 | 21552 | 13358 | 40321 | 126 | 138 | 0/21/482 0.00098/0.000942 | 0/20 | 1.85 | 2.84e-06 | 1.09e-07 | 0 | 35.9 |
| estimate | 21 | experts.w1 | 3 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 37.3 |
| estimate | 23 | experts.w1 | 6 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 41.6 |
| estimate | 25 | experts.w1 | 8 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 37.1 |
| estimate | 27 | experts.w1 | 4 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 37.2 |
| estimate | 30 | experts.w1 | 3 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 36 |
| estimate | 32 | experts.w1 | 3 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 36.3 |
| estimate | 34 | experts.w1 | 9 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 38.6 |
| estimate | 36 | experts.w1 | 9 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 36.5 |
| estimate | 39 | experts.w1 | 6 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 36.1 |
| estimate | 41 | experts.w1 | 6 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 38.2 |
| estimate | 43 | experts.w1 | 3 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 38.2 |
| estimate | 45 | experts.w1 | 7 | 5247 | 7207 | 17139 | 54 | 66 | 0/48/506 0.0424/0.042 | 0/47 | 0.334 | 2.55e-06 | 4.17e-08 | 0 | 37.1 |
| estimate | 48 | experts.w1 | 4 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 37.8 |
| estimate | 50 | experts.w1 | 8 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 39.2 |
| estimate | 52 | experts.w1 | 5 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 37.8 |
| estimate | 54 | experts.w1 | 4 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 39.7 |
| estimate | 57 | experts.w1 | 4 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 38.9 |
| estimate | 59 | experts.w1 | 8 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 40.1 |
| estimate | 61 | experts.w1 | 5 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 39.2 |
| estimate | 64 | experts.w1 | 7 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 37.9 |
| estimate | 66 | experts.w1 | 8 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 38.2 |
| estimate | 5 | experts.w2 | 319 | 35603 | 17643 | 61509 | 164 | 174 | 0/9/71 0.0344/0.0338 | 0/7 | 1.51 | 2.57e-06 | 1.94e-08 | 0 | 29 |
| estimate | 7 | experts.w2 | 524 | 35227 | 17277 | 59841 | 158 | 168 | 0/12/42 0.00799/0.00824 | 0/9 | 1.94 | 2.82e-06 | 5.06e-08 | 0 | 32.1 |
| estimate | 9 | experts.w2 | 374 | 34498 | 16871 | 59694 | 154 | 162 | 0/12/162 0.0114/0.0113 | 0/11 | 1.69 | 6.14e-06 | 7.35e-08 | 0 | 28.8 |
| estimate | 12 | experts.w2 | 403 | 32449 | 15784 | 55188 | 145 | 156 | 0/16/41 0.00283/0.00281 | 0/14 | 1.85 | 2.99e-06 | 1.28e-08 | 0 | 28.9 |
| estimate | 14 | experts.w2 | 350 | 29118 | 15305 | 50759 | 140 | 150 | 0/18/126 9.86e-05/0.00066 | 0/16 | 0.956 | 6.34e-06 | 1.27e-07 | 0 | 29.3 |
| estimate | 16 | experts.w2 | 492 | 28543 | 15509 | 49320 | 134 | 144 | 0/21/88 0.0151/0.0149 | 0/18 | 2.4 | 2.83e-06 | 3.16e-08 | 0 | 28.5 |
| estimate | 18 | experts.w2 | 401 | 27352 | 15242 | 49077 | 130 | 138 | 0/21/124 0.00354/0.00342 | 0/20 | 1.45 | 4.54e-06 | 1.89e-07 | 0 | 26.9 |
| estimate | 21 | experts.w2 | 337 | 24433 | 15137 | 45440 | 122 | 132 | 0/25/43 0.00181/0.000866 | 0/23 | 1.78 | 7.29e-06 | 1.01e-07 | 0 | 28.4 |
| estimate | 23 | experts.w2 | 329 | 21341 | 14386 | 41671 | 116 | 126 | 0/27/114 0.000119/0.000325 | 0/25 | 0.745 | 2.25e-06 | 6.83e-08 | 0 | 32.1 |
| estimate | 25 | experts.w2 | 271 | 21435 | 14476 | 41363 | 110 | 120 | 0/30/4 0.00873/0.00899 | 0/27 | 0.57 | 1.18e-06 | 1.78e-08 | 0 | 28 |
| estimate | 27 | experts.w2 | 351 | 19682 | 14297 | 40664 | 106 | 114 | 0/30/54 0.0161/0.0161 | 0/29 | 0.925 | 6.5e-06 | 1.3e-07 | 0 | 28.4 |
| estimate | 30 | experts.w2 | 416 | 16475 | 13201 | 36246 | 98 | 108 | 0/32/24 0.0397/0.0398 | 0/32 | 1.33 | 2.42e-06 | 1.21e-08 | 0 | 27.1 |
| estimate | 32 | experts.w2 | 392 | 15377 | 12314 | 33522 | 92 | 102 | 0/36/41 0.00733/0.00942 | 0/34 | 1.09 | 4.87e-06 | 2.48e-08 | 0 | 27.5 |
| estimate | 34 | experts.w2 | 359 | 14218 | 11965 | 31408 | 86 | 96 | 0/39/19 0.0465/0.0459 | 0/36 | 0.664 | 3.36e-06 | 5.27e-08 | 0 | 29.3 |
| estimate | 36 | experts.w2 | 415 | 12969 | 11481 | 30719 | 82 | 90 | 0/39/70 0.00102/0.000979 | 0/38 | 0.433 | 2.09e-06 | 4.53e-08 | 0 | 27.8 |
| estimate | 39 | experts.w2 | 265 | 9998 | 10148 | 26273 | 74 | 84 | 0/43/46 0.0368/0.036 | 0/41 | 0.241 | 1.37e-06 | 7.66e-08 | 0 | 26.7 |
| estimate | 41 | experts.w2 | 393 | 9099 | 9718 | 24147 | 68 | 78 | 0/45/25 0.0809/0.0781 | 0/43 | 0.36 | 2.02e-06 | 6.59e-09 | 0 | 29.3 |
| estimate | 43 | experts.w2 | 328 | 7268 | 8411 | 19879 | 62 | 72 | 0/48/233 0.00366/0.00267 | 0/45 | 0.26 | 1.11e-06 | 5.12e-09 | 0 | 29.1 |
| estimate | 45 | experts.w2 | 458 | 6900 | 8865 | 21662 | 58 | 66 | 0/48/64 2.62e-05/2.48e-05 | 0/47 | 0.237 | 8.31e-07 | 2.96e-08 | 0 | 28.3 |
| estimate | 48 | experts.w2 | 392 | 3905 | 6347 | 15765 | 50 | 60 | 0/50/185 0.000545/0.000541 | 0/50 | 0.164 | 1.67e-06 | 4.11e-08 | 0 | 28.9 |
| estimate | 50 | experts.w2 | 492 | 3083 | 5448 | 14191 | 44 | 54 | 0/54/63 0.0007/0.000477 | 0/52 | 0.214 | 1.39e-06 | 4.39e-09 | 0 | 30.5 |
| estimate | 52 | experts.w2 | 503 | 2376 | 4306 | 11254 | 38 | 48 | 0/57/189 9.51e-05/0.000217 | 0/54 | 0.112 | 1.61e-06 | 1.01e-07 | 0 | 29 |
| estimate | 54 | experts.w2 | 457 | 2051 | 3923 | 11758 | 34 | 42 | 0/57/99 0.0331/0.0332 | 0/56 | 0.136 | 1.16e-06 | 2.55e-08 | 0 | 30.6 |
| estimate | 57 | experts.w2 | 478 | 1007 | 2083 | 7267 | 26 | 36 | 0/61/22 0.0261/0.025 | 0/59 | 0.0968 | 1.34e-06 | 2.21e-08 | 0 | 29.8 |
| estimate | 59 | experts.w2 | 536 | 679 | 1480 | 4895 | 20 | 30 | 0/61/267 0.00184/0.00164 | 0/61 | 0.0827 | 6.91e-07 | 6.27e-09 | 0 | 31 |
| estimate | 61 | experts.w2 | 333 | 442 | 1009 | 4753 | 16 | 24 | 0/64/64 0.00479/0.0049 | 0/63 | 0.0766 | 1.73e-06 | 1.79e-08 | 0 | 30.5 |
| estimate | 64 | experts.w2 | 393 | 0 | 0 | 31 | 8 | 18 | — | 0/66 | 0.0301 | 1.44e-07 | 1.96e-09 | 0 | 28.9 |
| estimate | 66 | experts.w2 | 408 | 0 | 0 | 0 | 4 | 12 | — | 0/68 | 0.00962 | 7.98e-08 | 5.06e-10 | 0 | 29.2 |
| matrix | 0 | attention.wk | 4776 | 40122 | 19833 | 68040 | 168 | 192 | 0/5/7 0.00388/0.0042 | 0/0 | 1.37 | 3.04e-06 | 2.07e-07 | 0 | 20.3 |
| matrix | 2 | attention.wk | 3369 | 39403 | 19552 | 67928 | 168 | 186 | 0/5/7 0.00388/0.00398 | 0/2 | 1.28 | 4.03e-06 | 1.04e-08 | 0 | 20.5 |
| matrix | 4 | attention.wk | 3581 | 38645 | 18765 | 67879 | 168 | 180 | 0/5/46 0.00133/0.0013 | 0/4 | 2.88 | 7.2e-06 | 1.41e-07 | 0 | 20.4 |
| matrix | 7 | attention.wk | 4013 | 37158 | 17685 | 63059 | 156 | 174 | 0/9/29 0.00481/0.00432 | 0/7 | 1.63 | 4.31e-06 | 3.07e-08 | 0 | 20.5 |
| matrix | 9 | attention.wk | 4087 | 36288 | 17142 | 60725 | 150 | 168 | 0/12/21 5e-05/0.000114 | 0/9 | 2.57 | 2.32e-06 | 2.29e-08 | 0 | 20.5 |
| matrix | 11 | attention.wk | 3871 | 35306 | 16885 | 60605 | 150 | 162 | 0/12/43 0.000727/0.000714 | 0/11 | 2.74 | 7.52e-06 | 1.05e-08 | 0 | 20.5 |
| matrix | 14 | attention.wk | 4568 | 32492 | 16080 | 55689 | 138 | 156 | 0/16/20 0.000599/0.000703 | 0/14 | 1.99 | 1.08e-05 | 3.1e-08 | 0 | 20.5 |
| matrix | 16 | attention.wk | 4088 | 31341 | 15873 | 53469 | 132 | 150 | 0/18/7 0.0053/0.00518 | 0/16 | 1.63 | 4.54e-06 | 1.86e-07 | 0 | 20.5 |
| matrix | 18 | attention.wk | 4473 | 30074 | 15616 | 51072 | 126 | 144 | 0/21/19 0.00894/0.0105 | 0/18 | 1.4 | 2.97e-06 | 4.18e-08 | 0 | 20.5 |
| matrix | 20 | attention.wk | 3724 | 28714 | 15578 | 50914 | 126 | 138 | 0/21/89 0.00539/0.00536 | 0/20 | 1.65 | 4.04e-06 | 1.57e-08 | 0 | 20.5 |
| matrix | 23 | attention.wk | 4831 | 24544 | 15332 | 46195 | 114 | 132 | 0/25/5 0.000141/0.000859 | 0/23 | 1.61 | 3.42e-06 | 5.47e-09 | 0 | 20.5 |
| matrix | 25 | attention.wk | 4869 | 22594 | 15090 | 43763 | 108 | 126 | 0/27/27 0.0119/0.00761 | 0/25 | 2.15 | 1.42e-06 | 1.8e-08 | 0 | 20.5 |
| matrix | 27 | attention.wk | 5376 | 21099 | 14598 | 41255 | 102 | 120 | 0/30/18 0.00098/0.000987 | 0/27 | 0.952 | 2.11e-06 | 1.73e-07 | 0 | 20.4 |
| matrix | 29 | attention.wk | 4896 | 19966 | 14460 | 41322 | 102 | 114 | 0/30/163 0.0122/0.012 | 0/29 | 0.987 | 1.4e-06 | 8.98e-09 | 0 | 20.5 |
| matrix | 32 | attention.wk | 5595 | 16462 | 13096 | 36478 | 90 | 108 | 0/34/14 0.000184/0.000359 | 0/32 | 1.23 | 4.8e-06 | 5.08e-08 | 0 | 20.4 |
| matrix | 34 | attention.wk | 5189 | 15303 | 12438 | 33996 | 84 | 102 | 0/36/8 0.0123/0.0123 | 0/34 | 1.08 | 2.21e-06 | 4.2e-08 | 0 | 20.5 |
| matrix | 36 | attention.wk | 6015 | 14149 | 12035 | 31590 | 78 | 96 | 0/39/9 0.0292/0.0296 | 0/36 | 0.515 | 3.22e-06 | 7.28e-09 | 0 | 20.5 |
| matrix | 38 | attention.wk | 4657 | 12942 | 11908 | 31548 | 78 | 90 | 0/39/56 0.000786/0.000774 | 0/38 | 0.516 | 2.57e-06 | 3.97e-08 | 0 | 20.5 |
| matrix | 41 | attention.wk | 5154 | 9892 | 10420 | 26707 | 66 | 84 | 0/43/12 0.0328/0.0333 | 0/41 | 0.34 | 2.23e-06 | 8.05e-08 | 0 | 20.5 |
| matrix | 43 | attention.wk | 5454 | 9122 | 9639 | 24313 | 60 | 78 | 0/45/2 0.000427/0.000206 | 0/43 | 0.295 | 1.12e-06 | 6.81e-08 | 0 | 20.5 |
| matrix | 45 | attention.wk | 5459 | 8083 | 9143 | 21897 | 54 | 72 | 0/48/5 0.000504/0.00041 | 0/45 | 0.485 | 9.38e-07 | 6.66e-09 | 0 | 20.5 |
| matrix | 47 | attention.wk | 4512 | 6699 | 8970 | 21821 | 54 | 66 | 0/48/18 0.000106/0.000193 | 0/47 | 0.265 | 1.15e-06 | 1.89e-08 | 0 | 20.5 |
| matrix | 50 | attention.wk | 5005 | 3988 | 6754 | 17006 | 42 | 60 | 0/52/10 0.00094/0.00147 | 0/50 | 0.228 | 3.09e-06 | 1.03e-08 | 0 | 20.4 |
| matrix | 52 | attention.wk | 5235 | 3095 | 5499 | 14448 | 36 | 54 | 0/54/14 0.000224/7.98e-05 | 0/52 | 0.156 | 1.2e-06 | 5e-08 | 0 | 20.5 |
| matrix | 54 | attention.wk | 4074 | 2514 | 4623 | 12145 | 30 | 48 | 0/57/5 0.00732/0.00699 | 0/54 | 0.137 | 4.17e-06 | 3.03e-08 | 0 | 20.5 |
| matrix | 56 | attention.wk | 5097 | 2115 | 3973 | 12150 | 30 | 42 | 0/57/131 0.00117/0.00132 | 0/56 | 0.118 | 1.04e-06 | 8.2e-08 | 0 | 20.5 |
| matrix | 59 | attention.wk | 4490 | 995 | 2015 | 7269 | 18 | 36 | 0/61/28 0.0161/0.0169 | 0/59 | 0.0799 | 3.25e-07 | 4e-09 | 0 | 20.5 |
| matrix | 61 | attention.wk | 4124 | 657 | 1413 | 4838 | 12 | 30 | 0/64/55 0.011/0.0116 | 0/61 | 0.0666 | 9.96e-07 | 3.08e-08 | 0 | 20.5 |
| matrix | 63 | attention.wk | 4158 | 433 | 1006 | 4858 | 12 | 24 | 0/64/27 0.00261/0.00269 | 0/63 | 0.0756 | 4.17e-07 | 4.97e-08 | 0 | 20.5 |
| matrix | 66 | attention.wk | 3806 | 0 | 0 | 0 | 0 | 18 | — | 0/66 | 0.0261 | 9.65e-08 | 6.97e-10 | 0 | 20.5 |
| matrix | 68 | attention.wk | 3594 | 0 | 0 | 0 | 0 | 12 | — | 0/68 | 0.0221 | 1.45e-07 | 1.57e-10 | 0 | 20.5 |
| matrix | 70 | attention.wk | 4157 | 0 | 0 | 0 | 0 | 6 | — | 0/70 | 0.00135 | 1.42e-09 | 2.54e-11 | 0 | 20.5 |
| matrix | 0 | attention.wq | 2225 | 39737 | 19943 | 67956 | 168 | 186 | 0/5/6 0.00474/0.00447 | 0/2 | 3.27 | 2.24e-06 | 1.97e-07 | 0 | 7.43 |
| matrix | 2 | attention.wq | 1260 | 39119 | 19290 | 68040 | 168 | 180 | 0/5/5 0.0012/0.00116 | 0/4 | 1.24 | 2.35e-06 | 5.36e-08 | 0 | 7.41 |
| matrix | 4 | attention.wq | 1302 | 38179 | 18672 | 65873 | 167 | 174 | 0/5/160 0.00224/0.00226 | 0/7 | 2.02 | 9.29e-06 | 1.33e-07 | 0 | 7.44 |
| matrix | 7 | attention.wq | 1408 | 36774 | 17272 | 61010 | 155 | 168 | 0/9/8 0.000718/0.000193 | 0/9 | 1.33 | 3.51e-06 | 5.25e-08 | 0 | 7.59 |
| matrix | 9 | attention.wq | 1480 | 35728 | 16932 | 60575 | 150 | 162 | 0/12/11 0.000392/0.00016 | 0/11 | 1.13 | 2.81e-06 | 3.54e-08 | 0 | 7.46 |
| matrix | 11 | attention.wq | 1420 | 34784 | 16861 | 58646 | 149 | 156 | 0/12/76 0.00307/0.00307 | 0/14 | 1.68 | 2.52e-06 | 1.43e-07 | 0 | 7.5 |
| matrix | 14 | attention.wq | 1526 | 32234 | 15702 | 53831 | 137 | 150 | 0/16/208 0.00088/0.0013 | 0/16 | 2.04 | 4.2e-06 | 2.48e-08 | 0 | 7.43 |
| matrix | 16 | attention.wq | 1545 | 31032 | 15577 | 51497 | 131 | 144 | 0/18/45 5.08e-06/0.000197 | 0/18 | 2.18 | 3.55e-06 | 1.38e-07 | 0 | 7.47 |
| matrix | 18 | attention.wq | 1528 | 29644 | 15713 | 51072 | 126 | 138 | 0/21/46 0.000177/6.6e-05 | 0/20 | 2.01 | 4.86e-06 | 1.55e-07 | 0 | 7.45 |
| matrix | 20 | attention.wq | 1340 | 27804 | 15603 | 48702 | 125 | 132 | 0/21/109 0.000243/0.000263 | 0/23 | 1.78 | 5.15e-06 | 1.78e-08 | 0 | 7.47 |
| matrix | 23 | attention.wq | 1665 | 23485 | 15010 | 43946 | 113 | 126 | 0/25/42 0.000594/0.0005 | 0/25 | 1.44 | 2.49e-06 | 2.8e-08 | 0 | 7.44 |
| matrix | 25 | attention.wq | 1762 | 21904 | 14770 | 41661 | 107 | 120 | 0/27/18 0.0087/0.00776 | 0/27 | 1.42 | 8.99e-06 | 1.7e-08 | 0 | 7.45 |
| matrix | 27 | attention.wq | 1900 | 20455 | 14669 | 41208 | 102 | 114 | 0/30/11 0.00114/0.000307 | 0/29 | 0.814 | 5.41e-06 | 3.49e-08 | 0 | 7.42 |
| matrix | 29 | attention.wq | 1749 | 18507 | 14106 | 38309 | 101 | 108 | 0/30/159 0.021/0.0209 | 0/32 | 1.31 | 4.04e-06 | 3.98e-09 | 0 | 7.45 |
| matrix | 32 | attention.wq | 2028 | 16033 | 12541 | 34389 | 89 | 102 | 0/34/44 0.00179/0.00119 | 0/34 | 0.456 | 1.19e-06 | 8.96e-08 | 0 | 7.64 |
| matrix | 34 | attention.wq | 1837 | 14646 | 12176 | 32063 | 83 | 96 | 0/36/21 0.0087/0.00748 | 0/36 | 0.671 | 1.9e-06 | 1.69e-08 | 0 | 7.45 |
| matrix | 36 | attention.wq | 2133 | 13957 | 11716 | 31538 | 78 | 90 | 0/39/19 0.0465/0.0471 | 0/38 | 0.328 | 2.38e-06 | 4.47e-08 | 0 | 7.46 |
| matrix | 38 | attention.wq | 1661 | 12614 | 11777 | 29624 | 77 | 84 | 0/41/2 0.0101/0.01 | 0/41 | 0.34 | 3.49e-06 | 3.03e-08 | 0 | 7.48 |
| matrix | 41 | attention.wq | 1774 | 9555 | 9999 | 24770 | 65 | 78 | 0/43/53 0.000225/0.000134 | 0/43 | 0.288 | 4.12e-06 | 2.69e-08 | 0 | 7.62 |
| matrix | 43 | attention.wq | 1858 | 8424 | 9489 | 22316 | 59 | 72 | 0/45/118 0.015/0.0141 | 0/45 | 0.345 | 3.76e-06 | 2.94e-08 | 0 | 7.44 |
| matrix | 45 | attention.wq | 1980 | 7391 | 9153 | 21789 | 54 | 66 | 0/48/31 0.0147/0.0122 | 0/47 | 0.339 | 2.7e-06 | 1.3e-08 | 0 | 7.47 |
| matrix | 47 | attention.wq | 1696 | 6179 | 8777 | 19805 | 53 | 60 | 0/48/120 2.45e-06/7.94e-05 | 0/50 | 0.2 | 1.05e-06 | 6.91e-08 | 0 | 7.44 |
| matrix | 50 | attention.wq | 1788 | 3585 | 6012 | 15009 | 41 | 54 | 0/52/49 0.00558/0.0045 | 0/52 | 0.153 | 1.24e-06 | 2.45e-08 | 0 | 7.63 |
| matrix | 52 | attention.wq | 1844 | 2794 | 4990 | 12526 | 35 | 48 | 0/54/46 0.000758/0.000553 | 0/54 | 0.116 | 1.72e-06 | 5.74e-09 | 0 | 7.42 |
| matrix | 54 | attention.wq | 1619 | 2347 | 4304 | 12060 | 30 | 42 | 0/57/40 0.0119/0.0116 | 0/56 | 0.135 | 1.79e-06 | 8.88e-09 | 0 | 7.47 |
| matrix | 56 | attention.wq | 1817 | 1909 | 3785 | 10117 | 29 | 36 | 0/57/148 7.86e-05/5.21e-05 | 0/59 | 0.142 | 5.86e-07 | 2.56e-08 | 0 | 7.5 |
| matrix | 59 | attention.wq | 1647 | 780 | 1567 | 5224 | 17 | 30 | 0/61/45 0.00995/0.00968 | 0/61 | 0.13 | 3.12e-07 | 2.3e-08 | 0 | 7.47 |
| matrix | 61 | attention.wq | 1589 | 551 | 1179 | 4860 | 12 | 24 | 0/64/4 0.0216/0.0214 | 0/63 | 0.11 | 5e-07 | 4.83e-08 | 0 | 7.43 |
| matrix | 63 | attention.wq | 1488 | 376 | 933 | 2737 | 11 | 18 | 0/64/100 0.0209/0.0208 | 0/66 | 0.0756 | 3.37e-07 | 2.28e-08 | 0 | 7.48 |
| matrix | 66 | attention.wq | 1337 | 0 | 0 | 0 | 0 | 12 | — | 0/68 | 0.0234 | 1.25e-07 | 1.06e-09 | 0 | 7.46 |
| matrix | 68 | attention.wq | 1210 | 0 | 0 | 0 | 0 | 6 | — | 0/70 | 0.00449 | 7.29e-09 | 1.28e-10 | 0 | 7.48 |
| matrix | 70 | attention.wq | 1466 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 0 | 0 | 0 | 7.48 |
| matrix | 0 | attention.wv | 1611 | 39798 | 19858 | 68012 | 168 | 192 | 0/5/5 0.0012/0.0012 | 0/0 | 1.81 | 4.44e-06 | 3.26e-08 | 0 | 10.5 |
| matrix | 2 | attention.wv | 1623 | 39251 | 19408 | 68040 | 168 | 186 | 0/5/5 0.0012/0.00135 | 0/2 | 1.05 | 5.54e-06 | 5.22e-08 | 0 | 10.8 |
| matrix | 4 | attention.wv | 2200 | 38614 | 18723 | 67083 | 168 | 180 | 0/5/159 0.000316/0.000229 | 0/4 | 1.99 | 6.92e-06 | 2.43e-08 | 0 | 10.6 |
| matrix | 7 | attention.wv | 2156 | 36863 | 17431 | 62402 | 156 | 174 | 0/9/63 7.27e-05/9.32e-05 | 0/7 | 1.67 | 7.67e-06 | 1.61e-08 | 0 | 10.6 |
| matrix | 9 | attention.wv | 1858 | 36231 | 17192 | 60775 | 150 | 168 | 0/12/4 0.000408/0.00026 | 0/9 | 1.93 | 3.37e-06 | 2.22e-08 | 0 | 10.7 |
| matrix | 11 | attention.wv | 2560 | 35408 | 16632 | 59567 | 150 | 162 | 0/12/218 0.00757/0.00757 | 0/11 | 1.41 | 2.39e-06 | 2.66e-08 | 0 | 10.6 |
| matrix | 14 | attention.wv | 2319 | 32339 | 15639 | 54408 | 137 | 156 | 0/16/37 0.00678/0.00693 | 0/14 | 1.84 | 2.99e-06 | 2.22e-07 | 0 | 10.7 |
| matrix | 16 | attention.wv | 2620 | 30850 | 15928 | 52892 | 132 | 150 | 0/18/110 0.00237/0.00211 | 0/16 | 0.824 | 1.01e-05 | 7.87e-08 | 0 | 10.7 |
| matrix | 18 | attention.wv | 2228 | 29626 | 15681 | 50988 | 126 | 144 | 0/21/34 0.000479/4.79e-05 | 0/18 | 1.58 | 1.58e-06 | 3.12e-08 | 0 | 10.8 |
| matrix | 20 | attention.wv | 2793 | 28117 | 15782 | 50253 | 126 | 138 | 0/21/171 0.00745/0.00731 | 0/20 | 1.78 | 2.8e-06 | 1.77e-07 | 0 | 10.8 |
| matrix | 23 | attention.wv | 2704 | 23967 | 15275 | 45406 | 114 | 132 | 0/25/8 0.00012/0.000242 | 0/23 | 0.741 | 6.53e-06 | 3.67e-08 | 0 | 10.7 |
| matrix | 25 | attention.wv | 3020 | 22008 | 14784 | 42795 | 108 | 126 | 0/27/18 0.0087/0.00796 | 0/25 | 1.37 | 7.21e-06 | 1.08e-07 | 0 | 10.7 |
| matrix | 27 | attention.wv | 2690 | 20898 | 14552 | 41310 | 102 | 120 | 0/30/4 0.00873/0.00876 | 0/27 | 0.843 | 8.75e-06 | 1.62e-07 | 0 | 10.6 |
| matrix | 29 | attention.wv | 3074 | 19510 | 14551 | 40847 | 102 | 114 | 0/30/233 0.00134/0.00139 | 0/29 | 1.33 | 3.35e-06 | 1.78e-08 | 0 | 10.7 |
| matrix | 32 | attention.wv | 2914 | 16187 | 12943 | 35950 | 90 | 108 | 0/34/14 0.000184/0.00203 | 0/32 | 0.979 | 1.59e-06 | 7.78e-09 | 0 | 10.7 |
| matrix | 34 | attention.wv | 2925 | 14971 | 12353 | 33597 | 84 | 102 | 0/36/19 0.0256/0.0258 | 0/34 | 0.852 | 2.6e-06 | 6.82e-08 | 0 | 10.6 |
| matrix | 36 | attention.wv | 3092 | 13864 | 12043 | 31616 | 78 | 96 | 0/39/1 0.00556/0.00579 | 0/36 | 0.499 | 2.2e-06 | 1.33e-08 | 0 | 10.8 |
| matrix | 38 | attention.wv | 3433 | 12874 | 11741 | 31141 | 78 | 90 | 0/39/450 0.0186/0.0186 | 0/38 | 0.44 | 1.85e-06 | 2.94e-08 | 0 | 10.7 |
| matrix | 41 | attention.wv | 3270 | 9884 | 10148 | 26508 | 66 | 84 | 0/43/26 0.0422/0.0427 | 0/41 | 0.285 | 9.38e-07 | 1.18e-08 | 0 | 10.6 |
| matrix | 43 | attention.wv | 2946 | 8501 | 9513 | 23377 | 60 | 78 | 0/45/54 0.00473/0.00148 | 0/43 | 0.217 | 2.67e-06 | 1.25e-08 | 0 | 10.7 |
| matrix | 45 | attention.wv | 2943 | 7744 | 9298 | 21870 | 54 | 72 | 0/48/31 0.0147/0.0154 | 0/45 | 0.192 | 2.79e-06 | 1.13e-08 | 0 | 10.7 |
| matrix | 47 | attention.wv | 3173 | 6397 | 8745 | 21122 | 53 | 66 | 0/48/108 0.0132/0.0132 | 0/47 | 0.195 | 2.16e-06 | 8.06e-08 | 0 | 10.8 |
| matrix | 50 | attention.wv | 3530 | 3725 | 6359 | 16285 | 42 | 60 | 0/52/57 0.00118/0.00054 | 0/50 | 0.257 | 2.23e-06 | 2.1e-07 | 0 | 10.6 |
| matrix | 52 | attention.wv | 3057 | 3007 | 5085 | 13409 | 36 | 54 | 0/54/14 0.000224/3.43e-05 | 0/52 | 0.211 | 4.01e-07 | 1.03e-08 | 0 | 10.7 |
| matrix | 54 | attention.wv | 2465 | 2404 | 4431 | 12140 | 30 | 48 | 0/57/5 0.00732/0.00601 | 0/54 | 0.111 | 7.78e-07 | 1.85e-08 | 0 | 10.6 |
| matrix | 56 | attention.wv | 3394 | 1984 | 3870 | 11404 | 29 | 42 | 0/57/106 0.00281/0.00283 | 0/56 | 0.127 | 3.22e-06 | 5.66e-09 | 0 | 10.6 |
| matrix | 59 | attention.wv | 3021 | 864 | 1743 | 6618 | 18 | 36 | 0/61/5 0.00385/0.00412 | 0/59 | 0.0946 | 8.72e-07 | 1.55e-08 | 0 | 10.7 |
| matrix | 61 | attention.wv | 3130 | 575 | 1270 | 4854 | 12 | 30 | 0/64/13 0.00795/0.00741 | 0/61 | 0.0645 | 1.43e-06 | 5.46e-09 | 0 | 10.8 |
| matrix | 63 | attention.wv | 3039 | 380 | 883 | 4194 | 11 | 24 | 0/64/112 0.0724/0.0725 | 0/63 | 0.0725 | 4.34e-07 | 7.12e-08 | 0 | 10.6 |
| matrix | 66 | attention.wv | 2637 | 0 | 0 | 0 | 0 | 18 | — | 0/66 | 0.0241 | 8.49e-08 | 1.57e-09 | 0 | 10.6 |
| matrix | 68 | attention.wv | 2673 | 0 | 0 | 0 | 0 | 12 | — | 0/68 | 0.00763 | 2.95e-08 | 5.83e-10 | 0 | 10.6 |
| matrix | 70 | attention.wv | 3270 | 0 | 0 | 0 | 0 | 6 | — | 0/70 | 9.95e-05 | 1.64e-09 | 2.1e-11 | 0 | 10.7 |
| operand | 5 | attention.indexer.wq_b | 403693 | 5464 | 3348 | 10356 | 54 | 58 | 4/7/7 0.00633/0.00637 | 4/7 | 1.06 | 2.93e-06 | 1.07e-07 | 0 | 0.118 |
| operand | 12 | attention.indexer.wq_b | 413127 | 4952 | 2951 | 9165 | 48 | 52 | 4/14/16 0.017/0.0172 | 4/14 | 0.261 | 4.58e-06 | 8.48e-08 | 0 | 0.116 |
| operand | 21 | attention.indexer.wq_b | 403244 | 3817 | 2700 | 7540 | 40 | 44 | 4/23/21 0.00208/0.00207 | 4/23 | 0.214 | 5.26e-06 | 1.26e-08 | 0 | 0.116 |
| operand | 30 | attention.indexer.wq_b | 404257 | 2712 | 2153 | 5885 | 32 | 36 | 4/32/13 0.00143/1.43e-05 | 4/32 | 0.342 | 9.24e-07 | 7.22e-08 | 0 | 0.116 |
| operand | 39 | attention.indexer.wq_b | 411753 | 1847 | 1832 | 4577 | 24 | 28 | 4/41/1 0.00555/0.00592 | 4/41 | 0.148 | 1.31e-06 | 6.53e-08 | 0 | 0.116 |
| operand | 48 | attention.indexer.wq_b | 395669 | 900 | 1263 | 2994 | 16 | 20 | 4/50/15 0.00191/0.00184 | 4/50 | 0.13 | 2.46e-06 | 4.86e-09 | 0 | 0.115 |
| operand | 57 | attention.indexer.wq_b | 413679 | 284 | 547 | 1493 | 8 | 12 | 4/59/9 0.00102/0.00123 | 4/59 | 0.0614 | 3.9e-07 | 3.38e-08 | 0 | 0.115 |
| operand | 64 | attention.indexer.wq_b | 405032 | 20 | 82 | 333 | 2 | 6 | 4/66/7 0.00204/0.000488 | 4/66 | 0.0283 | 2.16e-07 | 1.42e-09 | 0 | 0.116 |
| operand | 5 | attention.wk | 208158 | 39450 | 18956 | 65664 | 162 | 174 | 0/7/1 2.29e-05/0.000219 | 0/7 | 3.27 | 5.16e-06 | 6.15e-08 | 0 | 0.117 |
| operand | 12 | attention.wk | 205563 | 36120 | 16651 | 58368 | 144 | 156 | 0/14/6 6.49e-05/0.000225 | 0/14 | 1.82 | 3.97e-06 | 3.88e-08 | 0 | 0.116 |
| operand | 21 | attention.wk | 201158 | 29468 | 15529 | 48640 | 120 | 132 | 0/23/6 0.00484/0.00215 | 0/23 | 1.1 | 1.8e-06 | 1.13e-07 | 0 | 0.116 |
| operand | 30 | attention.wk | 198800 | 20535 | 14425 | 38912 | 96 | 108 | 0/32/2 0.0438/0.0437 | 0/32 | 0.979 | 1.17e-05 | 1.65e-08 | 0 | 0.118 |
| operand | 39 | attention.wk | 197259 | 13772 | 11709 | 29184 | 72 | 84 | 0/41/2 0.0101/0.00972 | 0/41 | 0.537 | 1.08e-06 | 3.21e-08 | 0 | 0.117 |
| operand | 48 | attention.wk | 197132 | 7511 | 8848 | 19456 | 48 | 60 | 0/50/7 0.0172/0.0166 | 0/50 | 0.268 | 2.11e-06 | 5.07e-08 | 0 | 0.117 |
| operand | 57 | attention.wk | 196576 | 2497 | 4206 | 9728 | 24 | 36 | 0/59/2 0.00918/0.0083 | 0/59 | 0.121 | 1.18e-06 | 9.97e-08 | 0 | 0.118 |
| operand | 64 | attention.wk | 194731 | 490 | 1085 | 2432 | 6 | 18 | 0/66/5 0.00195/0.0032 | 0/66 | 0.0938 | 3.83e-06 | 9.27e-09 | 0 | 0.117 |
| operand | 5 | attention.wo | 2618530 | 39488 | 19031 | 65664 | 162 | 174 | 0/7/1 2.29e-05/0.000409 | 0/7 | 2.45 | 4.49e-06 | 2.21e-08 | 0 | 0.133 |
| operand | 12 | attention.wo | 2624649 | 36153 | 16864 | 58368 | 144 | 156 | 0/14/6 6.49e-05/0.000186 | 0/14 | 2.29 | 4.81e-06 | 3e-07 | 0 | 0.133 |
| operand | 21 | attention.wo | 2652560 | 29509 | 15531 | 48640 | 120 | 132 | 0/23/2 0.0148/0.0138 | 0/23 | 1.9 | 5.56e-06 | 3.19e-08 | 0 | 0.133 |
| operand | 30 | attention.wo | 2674437 | 20899 | 14304 | 38912 | 96 | 108 | 0/32/1 0.00629/0.00346 | 0/32 | 1.11 | 5.21e-06 | 3.94e-08 | 0 | 0.132 |
| operand | 39 | attention.wo | 2666871 | 13750 | 11787 | 29184 | 72 | 84 | 0/41/2 0.0101/0.0101 | 0/41 | 0.357 | 2.18e-06 | 1.35e-07 | 0 | 0.133 |
| operand | 48 | attention.wo | 2647551 | 7351 | 8925 | 19456 | 48 | 60 | 0/50/6 0.000629/6.58e-05 | 0/50 | 0.22 | 3.42e-06 | 3.14e-08 | 0 | 0.133 |
| operand | 57 | attention.wo | 2617974 | 2422 | 4207 | 9728 | 24 | 36 | 0/59/3 0.00721/0.00749 | 0/59 | 0.153 | 6.76e-07 | 3.99e-08 | 0 | 0.134 |
| operand | 64 | attention.wo | 2625163 | 510 | 1096 | 2432 | 6 | 18 | 0/66/5 0.00195/0.000781 | 0/66 | 0.0881 | 1.75e-06 | 1.23e-08 | 0 | 0.135 |
| operand | 5 | attention.wq | 3351089 | 38859 | 19248 | 65664 | 162 | 174 | 0/7/1 2.29e-05/4.51e-05 | 0/7 | 1.37 | 1.98e-06 | 4.49e-08 | 0 | 0.119 |
| operand | 12 | attention.wq | 3352948 | 35903 | 16761 | 58368 | 144 | 156 | 0/14/6 6.49e-05/0.000313 | 0/14 | 1.55 | 3.82e-06 | 2.8e-08 | 0 | 0.118 |
| operand | 21 | attention.wq | 3345092 | 28786 | 15899 | 48640 | 120 | 132 | 0/23/5 0.00278/0.00507 | 0/23 | 1.35 | 5.58e-06 | 1.39e-07 | 0 | 0.118 |
| operand | 30 | attention.wq | 3362541 | 20407 | 14438 | 38912 | 96 | 108 | 0/32/1 0.00629/0.0079 | 0/32 | 0.776 | 4.99e-06 | 6.46e-08 | 0 | 0.119 |
| operand | 39 | attention.wq | 3355474 | 13534 | 11833 | 29184 | 72 | 84 | 0/41/4 0.00392/0.00137 | 0/41 | 0.634 | 2.76e-06 | 9.76e-09 | 0 | 0.119 |
| operand | 48 | attention.wq | 3360339 | 7088 | 8838 | 19456 | 48 | 60 | 0/50/3 0.0125/0.0136 | 0/50 | 0.283 | 6.2e-07 | 6.15e-09 | 0 | 0.12 |
| operand | 57 | attention.wq | 3382488 | 2459 | 4200 | 9728 | 24 | 36 | 0/59/2 0.00918/0.00886 | 0/59 | 0.132 | 1.07e-06 | 3.29e-08 | 0 | 0.12 |
| operand | 64 | attention.wq | 3342470 | 519 | 1025 | 2432 | 6 | 18 | 0/66/1 0.0317/0.032 | 0/66 | 0.0708 | 9.46e-07 | 1.7e-08 | 0 | 0.119 |
| operand | 5 | attention.wv | 205374 | 39403 | 18980 | 65691 | 162 | 174 | 0/7/1 2.29e-05/0.000612 | 0/7 | 2.01 | 2.2e-06 | 2.54e-08 | 0 | 0.117 |
| operand | 12 | attention.wv | 204320 | 35964 | 16858 | 58392 | 144 | 156 | 0/14/0 4.75e-05/4.62e-05 | 0/14 | 3.24 | 5.84e-06 | 7.42e-08 | 0 | 0.117 |
| operand | 21 | attention.wv | 207177 | 28956 | 15891 | 48660 | 120 | 132 | 0/23/0 0.000528/0.000547 | 0/23 | 3.55 | 3.03e-06 | 1.18e-08 | 0 | 0.116 |
| operand | 30 | attention.wv | 204976 | 20268 | 14446 | 38928 | 96 | 108 | 0/32/1 0.00629/0.00322 | 0/32 | 0.922 | 5.36e-06 | 4.76e-08 | 0 | 0.118 |
| operand | 39 | attention.wv | 207886 | 13489 | 11813 | 29196 | 72 | 84 | 0/41/0 0.000387/7.91e-06 | 0/41 | 0.295 | 2.86e-06 | 1.76e-08 | 0 | 0.118 |
| operand | 48 | attention.wv | 212623 | 7336 | 8960 | 19464 | 48 | 60 | 0/50/0 0.000158/0.000559 | 0/50 | 0.419 | 1.59e-06 | 7.65e-08 | 0 | 0.116 |
| operand | 57 | attention.wv | 211227 | 2367 | 4317 | 9732 | 24 | 36 | 0/59/3 0.00721/0.00787 | 0/59 | 0.146 | 6.51e-07 | 2.15e-08 | 0 | 0.116 |
| operand | 64 | attention.wv | 215831 | 586 | 1093 | 2433 | 6 | 18 | 0/66/5 0.00195/0.002 | 0/66 | 0.0713 | 1.6e-06 | 3.73e-08 | 0 | 0.117 |
| operand | 5 | experts.w1 | 659049 | 39188 | 18761 | 65691 | 168 | 174 | 0/7/1 2.29e-05/0.000107 | 0/7 | 1.68 | 3.11e-06 | 2.17e-07 | 0 | 0.0764 |
| operand | 7 | experts.w1 | 603201 | 37980 | 17978 | 63258 | 162 | 168 | 0/9/2 0.000966/0.00112 | 0/9 | 1.81 | 4.93e-06 | 1.54e-08 | 0 | 0.077 |
| operand | 9 | experts.w1 | 632244 | 37685 | 17199 | 60825 | 156 | 162 | 0/12/4 0.000408/0.000163 | 0/11 | 2.31 | 3.45e-06 | 8.71e-08 | 0 | 0.0779 |
| operand | 12 | experts.w1 | 645765 | 35644 | 17020 | 58392 | 150 | 156 | 0/14/0 4.75e-05/2.69e-06 | 0/14 | 2.08 | 9.87e-06 | 1.76e-07 | 0 | 0.0759 |
| operand | 14 | experts.w1 | 629287 | 34007 | 16212 | 55959 | 144 | 150 | 0/16/2 0.00492/0.00375 | 0/16 | 0.759 | 3.35e-06 | 2.38e-08 | 0 | 0.0785 |
| operand | 16 | experts.w1 | 637828 | 32489 | 15823 | 53526 | 138 | 144 | 0/18/1 0.0023/0.00116 | 0/18 | 1.4 | 4.21e-06 | 4.43e-08 | 0 | 0.0761 |
| operand | 18 | experts.w1 | 643075 | 31348 | 15758 | 51093 | 132 | 138 | 0/21/0 9.16e-05/1.32e-05 | 0/20 | 0.786 | 1.25e-05 | 2.42e-08 | 0 | 0.0754 |
| operand | 21 | experts.w1 | 654727 | 28706 | 15671 | 48660 | 126 | 132 | 0/23/0 0.000528/0.000438 | 0/23 | 1.47 | 6.09e-06 | 6.58e-08 | 0 | 0.0766 |
| operand | 23 | experts.w1 | 640123 | 26390 | 15362 | 46227 | 120 | 126 | 0/25/2 0.0107/0.0121 | 0/25 | 1.59 | 6.5e-06 | 5.25e-08 | 0 | 0.0774 |
| operand | 25 | experts.w1 | 648653 | 24653 | 14652 | 43794 | 114 | 120 | 0/27/2 0.000959/0.00158 | 0/27 | 2.43 | 3.12e-06 | 4.71e-08 | 0 | 0.0774 |
| operand | 27 | experts.w1 | 651684 | 22627 | 14587 | 41361 | 108 | 114 | 0/30/2 0.0225/0.0213 | 0/29 | 1.84 | 3.26e-06 | 6.12e-08 | 0 | 0.0766 |
| operand | 30 | experts.w1 | 652941 | 19073 | 14282 | 38928 | 102 | 108 | 0/32/2 0.0438/0.0486 | 0/32 | 0.882 | 3.46e-06 | 3.22e-08 | 0 | 0.0764 |
| operand | 32 | experts.w1 | 656899 | 17844 | 13642 | 36495 | 96 | 102 | 0/34/8 0.00411/0.00279 | 0/34 | 0.95 | 4.76e-06 | 2.3e-08 | 0 | 0.076 |
| operand | 34 | experts.w1 | 644554 | 15820 | 12701 | 34062 | 90 | 96 | 0/36/8 0.0123/0.012 | 0/36 | 0.505 | 4.45e-06 | 3.87e-08 | 0 | 0.078 |
| operand | 36 | experts.w1 | 661769 | 15108 | 12327 | 31629 | 84 | 90 | 0/39/2 0.00152/0.00328 | 0/38 | 0.463 | 3.66e-06 | 2.04e-08 | 0 | 0.0774 |
| operand | 39 | experts.w1 | 646256 | 12224 | 11499 | 29196 | 78 | 84 | 0/41/4 0.00392/0.007 | 0/41 | 0.399 | 1.51e-06 | 7.57e-08 | 0 | 0.0768 |
| operand | 41 | experts.w1 | 656189 | 11290 | 11038 | 26763 | 72 | 78 | 0/43/2 0.0208/0.0231 | 0/43 | 0.311 | 9.71e-07 | 3.9e-09 | 0 | 0.0762 |
| operand | 43 | experts.w1 | 652086 | 9659 | 9876 | 24330 | 66 | 72 | 0/45/1 0.000503/0.0016 | 0/45 | 0.369 | 1.07e-06 | 3e-08 | 0 | 0.0765 |
| operand | 45 | experts.w1 | 660921 | 9071 | 9547 | 21897 | 60 | 66 | 0/48/6 0.00477/0.00197 | 0/47 | 0.443 | 1.87e-06 | 7.38e-09 | 0 | 0.0759 |
| operand | 48 | experts.w1 | 661712 | 5946 | 8741 | 19464 | 54 | 60 | 0/50/2 0.00345/0.00658 | 0/50 | 0.267 | 5.09e-06 | 5.56e-08 | 0 | 0.0771 |
| operand | 50 | experts.w1 | 661626 | 5002 | 7640 | 17031 | 48 | 54 | 0/52/2 0.00836/0.0082 | 0/52 | 0.204 | 4.67e-07 | 1e-08 | 0 | 0.0764 |
| operand | 52 | experts.w1 | 661006 | 3877 | 6513 | 14598 | 42 | 48 | 0/54/1 0.00606/0.00945 | 0/54 | 0.245 | 1.07e-06 | 3.81e-08 | 0 | 0.0762 |
| operand | 54 | experts.w1 | 660232 | 3009 | 5117 | 12165 | 36 | 42 | 0/57/0 0.000154/0.00126 | 0/56 | 0.174 | 1.4e-06 | 2.01e-08 | 0 | 0.0766 |
| operand | 57 | experts.w1 | 661185 | 1781 | 3518 | 9732 | 30 | 36 | 0/59/2 0.00918/0.00927 | 0/59 | 0.105 | 2.35e-06 | 3.23e-09 | 0 | 0.0767 |
| operand | 59 | experts.w1 | 661792 | 1191 | 2591 | 7299 | 24 | 30 | 0/61/4 0.00136/0.000589 | 0/61 | 0.154 | 2.48e-06 | 3.94e-08 | 0 | 0.0768 |
| operand | 61 | experts.w1 | 661151 | 813 | 1654 | 4866 | 18 | 24 | 0/64/4 0.0216/0.0244 | 0/63 | 0.0872 | 9.57e-07 | 1.87e-08 | 0 | 0.0769 |
| operand | 64 | experts.w1 | 659756 | 304 | 813 | 2433 | 12 | 18 | 0/66/1 0.0317/0.0326 | 0/66 | 0.0592 | 1.58e-07 | 2.28e-09 | 0 | 0.0772 |
| operand | 66 | experts.w1 | 657660 | 0 | 0 | 0 | 6 | 12 | — | 0/68 | 0.0394 | 2.51e-07 | 1.56e-09 | 0 | 0.0774 |
| operand | 5 | experts.w2 | 605392 | 38582 | 18427 | 65691 | 168 | 174 | 0/7/1 2.29e-05/0.000207 | 0/7 | 2.64 | 6.93e-06 | 1.35e-07 | 0 | 0.827 |
| operand | 7 | experts.w2 | 584410 | 37643 | 18006 | 63258 | 162 | 168 | 0/9/14 0.0233/0.0227 | 0/9 | 1.66 | 4.55e-06 | 1.15e-08 | 0 | 0.826 |
| operand | 9 | experts.w2 | 563957 | 37005 | 17040 | 60825 | 156 | 162 | 0/12/2 0.00146/0.00152 | 0/11 | 1.38 | 3.25e-06 | 2.93e-08 | 0 | 0.823 |
| operand | 12 | experts.w2 | 581128 | 35043 | 16511 | 58392 | 150 | 156 | 0/14/0 4.75e-05/7.77e-05 | 0/14 | 1.85 | 3.91e-06 | 4.67e-08 | 0 | 0.824 |
| operand | 14 | experts.w2 | 563355 | 32915 | 16296 | 55959 | 144 | 150 | 0/16/2 0.00492/0.00418 | 0/16 | 1.32 | 6.14e-06 | 2.59e-08 | 0 | 0.82 |
| operand | 16 | experts.w2 | 583686 | 31832 | 15884 | 53526 | 138 | 144 | 0/18/6 0.000202/0.00102 | 0/18 | 0.685 | 4.7e-06 | 3.84e-08 | 0 | 0.819 |
| operand | 18 | experts.w2 | 575859 | 30438 | 15678 | 51093 | 132 | 138 | 0/21/2 0.00491/0.00482 | 0/20 | 1.63 | 2e-06 | 2.23e-08 | 0 | 0.819 |
| operand | 21 | experts.w2 | 595705 | 27030 | 15873 | 48660 | 126 | 132 | 0/23/0 0.000528/0.000537 | 0/23 | 1.42 | 3.11e-06 | 2.67e-08 | 0 | 0.818 |
| operand | 23 | experts.w2 | 562468 | 25320 | 15394 | 46227 | 120 | 126 | 0/25/2 0.0107/0.00944 | 0/25 | 1.53 | 4.14e-06 | 4.29e-08 | 0 | 0.815 |
| operand | 25 | experts.w2 | 571132 | 23150 | 14957 | 43794 | 114 | 120 | 0/27/1 1.97e-06/4.29e-05 | 0/27 | 1 | 3.07e-06 | 6.17e-08 | 0 | 0.816 |
| operand | 27 | experts.w2 | 592349 | 21281 | 14915 | 41361 | 108 | 114 | 0/30/4 0.00873/0.00828 | 0/29 | 0.649 | 9.9e-07 | 2.17e-08 | 0 | 0.817 |
| operand | 30 | experts.w2 | 596740 | 18009 | 14261 | 38928 | 102 | 108 | 0/32/4 0.0287/0.0301 | 0/32 | 1.33 | 2.09e-06 | 2.19e-08 | 0 | 0.826 |
| operand | 32 | experts.w2 | 609715 | 16896 | 13327 | 36495 | 96 | 102 | 0/34/3 0.000307/0.00151 | 0/34 | 0.749 | 2.08e-06 | 3.14e-08 | 0 | 0.819 |
| operand | 34 | experts.w2 | 576353 | 15408 | 12441 | 34062 | 90 | 96 | 0/36/8 0.0123/0.012 | 0/36 | 0.782 | 9.39e-07 | 6.97e-09 | 0 | 0.817 |
| operand | 36 | experts.w2 | 623750 | 14459 | 12242 | 31629 | 84 | 90 | 0/39/9 0.0292/0.0288 | 0/38 | 0.852 | 3.8e-06 | 2.93e-08 | 0 | 1.01 |
| operand | 39 | experts.w2 | 575626 | 11378 | 11323 | 29196 | 78 | 84 | 0/41/4 0.00392/0.00718 | 0/41 | 0.544 | 1.75e-06 | 2.26e-08 | 0 | 0.816 |
| operand | 41 | experts.w2 | 608931 | 10403 | 10779 | 26763 | 72 | 78 | 0/43/3 0.00959/0.0119 | 0/43 | 0.356 | 1.2e-06 | 7.47e-09 | 0 | 0.82 |
| operand | 43 | experts.w2 | 598268 | 9183 | 9757 | 24330 | 66 | 72 | 0/45/14 0.00324/0.00467 | 0/45 | 0.224 | 2.32e-06 | 1.73e-08 | 0 | 0.816 |
| operand | 45 | experts.w2 | 623672 | 8382 | 9297 | 21897 | 60 | 66 | 0/48/5 0.000504/0.00081 | 0/47 | 0.392 | 2.51e-06 | 6.34e-08 | 0 | 0.818 |
| operand | 48 | experts.w2 | 625197 | 5464 | 8110 | 19464 | 54 | 60 | 0/50/0 0.000158/4.69e-05 | 0/50 | 0.174 | 1.62e-06 | 3.8e-08 | 0 | 0.818 |
| operand | 50 | experts.w2 | 629981 | 4520 | 7140 | 17031 | 48 | 54 | 0/52/13 0.0084/0.00793 | 0/52 | 0.313 | 1.66e-06 | 7.36e-09 | 0 | 0.819 |
| operand | 52 | experts.w2 | 626223 | 3393 | 5996 | 14598 | 42 | 48 | 0/54/1 0.00606/0.0033 | 0/54 | 0.265 | 2.97e-06 | 8.42e-08 | 0 | 0.818 |
| operand | 54 | experts.w2 | 624206 | 2743 | 4827 | 12165 | 36 | 42 | 0/57/5 0.00732/0.00429 | 0/56 | 0.167 | 1.36e-06 | 4.42e-08 | 0 | 0.897 |
| operand | 57 | experts.w2 | 629598 | 1594 | 3173 | 9732 | 30 | 36 | 0/59/2 0.00918/0.00956 | 0/59 | 0.15 | 7.92e-07 | 1e-08 | 0 | 0.818 |
| operand | 59 | experts.w2 | 633803 | 1120 | 2276 | 7299 | 24 | 30 | 0/61/7 0.000809/0.000828 | 0/61 | 0.103 | 2.62e-06 | 9.95e-09 | 0 | 0.818 |
| operand | 61 | experts.w2 | 630346 | 712 | 1551 | 4866 | 18 | 24 | 0/64/26 0.012/0.0117 | 0/63 | 0.0931 | 4.71e-07 | 9.63e-09 | 0 | 0.817 |
| operand | 64 | experts.w2 | 619862 | 159 | 468 | 2433 | 12 | 18 | 0/66/1 0.0317/0.0318 | 0/66 | 0.0533 | 3.8e-07 | 8.55e-10 | 0 | 0.818 |
| operand | 66 | experts.w2 | 622994 | 0 | 0 | 0 | 6 | 12 | — | 0/68 | 0.0399 | 1.93e-07 | 6.8e-09 | 0 | 0.818 |
| operand | 1 | ffn.ffn.w1 | 10135426 | 41042 | 20110 | 68124 | 168 | 186 | 0/5/0 2.42e-05/3.56e-05 | 0/2 | 1.89 | 3.33e-06 | 1.49e-08 | 0 | 0.118 |
| operand | 3 | ffn.ffn.w1 | 9916983 | 40344 | 20373 | 68124 | 168 | 180 | 0/5/0 2.42e-05/6.73e-05 | 0/4 | 1.69 | 6.55e-06 | 9.58e-08 | 0 | 0.118 |
| operand | 69 | ffn.ffn.w1 | 9699506 | 0 | 0 | 0 | 0 | 6 | — | 0/70 | 0.0392 | 6.28e-07 | 3.05e-08 | 0 | 0.119 |
| operand | 71 | ffn.ffn.w1 | 9672926 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 1.44e-07 | 8.59e-10 | 0 | 0.118 |
| operand | 1 | ffn.ffn.w2 | 2497614 | 40689 | 20372 | 68124 | 168 | 186 | 0/5/1 0.00168/0.00175 | 0/2 | 1.53 | 5.25e-06 | 2.43e-08 | 0 | 0.296 |
| operand | 3 | ffn.ffn.w2 | 2496393 | 40476 | 19799 | 68124 | 168 | 180 | 0/5/0 2.42e-05/2.38e-05 | 0/4 | 3.04 | 7.33e-06 | 1.65e-07 | 0 | 0.295 |
| operand | 69 | ffn.ffn.w2 | 2520770 | 0 | 0 | 0 | 0 | 6 | — | 0/70 | 0.0347 | 8.72e-08 | 2.92e-08 | 0 | 0.295 |
| operand | 71 | ffn.ffn.w2 | 2522825 | 0 | 0 | 0 | 0 | 0 | — | — | 0 | 3.87e-08 | 2.13e-10 | 0 | 0.297 |
| operand | 5 | shared_experts.w1 | 3371058 | 38753 | 18517 | 65691 | 162 | 174 | 0/7/14 0.00184/0.00175 | 0/7 | 2.54 | 8.79e-06 | 3.75e-08 | 0 | 0.119 |
| operand | 7 | shared_experts.w1 | 3354888 | 39019 | 17575 | 63258 | 156 | 168 | 0/9/3 0.00855/0.00874 | 0/9 | 1.59 | 5.72e-06 | 4.11e-08 | 0 | 0.119 |
| operand | 9 | shared_experts.w1 | 3372003 | 37272 | 17221 | 60825 | 150 | 162 | 0/12/3 0.000121/7.07e-05 | 0/11 | 2.57 | 8.95e-06 | 1.05e-08 | 0 | 0.12 |
| operand | 12 | shared_experts.w1 | 3375586 | 34942 | 17081 | 58392 | 144 | 156 | 0/14/0 4.75e-05/5.84e-05 | 0/14 | 1.15 | 1.04e-05 | 1.63e-07 | 0 | 0.117 |
| operand | 14 | shared_experts.w1 | 3350232 | 34274 | 16336 | 55959 | 138 | 150 | 0/16/5 0.00047/0.00053 | 0/16 | 2.46 | 3.53e-06 | 2.57e-08 | 0 | 0.12 |
| operand | 16 | shared_experts.w1 | 3367686 | 32610 | 15790 | 53526 | 132 | 144 | 0/18/3 0.00743/0.00791 | 0/18 | 2.05 | 2.32e-06 | 1.11e-07 | 0 | 0.118 |
| operand | 18 | shared_experts.w1 | 3338395 | 31259 | 15663 | 51093 | 126 | 138 | 0/21/7 0.00162/0.000132 | 0/20 | 1.71 | 4.35e-06 | 4.82e-08 | 0 | 0.118 |
| operand | 21 | shared_experts.w1 | 3353963 | 27954 | 15865 | 48660 | 120 | 132 | 0/23/0 0.000528/0.000645 | 0/23 | 1.62 | 4.05e-06 | 3.1e-08 | 0 | 0.119 |
| operand | 23 | shared_experts.w1 | 3359805 | 26228 | 15464 | 46227 | 114 | 126 | 0/25/1 0.00972/0.00545 | 0/25 | 0.931 | 3.41e-06 | 1.1e-08 | 0 | 0.118 |
| operand | 25 | shared_experts.w1 | 3353298 | 24156 | 15214 | 43794 | 108 | 120 | 0/27/0 0.000279/0.00046 | 0/27 | 1.68 | 6.44e-06 | 3.1e-08 | 0 | 0.118 |
| operand | 27 | shared_experts.w1 | 3337616 | 22323 | 14758 | 41361 | 102 | 114 | 0/30/0 0.000685/0.000602 | 0/29 | 1.17 | 5.12e-06 | 1.54e-07 | 0 | 0.119 |
| operand | 30 | shared_experts.w1 | 3360177 | 19234 | 14494 | 38928 | 96 | 108 | 0/32/1 0.00629/0.00853 | 0/32 | 0.933 | 6.19e-06 | 3.71e-08 | 0 | 0.121 |
| operand | 32 | shared_experts.w1 | 3348437 | 17248 | 13876 | 36495 | 90 | 102 | 0/34/2 0.00459/0.0073 | 0/34 | 0.974 | 1.38e-06 | 6.22e-09 | 0 | 0.119 |
| operand | 34 | shared_experts.w1 | 3362681 | 16535 | 12840 | 34062 | 84 | 96 | 0/36/15 0.0106/0.00924 | 0/36 | 0.744 | 3.17e-06 | 4.9e-08 | 0 | 0.118 |
| operand | 36 | shared_experts.w1 | 3305880 | 15024 | 12284 | 31629 | 78 | 90 | 0/39/1 0.00556/0.00547 | 0/38 | 0.78 | 2.29e-06 | 1.88e-08 | 0 | 0.118 |
| operand | 39 | shared_experts.w1 | 3365761 | 12575 | 11809 | 29196 | 72 | 84 | 0/41/0 0.000387/1.71e-05 | 0/41 | 0.489 | 3.97e-06 | 3.48e-09 | 0 | 0.119 |
| operand | 41 | shared_experts.w1 | 3370453 | 10912 | 10821 | 26763 | 66 | 78 | 0/43/0 0.000772/0.000333 | 0/43 | 0.453 | 2.15e-06 | 2.86e-08 | 0 | 0.119 |
| operand | 43 | shared_experts.w1 | 3345298 | 10136 | 10068 | 24330 | 60 | 72 | 0/45/7 0.028/0.0278 | 0/45 | 0.216 | 1.43e-06 | 2.17e-08 | 0 | 0.117 |
| operand | 45 | shared_experts.w1 | 3242138 | 8872 | 9558 | 21897 | 54 | 66 | 0/48/1 0.0059/0.0063 | 0/47 | 0.26 | 1.45e-06 | 7.97e-08 | 0 | 0.119 |
| operand | 48 | shared_experts.w1 | 3345733 | 6198 | 8747 | 19464 | 48 | 60 | 0/50/3 0.0125/0.0117 | 0/50 | 0.282 | 2.13e-06 | 2.76e-09 | 0 | 0.118 |
| operand | 50 | shared_experts.w1 | 3359146 | 4845 | 7446 | 17031 | 42 | 54 | 0/52/9 0.0233/0.0261 | 0/52 | 0.271 | 1.75e-06 | 2.45e-08 | 0 | 0.118 |
| operand | 52 | shared_experts.w1 | 3342375 | 3993 | 6553 | 14598 | 36 | 48 | 0/54/4 0.000433/0.000828 | 0/54 | 0.356 | 6.74e-07 | 1.7e-08 | 0 | 0.119 |
| operand | 54 | shared_experts.w1 | 3346846 | 3097 | 5300 | 12165 | 30 | 42 | 0/57/0 0.000154/0.00117 | 0/56 | 0.172 | 1.45e-06 | 1.25e-08 | 0 | 0.117 |
| operand | 57 | shared_experts.w1 | 3320883 | 2137 | 3906 | 9732 | 24 | 36 | 0/59/0 0.00836/0.0104 | 0/59 | 0.116 | 1.03e-06 | 7.82e-09 | 0 | 0.119 |
| operand | 59 | shared_experts.w1 | 3355800 | 1451 | 2881 | 7299 | 18 | 30 | 0/61/2 0.0403/0.0304 | 0/61 | 0.165 | 7.21e-07 | 5.34e-09 | 0 | 0.12 |
| operand | 61 | shared_experts.w1 | 3361191 | 940 | 1842 | 4866 | 12 | 24 | 0/64/9 0.000664/0.00202 | 0/63 | 0.0974 | 4.58e-07 | 1.04e-08 | 0 | 0.119 |
| operand | 64 | shared_experts.w1 | 3300660 | 450 | 959 | 2433 | 6 | 18 | 0/66/10 0.00175/0.000927 | 0/66 | 0.0991 | 7.08e-07 | 3.86e-08 | 0 | 0.117 |
| operand | 66 | shared_experts.w1 | 3273748 | 0 | 0 | 0 | 0 | 12 | — | 0/68 | 0.0563 | 4.92e-07 | 5.53e-09 | 0 | 0.117 |
| operand | 5 | shared_experts.w2 | 2561827 | 38633 | 18437 | 65691 | 162 | 174 | 0/7/1 2.29e-05/0.00025 | 0/7 | 1.43 | 3.16e-06 | 1.82e-08 | 0 | 0.147 |
| operand | 7 | shared_experts.w2 | 2555528 | 38185 | 17828 | 63258 | 156 | 168 | 0/9/3 0.00855/0.00927 | 0/9 | 1.64 | 3.98e-06 | 8.29e-08 | 0 | 0.148 |
| operand | 9 | shared_experts.w2 | 2565128 | 36988 | 17378 | 60825 | 150 | 162 | 0/12/5 0.000182/0.000364 | 0/11 | 1.47 | 2.36e-06 | 1.29e-07 | 0 | 0.147 |
| operand | 12 | shared_experts.w2 | 2569230 | 35045 | 16771 | 58392 | 144 | 156 | 0/14/0 4.75e-05/4.58e-05 | 0/14 | 1.98 | 4.76e-06 | 1.53e-07 | 0 | 0.147 |
| operand | 14 | shared_experts.w2 | 2565538 | 33567 | 16688 | 55959 | 138 | 150 | 0/16/5 0.00047/0.000607 | 0/16 | 1.17 | 5.36e-06 | 1.82e-07 | 0 | 0.149 |
| operand | 16 | shared_experts.w2 | 2573350 | 32425 | 15798 | 53526 | 132 | 144 | 0/18/6 0.000202/0.00098 | 0/18 | 1.1 | 7.88e-06 | 1.35e-07 | 0 | 0.147 |
| operand | 18 | shared_experts.w2 | 2583295 | 31250 | 15650 | 51093 | 126 | 138 | 0/21/6 0.000208/5.68e-05 | 0/20 | 1.95 | 5.97e-06 | 4.26e-08 | 0 | 0.146 |
| operand | 21 | shared_experts.w2 | 2589451 | 27658 | 15831 | 48660 | 120 | 132 | 0/23/0 0.000528/4.71e-05 | 0/23 | 1.49 | 2.31e-06 | 2.2e-07 | 0 | 0.147 |
| operand | 23 | shared_experts.w2 | 2587637 | 25889 | 15406 | 46227 | 114 | 126 | 0/25/1 0.00972/0.00564 | 0/25 | 1.2 | 6.8e-06 | 5.66e-08 | 0 | 0.147 |
| operand | 25 | shared_experts.w2 | 2606954 | 23830 | 15282 | 43794 | 108 | 120 | 0/27/0 0.000279/0.000117 | 0/27 | 1.58 | 3.02e-06 | 6.96e-08 | 0 | 0.148 |
| operand | 27 | shared_experts.w2 | 2615607 | 22277 | 14567 | 41361 | 102 | 114 | 0/30/4 0.00873/0.00823 | 0/29 | 0.998 | 5.3e-06 | 1.8e-07 | 0 | 0.146 |
| operand | 30 | shared_experts.w2 | 2612715 | 18585 | 14637 | 38928 | 96 | 108 | 0/32/0 0.00221/0.000931 | 0/32 | 0.81 | 5.54e-06 | 7.3e-08 | 0 | 0.146 |
| operand | 32 | shared_experts.w2 | 2619561 | 17213 | 13523 | 36495 | 90 | 102 | 0/34/2 0.00459/0.00821 | 0/34 | 0.658 | 3.93e-06 | 7.88e-08 | 0 | 0.147 |
| operand | 34 | shared_experts.w2 | 2611177 | 16089 | 12859 | 34062 | 84 | 96 | 0/36/3 0.00661/0.0083 | 0/36 | 0.726 | 2.03e-06 | 7.45e-08 | 0 | 0.146 |
| operand | 36 | shared_experts.w2 | 2616115 | 15005 | 12082 | 31629 | 78 | 90 | 0/39/1 0.00556/0.00526 | 0/38 | 0.948 | 1.37e-06 | 5.29e-09 | 0 | 0.147 |
| operand | 39 | shared_experts.w2 | 2619155 | 12397 | 11736 | 29196 | 72 | 84 | 0/41/0 0.000387/0.000314 | 0/41 | 0.387 | 3.84e-06 | 4.85e-08 | 0 | 0.147 |
| operand | 41 | shared_experts.w2 | 2615944 | 10681 | 10815 | 26763 | 66 | 78 | 0/43/12 0.0328/0.0319 | 0/43 | 0.652 | 2.91e-06 | 2.03e-08 | 0 | 0.148 |
| operand | 43 | shared_experts.w2 | 2602288 | 9967 | 10053 | 24330 | 60 | 72 | 0/45/0 0.00582/0.00439 | 0/45 | 0.322 | 2.64e-06 | 4.12e-08 | 0 | 0.145 |
| operand | 45 | shared_experts.w2 | 2600884 | 8724 | 9472 | 21897 | 54 | 66 | 0/48/5 0.000504/7.93e-05 | 0/47 | 0.262 | 3.17e-06 | 2.24e-08 | 0 | 0.145 |
| operand | 48 | shared_experts.w2 | 2618291 | 5892 | 8714 | 19464 | 48 | 60 | 0/50/4 0.000139/6.58e-05 | 0/50 | 0.227 | 3.59e-07 | 6.92e-08 | 0 | 0.146 |
| operand | 50 | shared_experts.w2 | 2613550 | 4771 | 7330 | 17031 | 42 | 54 | 0/52/10 0.00094/0.0013 | 0/52 | 0.152 | 4.24e-06 | 4.93e-09 | 0 | 0.145 |
| operand | 52 | shared_experts.w2 | 2612448 | 3808 | 6484 | 14598 | 36 | 48 | 0/54/4 0.000433/0.00113 | 0/54 | 0.2 | 1.23e-06 | 8.1e-09 | 0 | 0.145 |
| operand | 54 | shared_experts.w2 | 2622890 | 2959 | 5219 | 12165 | 30 | 42 | 0/57/0 0.000154/0.00121 | 0/56 | 0.123 | 1.5e-06 | 6.23e-08 | 0 | 0.148 |
| operand | 57 | shared_experts.w2 | 2622132 | 2089 | 3817 | 9732 | 24 | 36 | 0/59/0 0.00836/0.0111 | 0/59 | 0.132 | 1.17e-06 | 5.83e-08 | 0 | 0.147 |
| operand | 59 | shared_experts.w2 | 2616810 | 1397 | 2762 | 7299 | 18 | 30 | 0/61/5 0.00385/0.00392 | 0/61 | 0.144 | 1.44e-06 | 4.11e-08 | 0 | 0.147 |
| operand | 61 | shared_experts.w2 | 2604198 | 933 | 1713 | 4866 | 12 | 24 | 0/64/4 0.0216/0.0234 | 0/63 | 0.155 | 5.88e-07 | 3.93e-09 | 0 | 0.145 |
| operand | 64 | shared_experts.w2 | 2606296 | 355 | 899 | 2433 | 6 | 18 | 0/66/1 0.0317/0.0302 | 0/66 | 0.0599 | 3.88e-07 | 9.24e-09 | 0 | 0.146 |
| operand | 66 | shared_experts.w2 | 2592923 | 0 | 0 | 0 | 0 | 12 | — | 0/68 | 0.0605 | 1.78e-07 | 2.55e-09 | 0 | 0.146 |

</details>
