# Selective repair at the two Nano prefill tails

31 December 2026 UTC · [#402](https://github.com/n1024829/vllm-mi250/issues/402) · one MI210

## Comparison and stopping rule

The [post-convolution profile](https://github.com/n1024829/vllm-mi250/blob/dc68bec/docs/research/2026-12-31-nano-conv-profile.md) measured 0.850 s of ordered expert work in 12.400 s TTFT on boundary-4088 and 0.650 s in 12.232 s on natural-3968. Eliminating the entire tail component could save at most about 6.9% and 5.3% respectively before overhead. The seven full chunks, convolution, attention and decode would stay fixed at job 13216 settings on `e47ab35`. No repetition of that profile or the [512-row study](2026-12-28-nano-grouped-experts.md).

The [registered screen](https://github.com/n1024829/vllm-mi250/issues/402#issuecomment-8261378101) requires no missed corrections before opening fresh data or measuring timing. A survivor would need a separate exposed #105 comparison, two clean passes with at least 1% median TTFT reduction in both orders, lower elapsed, at most 2% decode regression and no reserved memory increase. Test 504 first, then 384 independently.

## Reproduction

Use the [stress script](../../scripts/nano_tail_stress.py) from a clean checkout and installed wheel on one allocated MI210. Run `python -m scripts.nano_tail_stress` with one worker, TP1 shapes, no MTP and no checkpoint. Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. The [repair kernels](../../scripts/nano_grouped_repair.py) are unchanged from `6213a64`. The ordered projector and repair source match `e47ab35`.

Use ten distinct slots per token with one owner changed on the last row. Eleven active experts have identical synthetic MXFP4 banks. Verify vLLM alignment with 32-row tiles, owner IDs, permutation and padding (112 and 32 slots respectively). Check W1 and W2 on identical operands independently. Each uses actual N and K, the ordered stream with 16 columns, a two-wave MFMA estimate, one-wave stable compaction and eight-column packed repair. Disable FP fusion. Compare every live BF16 word, mask, sorted offset, unmarked write, output guard and restored ordered result. These are isolated projection tests. Neither sampled routes nor model answer frequencies can be inferred from repeated synthetic columns.

- Job 13224 at `a468b76`, wheel SHA-256 `b3d2596af287a728ead8ea3898b7c21c5c50a7bfce0992e683837a1e566a1832`. Adding half-ULP terms to lane zero between +1 and −1 gave **zero pre-repair differences** on both widths. The filter flagged 9,676,800 and 7,372,800 words respectively. This checks execution and restoration but cannot measure missed repairs.
- Job 13235 at `703e5a888f7d6ca787bfeff431c17c3586370985`, wheel SHA-256 `cfba41d7029c68e007ee9c92035e2c4fdfb4778b192b80b7c52d34fabe324dc1`. Move the small products into lane one. In column zero the ordered sum keeps (K − 160)/4 contributions of 2⁻²⁴ separate from +1 and −1. Offset the final 2⁻⁶ + 2⁻¹⁴ midpoint by −2⁻¹⁷ in lane zero. The separate increments exceed that offset at both K values. All activations are nonnegative and survive MX preparation exactly. The CPU tests independently check this construction and the earlier control.

## Result

**Reject both width extensions.** The split-lane probe found the following BF16 differences. Every one escaped. The estimates and the ordered values in the disputed columns were 0.015625 and 0.0157470703125 respectively.

| Rows | Projection | Live words | Before repair | Flagged | Missed | After repair |
|---:|---|---:|---:|---:|---:|---:|
| 504 | W1 | 20,643,840 | 2,580,480 | 0 | 2,580,480 | 2,580,480 |
| 504 | W2 | 3,870,720 | 1,451,520 | 0 | 1,451,520 | 1,451,520 |
| 384 | W1 | 15,728,640 | 1,966,080 | 0 | 1,966,080 | 1,966,080 |
| 384 | W2 | 2,949,120 | 1,105,920 | 0 | 1,105,920 | 1,105,920 |

The difference occurs at column 0 modulo eight for W1 and columns 0, 3 and 6 for W2. For column 0 the estimated result is about 2⁻¹⁷ below the BF16 boundary before conversion if the increments are lost. With absolute mass near two the mass terms in the empirical radii are only about 2⁻¹⁹ and 2⁻¹⁸. The measured flags show that both endpoints rounded together. Compaction cannot recover an absent flag. Widening a radius to fit this example would give no general guarantee.

The layout, compaction, guard and repeated ordered checks passed. Peak allocated bytes for the isolated harness were 706,004,480 at 504 and 539,682,816 at 384 in job 13235. Job 13224 used 550,127,104 and 420,669,440. These include audit buffers and depend on mask occupancy. They are not model memory deltas.

Stop before integration. No fresh draw was opened. There is no model result for gains, recurrent state, logits, stops or answers, and no new TTFT, elapsed, decode or capacity claim. This result leaves the historical 512 observations and earlier diagnostic 504 timing intact. The same empirical rule cannot be assumed exact at any width. Keep both ordered tails. Rollback in each probe relaunched the ordered stream into fresh output and checked every word. No dispatch override was installed. A future exact trial would need a defensible rounding bound or ordered fallback, with fresh qualification including all routing, packing, repair and synchronization costs.
