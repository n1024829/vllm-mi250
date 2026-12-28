# Which Mini experiments deserve another run? · 28 December 2026

Scope is TP1 with unchanged publisher weights and BF16 KV. I checked the
first-parent log and closed PR metadata against e317681. The
[archive](https://github.com/n1024829/vllm-mi250/tree/9aefc3d0e7c9b8ec497bd8c2406138d0fb639452)
is the peeled pre-migration tag. The December 16–19 notes reached main
through the migration (5687367). That preserves results, without guaranteeing
their diagnostic wheels or launchers survived. The exact device wheels and
per-case operands for the early KQ runs are unavailable here.

## Evidence and disposition

Rank is order of investigation. A retry needs a new distinguishing observation.
C1, C2 and C4 mean one, two and four concurrent requests. Every time or rate
below is historical. Benefit ranges in the last column are conditional estimates.

| Rank and decision | Workload, control, result and lineage | New question, cheapest test, stop and fallback |
| --- | --- | --- |
| 1. Retry KQ16 arithmetic offline. Hold KQ32 for comparison | [256K full reader](2026-12-19-mini-readers.md), [original builder](https://github.com/n1024829/vllm-mi250/blob/9aefc3d0e7c9b8ec497bd8c2406138d0fb639452/scripts/mini_reader.py). Both transposes changed results and failed exact parity. Control C1/C4 21.10/79.39 ms versus KQ16 12.93/50.05 on different outputs. KQ32 aligned VGPR 150 versus 128, no valid gain. Diagnostics absent from current dispatch. | #140 must first isolate the first score delta with identical pages, tails, bias, merge and both head slices. Hold on unexplained drift, bad masks, lost state or spills. Only an explained FP32 tree change may enter a separately declared performance trial. Rebuild the original BF16 reader on rollback. A 10–30% reader saving would mean about 3–10% C1 or 5–17% C4 decode under fixed work. |
| 2. Retry only the prefill boundary | [Profiling](2026-12-23-mini-profiling.md), f89ea0e, 12189. #22 closed unmerged, superseded by [#37](https://github.com/n1024829/vllm-mi250/pull/37), bf020b8. 512 vs 1024 budget. At 513, dropping a one-row tail saved 23.36/23.32 ms median server prefill, negligible at 511/512. No graph launches in these traces. [Other tuning](2026-12-19-mini-chunks.md) regressed at 256/768. | Test the single-chunk boundary on a graph-enabled 4K mix with competing decode. Expect 0–34 ms prefill savings locally around 511–769 only. Stop on short-prompt regression or lost overlap. Restore 512. The [long scheduler](2026-12-19-probabilistic-dspark-serving.md) already allowed 4096 solo and capped two at 64 each. No extrapolation to a 256K cold fill. |
| 3. Retry verification accounting offline | [Policy](2026-12-16-dspark-policy.md) and [1,008 requests](2026-12-19-mi210-results.md). Four slower solo than seven. Switching 7/4 at C4 gave +7.3% then −15.0% aggregate and worse latency both ways. [Width controls](../../src/vllm_cdna2/models/inkling2_mini/mini_width.py) survived migration. | #141 must charge the full draft and physical verification rows per emitted token on disjoint prefixes. Stop if graph padding cancels savings, order flips, or latency rises. Restore seven, discard speculative suffix and recapture. Device benefit unknown. |
| 4. Hold additional packing and fusion | [Packed W13/W2](2026-12-16-mi210-results.md) beat fresh DSpark by 23.11/28.45% C1/C2. Extra BF16 tuning reached 80.45 C1, C2 missed the queue deadline and never ran. [Packed W13 epilogue](2026-12-19-mi210-results.md) reached 83.60–83.85 C1 with a first-token cost. [Fusion A](2026-12-23-mini-fusion.md) is activation plus W2 preparation, 2819e0d, 12027, [#24](https://github.com/n1024829/vllm-mi250/pull/24) ea5d204. C1 63.32→66.38 and 63.24→66.25. Short [12000](2026-12-22-mini-untuned-resolution.md) went backwards. | Preserve the existing opt-in. Only test a new eliminated intermediate if a matched row/route replay shows remaining traffic, with identical verifier work and activation casts. Reject timeouts, TTFT loss or either order losing. Revert the new epilogue, clear fusion flags and rebuild graphs. Increment beyond A unknown. The old packing gain is already in its own control. |
| 5. Hold page sharing, launch reduction and wider projections | [Reader trace](2026-12-19-mini-readers.md). C4 16 expected full launches vs C1 eight, two head slices to bound scratch. 10.89 ms merges, 19.07 ms packed experts, 0.60 ms fills out of 162.79 ms summed kernels. Grouped reads 16,388→4,100 logical tiles per KV head in the interpreter. No HBM counters. [q8local](2026-12-19-probabilistic-dspark-serving.md) passed six cases and won 12/12 pairs per width at C1/C2. Its [decision helper](../../tests/helpers/mini_reader_gate.py) and CPU tests survive. The device script scripts/mini_reader_gate.py did not survive migration. Without it, the helper falls back to original after a probe error. | Profile interval unions and actual transactions first, separating common pages from private tails. Test adjacency only for high measured misses, wide W13/W2 only for verified 24/32-row expert cost. Reject stale pages, extra private reads or no paired gain. Clear skipping alone saves at most 0.37% of summed time even if free. Retain fills, masks, original head split and projections. |
| 6. Hold probabilistic drafting | [Sampler](2026-12-23-mini-sampler.md) 9b92d7d, 12019, [#23](https://github.com/n1024829/vllm-mi250/pull/23) 2f3cb98. Recovery passed but natural C4 first-token ratio 1.063 and fixed C4 1.061 in order zero breached 1.05. The higher rates and different seeds across orders cannot waive this. | Only reopen with evidence of avoidable sampling traffic or launch latency, same target temperature and actual proposal distributions. Require both orders <=1.05, no completion loss and correct seeded rejection. Increment unknown. Restore greedy drafting for this comparison. Keep existing history-specific settings. |
| 7. Retire width-16 tiled expert bank | [Unmerged branch report](https://github.com/n1024829/vllm-mi250/blob/3482013c2560e906ac338eec25fa7fd0a76aa04e/docs/research/2026-12-22-mini-adaptive.md), ff86773 plus driver 0479c50, 11857 on a **MI250-family** die. 112 exact comparisons, 0.50–0.75× row-major at width 16. Width 32 mostly near parity except MXFP8 W13 at 1.27×/1.26× for 4096 rows. Only the [retirement decision](2026-12-27-roadmap-archive.md) is on main. | A real slowdown on the tested die, unrelated to KQ16. No MI210 estimate. Only reconsider a new coalesced mapping after spill-free builds and a both-order component win at actual routed rows including unpack. Discard tiled buffers, retain original loader. |
| 8. Retire old split and singleton geometry. Exclude INT8 KV | [Drift fix](2026-12-22-mini-untuned-resolution.md), 439c22d, 11920 and integrated a0f1097, 12000, [#8](https://github.com/n1024829/vllm-mi250/pull/8) a6161d9. Split-local maximum prior to BF16 rounding changed decision 2, different query height fed layer 5 history by decision 6. [INT8 KV](2026-12-19-mini-kv.md) changes precision. | Keep fixed 128-row unsplit untuned target and original default. A new isolated FP32-only change needs a new comparison. No retry of changed cache precision in this scope. No assignable gain. |

## Conditions for a device comparison

[History controls](2026-12-23-mini-histories.md), 8663815, jobs 12025/12026,
[#25](https://github.com/n1024829/vllm-mi250/pull/25) fb6f82d are the matched
starting point. [#45](https://github.com/n1024829/vllm-mi250/pull/45) was parked,
not merged. Keep the sustained C2 last turn (24.13 each) separate from
shorter turns, shared C1 (65.39/65.68), shared C4 (18.57/17.00) and cold
first token (about 467–480 s). The older reader trace sampled one step.
The conditional estimate above uses 1/(1−fr)−1 for time share f and saving r,
with f=0.296 or 0.488. No confidence interval follows. Head reuse, reader
speed, verification rows and launch savings overlap. Never add their gains.

Once [#137](https://github.com/n1024829/vllm-mi250/issues/137) lands,
apply its reviewed controls
and [ADR 0002](../decisions/0002-numerical-qualification.md) before advancing.
For 1/5/8 inspect split, tile, lag and stale-owner controls, through warm
turns and edits. For 2 require chunk and first-decode replay plus cancellation.
For 4/7 require decoded codes, scales, casts, tied routes and combination.
For 3/6 compare greedy IDs, natural stops, rejection correction, refill and
seeded distributions against the fixed target. In every case preserve the
strict gap below 0.02 nat and exact reference checks. Stop for any broken
invariant. Synthetic success alone is inconclusive. A performance comparison
needs new disjoint real calibration and held-out KL, overlap, tails, paired
perplexity, high-margin flips, retrieval and answer grades. All new timing,
HBM and graph hypotheses require MI210 and two clean counterbalanced passes.
This audit changes no executable files. Revert only this note.
