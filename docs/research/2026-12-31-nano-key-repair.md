# GDP key repair after ordered QKV and convolution

31 December 2026 UTC · [#403](https://github.com/n1024829/vllm-mi250/issues/403) · diagnostic

## Baseline and question

The [retained 4K graph](https://github.com/n1024829/vllm-mi250/blob/dc68bec/docs/research/2026-12-31-nano-conv-profile.md) in MI210 job 13216 spent 1.101 s on K in 12.400 s TTFT for boundary-4088 and 1.067 s in 12.232 s for natural-3968. The ceilings before replacement cost are 8.88% and 8.72%. Use that worker, including [#167](https://github.com/n1024829/vllm-mi250/pull/167), seven full grouped expert chunks, streamed tails, ordered fused convolution, signed panels, packed attention and the same decode graph. The 11% historical change against a slower graph cannot predict incremental benefit.

Keep the [reviewed #147 record](https://github.com/n1024829/vllm-mi250/blob/5e60bb32/docs/research/2026-12-28-nano-prefill-mfma.md) intact. Direct substitution changed decision four at 17 rows with a 0.254768 nat shift. The empirical mask missed 78,336 repeated ties. Its 11,264 matching teacher positions and 58,130 free decisions with four common retrieval failures apply to the previous integration only. Never reuse that draw or label the empirical screen exact.

## Reproduce the diagnostic

Follow the [registration](https://github.com/n1024829/vllm-mi250/issues/403#issuecomment-8263258011). Reject any missed flag, unequal BF16 word, failed injection, fallback-only execution, unexpected token or stop. To pursue fresh #105 qualification require median TTFT at least 1% lower and elapsed lower in both orders on both fixtures, at most 2% slower decode and no reservation growth. Keep all timings diagnostic.

1. Use one MI210, TP1, one request, 4,096 context, 512-token chunk, no prefix reuse and MTP off. Pin graph source `e47ab351b38c2caae1cb6ae089904aa1c4994687`, checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` and image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
2. Retrieve [the original diagnostic](https://github.com/n1024829/vllm-mi250/blob/5e60bb32b7a009c206cf994df762f61d0b857749/scripts/nano_prefill_mfma.py) as `original.py` and copy to `wider.py`. In the copy replace only the radius line with `radius = tl.maximum(mass / 4096.0, 7.888609052210118e-31)`. Check SHA-256 `8a39626476fba3693c69fe8a666de05910ef90813d5d92c5469f9766520a2969` and `4a3233a3cb943a6976907d4940207bdecd9574f944a91f367513cdd21e051bfe` respectively. The wider radius uses 2⁻¹² of the estimated absolute product sum with a 2⁻¹⁰⁰ floor. This exceeds the sum of conventional FP32 gamma factors for 3,072 serial additions and the 384-add plus three-level ordered tree. Actual MFMA rounding, mass estimation and extreme operands are outside that argument. This is a cost and sensitivity probe, **not an exactness guarantee**.
3. Use [the audit helper](../../scripts/nano_key_audit.py) at `bef987da87e230cec8325511dbe135d7319d7e0b`. Run `stress(original, wider)` before loading the model. Require the six signed and scaled repeated-tie rows to escape the original filter and the swapped controls to agree. Check the wider result, corrupt one corrected word, require rejection and restore ordered output.
4. In the #422 worker disable event tracing. Keep graph B in both arms. Select the 32 GDP layers' attention.wk names from the model layout. Wrap each request with `observe(bank, wider, keys, len(prompt) - 3584, mode)`. Audit every live K output against ordered on identical inputs before timing. Require actual MFMA, increasing in-range repair offsets, no escaped words and an ordered repair kernel. The timed wider path includes the two products, flags, nonzero compaction and host size synchronization, selected ordered FP32 repairs and BF16 cast. Both arms count calls. Check 224 full projections and 32 tail projections per request, 56 streamed expert calls, five short controls per worker and all reference decisions.
5. Use `schedule(False)` for worker B1 beginning with 4,088+8, then `schedule(True)` in fresh worker B2 beginning with 3,968+128. Exclude audit, rollback and graph construction. Use three consecutive samples per arm per worker. Reset state before each request. Require the same repair count on each wider run as in audit. Roll back within the graph, then discard the graph, clear caches and repeat each ordered request under a fresh capture. Remove the worker hook and both temporary diagnostic modules. No production switch changes.

## Result on MI210

**Keep ordered K.** Job 13249 used wheel SHA-256 `b2fea220c11dab3c58b6c5e7afcc1863a7d3c0b72dd003699422eaa78dfc703b`. The original counterexample reproduced all 78,336 missed words. The wider interval selected 156,672 of 156,672 stress and control positions and restored them all. The deliberate single-word corruption failed as required.

In each fresh worker the audit compared all 256 prefill K projections per fixture. Each wider request issued the same number of repairs as its audit. No ordered comparison ran inside a timed wider projection.

| Fixture | Audited words per worker | Different before repair | Repaired positions | Fraction | Escaped |
|---|---:|---:|---:|---:|---:|
| boundary-4088 | 1,205,600,256 | 245,283 | 1,087,035,482 | 90.1655% | 0 |
| natural-3968 | 1,170,210,816 | 236,867 | 1,055,091,583 | 90.1625% | 0 |

All 36 requests matched the original decision sequences and length stops (8 and 128). Each warm request had 7 or 127 decode replays. The in-graph ordered rerun and fresh rollback after graph invalidation agreed in both workers. The checks cover K operands, output words, graph dispatch and greedy IDs. They do not measure free-answer quality or establish universal parity for the new radius.

Diagnostic medians (minimum–maximum) across three requests per row. B1 runs ordered then wide. B2 runs wide then ordered. Prompt rate divides input tokens by TTFT. Decode excludes the first token. Allocator peaks are bytes, including the model.

| Worker | Fixture | K | TTFT s | Prompt tokens/s | Decode tokens/s | Elapsed s | Allocated | Reserved |
|---|---|---|---:|---:|---:|---:|---:|---:|
| B1 | boundary-4088 | ordered | 12.384 (12.380–12.390) | 330.091 (329.953–330.206) | 16.269 (16.267–16.287) | 12.815 (12.810–12.820) | 57543880192 | 57801703424 |
| B1 | boundary-4088 | wide | 19.960 (19.959–19.962) | 204.807 (204.790–204.825) | 16.275 (16.271–16.276) | 20.390 (20.389–20.392) | 57543880192 | 57801703424 |
| B1 | natural-3968 | ordered | 12.216 (12.215–12.217) | 324.816 (324.796–324.858) | 16.346 (16.342–16.346) | 19.986 (19.986–19.986) | 57543880192 | 57965281280 |
| B1 | natural-3968 | wide | 19.567 (19.565–19.569) | 202.794 (202.766–202.814) | 16.348 (16.344–16.349) | 27.337 (27.333–27.337) | 57543880192 | 57965281280 |
| B2 | natural-3968 | ordered | 12.225 (12.222–12.226) | 324.591 (324.555–324.661) | 16.216 (16.214–16.223) | 20.056 (20.050–20.059) | 57543880192 | 57820577792 |
| B2 | natural-3968 | wide | 19.576 (19.576–19.582) | 202.699 (202.637–202.701) | 16.220 (16.220–16.223) | 27.406 (27.405–27.410) | 57543880192 | 57820577792 |
| B2 | boundary-4088 | ordered | 12.405 (12.404–12.405) | 329.542 (329.538–329.568) | 16.264 (16.253–16.277) | 12.835 (12.835–12.836) | 57543880192 | 57984155648 |
| B2 | boundary-4088 | wide | 19.980 (19.979–19.986) | 204.601 (204.546–204.610) | 16.268 (16.259–16.269) | 20.411 (20.410–20.416) | 57543880192 | 57984155648 |

The wider filter spent the ordered repair on roughly nine out of ten outputs even though about two in ten thousand changed. TTFT increased by 61.07–61.17% at 4,088 and 60.13–60.17% at 3,968. Prompt throughput fell 37.55–37.95%. Elapsed increased 59.02–59.12% and 36.64–36.78% respectively. Median decode changes were below 0.04%. Matched peak allocation and reservation did not change. This measures the whole substitution including synchronization. It does not isolate a synchronization-only penalty.

Both fixtures miss the registered speed criterion. Stop before a fresh #105 draw or either production pass. Do not select a narrower interval using these results. Retain the diagnostic harness only. A future trial would need a different way to bound repair work, or an independently registered statistical comparison after policy adoption.

Private result SHA-256 values for B1 and B2 are `2c4f071971bd5f999485d50fc0fdc5c45503104f46b1c2c3176693ceca981881` and `ae0cbee645323e9609741a67c5e3d56a100d356222e899b122abc4cd49888af8`.
