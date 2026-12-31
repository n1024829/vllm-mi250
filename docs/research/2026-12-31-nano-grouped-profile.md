# Profile fused Nano 4K prefill against the MI210 latency targets

31 December 2026 UTC · [Issue #347](https://github.com/n1024829/vllm-mi250/issues/347)

**No single measured family can deliver 500 prompt tokens/s on its own.** On 3,968 inputs, reducing first-token latency from 13.81 to 7.94 seconds takes about 5.88 seconds of savings. All linear projections together account for about 4.75 seconds. Grouped and streamed experts together take about 3.84 seconds.

## Workload and accounting

Reproduce the B arm of [#320](https://github.com/n1024829/vllm-mi250/issues/320) at private revision `a5406959bdc489452f9d97268a43c7962b4ae262` on one MI210. Start from the [#296 composition](2026-12-30-nano-grouped-residual.md) with signed panels, repaired grouped experts, packed attention and fused residuals. Use the packed 2,048-key softmax in decode. Keep TP1, one live request, scalar indexing, a 512-token budget and 4,096 context. Disable MTP and prefix reuse. Use the existing `natural-3968` and `boundary-4088` fixtures, filling the context with 128 and eight generated tokens respectively. These provide estimates for the [baseline](https://github.com/n1024829/vllm-mi250/milestone/2) and [performance](https://github.com/n1024829/vllm-mi250/milestone/3) targets. At measurement time [#104](https://github.com/n1024829/vllm-mi250/issues/104) specifies the short decode protocol only.

Run 4,088 first in B1 and 3,968 first in a fresh B2. Exclude one warm-up per worker and fixture. B1 runs trace, clean, trace. B2 runs trace, trace, clean. In both workers require five controls, exact tokens and length stops, graph identity, replay counts and matched dispatch. Reuse 13051 for uninstrumented performance ranges, exact state, memory and rollback to the original packed softmax. Report the local clean run separately. All times below are seconds.

| Inputs | Worker | 13051 median | Local clean | Trace 1 | Trace 2 | Median overhead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3968 | B1 | 13.803 | 13.805 | 13.946 | 13.945 | +1.02% |
| 3968 | B2 | 13.821 | 13.820 | 13.954 | 13.959 | +0.99% |
| 4088 | B1 | 14.017 | 14.010 | 14.153 | 14.156 | +1.03% |
| 4088 | B2 | 14.017 | 14.036 | 14.170 | 14.174 | +0.97% |

Preallocate and initialize timing events. During each multi-row target call record boundaries on the current GPU stream, synchronize after the request and charge each adjacent interval once to its innermost active operation. Require one target call per chunk, seven of 512 rows and a tail of 384 or 504. Skip one-row decode. Require the interval sum to agree with the outer measurement within the larger of 1 ms and 0.2% per chunk. Stream intervals can include launch delays. They do not measure accelerator utilization. No instrumentation correction is subtracted.

Each chunk covered 32 recurrent updates of the full window, 32 convolution calls, eight attention calls, 28 routed expert blocks, 28 router logits, 101 residual reads and 72 writes. Each full chunk also recorded 28 estimates, mask compactions and ordered repairs per expert matrix. The tail streamed 56 expert projections. The request dispatched 640 signed panels. The observer checked these counts and 128 malformed synthetic traces were rejected.

## Time to first token

Medians across four traces per input. The first column of times sums seven full chunks in each trace before taking the median. Totals include minimum and maximum. Independently computed medians may differ slightly from their sum. Outside target is the measured TTFT less the sum of all target intervals. Other target work is time inside the target outside the named regions. Attention includes page writes and selection. Convolution includes mixing and history handling. Expert projection into and out of the latent space belongs to other linear.

The final column is an optimistic estimate in prompt tokens/s. Divide input length by the median local clean TTFT minus the entire measured family. This assumes zero cost for that family and unchanged surrounding work. It also removes any observer overhead in that family. Do not combine the bounds.

| Inputs | Family | Seven full | Tail | Total s | Share of traced TTFT | If removed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 3968 | Experts | 3.192 | 0.650 | 3.842 (3.841–3.844) | 27.5% | 398 |
| 3968 | GDP linear | 2.442 | 0.262 | 2.705 (2.700–2.708) | 19.4% | 357 |
| 3968 | Other linear | 1.840 | 0.209 | 2.049 (2.046–2.052) | 14.7% | 337 |
| 3968 | Attention | 1.803 | 0.259 | 2.062 (2.059–2.065) | 14.8% | 338 |
| 3968 | Convolution | 1.487 | 0.162 | 1.649 (1.648–1.650) | 11.8% | 326 |
| 3968 | Recurrence | 0.781 | 0.084 | 0.865 (0.863–0.868) | 6.2% | 306 |
| 3968 | Router logits | 0.177 | 0.019 | 0.196 (0.196–0.196) | 1.4% | 291 |
| 3968 | Residual | 0.205 | 0.023 | 0.228 (0.228–0.228) | 1.6% | 292 |
| 3968 | Other target work | 0.242 | 0.032 | 0.274 (0.271–0.279) | 2.0% | 293 |
| 3968 | Outside target | — | — | 0.082 (0.080–0.083) | 0.6% | 289 |
| 4088 | Experts | 2.901 | 0.850 | 3.751 (3.749–3.753) | 26.5% | 398 |
| 4088 | GDP linear | 2.439 | 0.348 | 2.787 (2.786–2.789) | 19.7% | 364 |
| 4088 | Other linear | 1.839 | 0.262 | 2.101 (2.099–2.103) | 14.8% | 343 |
| 4088 | Attention | 1.799 | 0.340 | 2.139 (2.132–2.147) | 15.1% | 344 |
| 4088 | Convolution | 1.488 | 0.209 | 1.697 (1.696–1.698) | 12.0% | 332 |
| 4088 | Recurrence | 0.782 | 0.110 | 0.892 (0.889–0.894) | 6.3% | 311 |
| 4088 | Router logits | 0.177 | 0.025 | 0.201 (0.201–0.201) | 1.4% | 296 |
| 4088 | Residual | 0.204 | 0.029 | 0.233 (0.233–0.234) | 1.6% | 296 |
| 4088 | Other target work | 0.243 | 0.037 | 0.281 (0.278–0.282) | 2.0% | 297 |
| 4088 | Outside target | — | — | 0.082 (0.080–0.083) | 0.6% | 293 |

## Selected subcomponents

These times are already included in the family totals. Estimates, repairs and compaction occur only in the seven full chunks. The GDP query, key and value rows include all eight chunks.

| Inputs | Operation | Seconds |
| --- | ---: | ---: |
| 3968 | w1.estimate | 0.927 (0.927–0.927) |
| 3968 | w2.estimate | 0.914 (0.914–0.915) |
| 3968 | w1.repair | 0.819 (0.819–0.819) |
| 3968 | w2.repair | 0.422 (0.421–0.423) |
| 3968 | w1.compact | 0.043 (0.043–0.043) |
| 3968 | w2.compact | 0.010 (0.010–0.010) |
| 3968 | gdp.wq | 0.390 (0.390–0.391) |
| 3968 | gdp.wk | 1.067 (1.066–1.068) |
| 3968 | gdp.wv | 0.554 (0.553–0.556) |
| 4088 | w1.estimate | 0.784 (0.783–0.784) |
| 4088 | w2.estimate | 0.776 (0.776–0.777) |
| 4088 | w1.repair | 0.816 (0.816–0.817) |
| 4088 | w2.repair | 0.415 (0.414–0.415) |
| 4088 | w1.compact | 0.043 (0.043–0.043) |
| 4088 | w2.compact | 0.010 (0.010–0.010) |
| 4088 | gdp.wq | 0.402 (0.400–0.403) |
| 4088 | gdp.wk | 1.100 (1.099–1.101) |
| 4088 | gdp.wv | 0.570 (0.569–0.572) |

## Target budgets and next comparisons

| Inputs | Goal tokens/s | Clean TTFT | Budget | Seconds to save | Reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3968 | 500 | 13.812 | 7.936 | 5.876 | 42.5% |
| 3968 | 1500 | 13.812 | 2.645 | 11.167 | 80.8% |
| 4088 | 500 | 14.023 | 8.176 | 5.847 | 41.7% |
| 4088 | 1500 | 14.023 | 2.725 | 11.297 | 80.6% |

First test whether extending repaired grouping to the 384- and 504-row tails beats ordered streaming including alignment and scratch. The 504-row tail spends about 0.85 s on experts against roughly 0.41 s for a typical 512-row full chunk on that fixture. Different routes and padding can change that comparison. [#107](2026-12-28-nano-grouped-experts.md) retained the earlier 504-row result as diagnostic. Keep its known numerical failures and require separate held-out coverage for new widths before qualification.

For a separate exact experiment, time the 32 convolution and mixing calls per chunk with the same input and carry history across chunk boundaries. Test fewer intermediate writes and compare every output and carried state before checking end-to-end TTFT. The 1.65–1.70 s interval is an upper bound on this change. Even removing it entirely would leave a large gap.

Job 13094 completed 0:0 with wheel SHA-256 `9fe8e9d2258f7a46cf687c656830c11de18da63e3e809652985f93226f09b22f`. Job 13051 on the same source used `3cbac7540ec60ccfdac480b774ab38d96405fcbf0639ef8743a1296cf1b53ace`. The observer was confined to the private study worker. No installed option or model limit changed.

All reported device runs used MI210 (gfx90a) and image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. The model runs used checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
