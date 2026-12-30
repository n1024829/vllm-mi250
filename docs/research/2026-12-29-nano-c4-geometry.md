# Four-request Nano graph geometry on one MI210

**Keep the stock geometry.** In [#211](https://github.com/n1024829/vllm-mi250/issues/211), the four-request candidate reduced time to first token by 1.29% and 0.26% but slowed every user's decode by 1.34% and 1.82%. Completing 256 tokens took an extra 197 ms and 292 ms in the two orders. The [1.327× component result from job 11804](2026-12-21-nano-finalists.md) did not transfer to this workload. The earlier [full-model attempts and limits](2026-12-25-nano-finalist-full.md) stand.

The comparison required at least 2% higher median decode for each user with the candidate minimum above the control maximum in both orders. It also required no aggregate regression, at most 5% regression in median TTFT and completion for each user, no mapping growth and at most 4 MiB additional peak allocation. Decode and aggregate throughput failed in both orders. Peak allocation and mapped memory were unchanged.

## What ran

Job 12853 on 29 December 2026 used one MI210, TP1, four slots, a 4,096-token context and a 512-token budget. Prefix reuse, speculative decoding and the tiled prefill path were off. Each fresh worker used the same placement rule from [#73](https://github.com/n1024829/vllm-mi250/issues/73), with thread masks verified after model load and restored on exit. GPU memory utilization was 0.94. Slurm recorded no overlapping visible allocations on the node.

A used the ordered row-major control. B changed only the four-row decode body. Each expert W2 group used two waves over eight output rows in place of one over sixteen. Score and mix used eight and four waves respectively in place of one. GDP and W1 kept their original settings. Each warm-up and capture verified 512 GDP, 112 W1, 112 W2, eight score and eight mix launches with the required grids and wave counts and zero reported spills. The masked softmax stayed fixed.

The four short inputs from [#69](https://github.com/n1024829/vllm-mi250/pull/69) ran individually and together. The state comparison covered the short serial and simultaneous runs. The separate 64-output audit matched completion records across arms, including the greedy IDs and stopping condition, and checked chosen scores against the reference within 0.10 nat. Each of 63 steps matched all route, sparse index, masked probability and attention output digests. The first seven matched the shorter audit. Each layer routed to ten distinct experts per user. Padding had zero probability.

Each worker cancelled three requests, refilled slots and returned through 4 → 1 → 4 rows. The timing graph was captured again without the intermediate copies. Each arm ran one warm-up and three trials of 64 outputs per request, with 63 replays and unchanged graph objects per trial. Each worker invalidated the graph and reran the simultaneous control with the study removed. A2 completed the reverse order on stock kernels.

## Diagnostic measurements

Values give the median and range. Decode divides 63 intervals by time from first to last token for that user. Aggregate divides 256 output tokens by total elapsed time, including prompt processing. Memory uses the maximum peak allocation and minimum sampled free memory in each arm.

| Arm | User | Decode tokens/s | TTFT s | Completion s |
| --- | --- | --- | --- | --- |
| A1 | english | 3.9000 (3.8990–3.9000) | 1.7553 (1.7530–1.7559) | 17.9097 (17.9091–17.9108) |
| A1 | code | 3.9000 (3.8990–3.9000) | 1.7553 (1.7530–1.7559) | 17.9097 (17.9091–17.9108) |
| A1 | french | 3.9000 (3.8990–3.9000) | 1.7553 (1.7530–1.7559) | 17.9097 (17.9091–17.9108) |
| A1 | maths | 3.9000 (3.8990–3.9000) | 1.7553 (1.7530–1.7559) | 17.9097 (17.9091–17.9108) |
| B1 | english | 3.8478 (3.8473–3.8479) | 1.7326 (1.7320–1.7333) | 18.1063 (18.1045–18.1075) |
| B1 | code | 3.8478 (3.8473–3.8479) | 1.7326 (1.7320–1.7333) | 18.1063 (18.1045–18.1075) |
| B1 | french | 3.8478 (3.8473–3.8479) | 1.7326 (1.7320–1.7333) | 18.1063 (18.1045–18.1075) |
| B1 | maths | 3.8478 (3.8473–3.8479) | 1.7326 (1.7320–1.7333) | 18.1063 (18.1045–18.1075) |
| B2 | english | 3.8397 (3.8395–3.8405) | 1.7535 (1.7527–1.7565) | 18.1611 (18.1569–18.1649) |
| B2 | code | 3.8397 (3.8395–3.8405) | 1.7535 (1.7527–1.7565) | 18.1611 (18.1569–18.1649) |
| B2 | french | 3.8397 (3.8395–3.8405) | 1.7535 (1.7527–1.7565) | 18.1611 (18.1569–18.1649) |
| B2 | maths | 3.8397 (3.8395–3.8405) | 1.7535 (1.7527–1.7565) | 18.1611 (18.1569–18.1649) |
| A2 | english | 3.9111 (3.9098–3.9119) | 1.7580 (1.7553–1.7605) | 17.8687 (17.8601–17.8714) |
| A2 | code | 3.9111 (3.9098–3.9119) | 1.7580 (1.7553–1.7605) | 17.8687 (17.8601–17.8714) |
| A2 | french | 3.9111 (3.9098–3.9119) | 1.7580 (1.7553–1.7605) | 17.8687 (17.8601–17.8714) |
| A2 | maths | 3.9111 (3.9098–3.9119) | 1.7580 (1.7553–1.7605) | 17.8687 (17.8601–17.8714) |

| Arm | Aggregate tokens/s | Elapsed s | Peak MiB | Mapped MiB | Minimum free MiB |
| --- | --- | --- | ---: | ---: | ---: |
| A1 | 14.2939 (14.2930–14.2944) | 17.9097 (17.9091–17.9108) | 54734.33 | 4708.00 | 4586.00 |
| B1 | 14.1387 (14.1378–14.1401) | 18.1063 (18.1045–18.1075) | 54734.33 | 4708.00 | 4580.00 |
| B2 | 14.0961 (14.0931–14.0993) | 18.1611 (18.1569–18.1649) | 54734.33 | 4708.00 | 4580.00 |
| A2 | 14.3268 (14.3245–14.3336) | 17.8687 (17.8601–17.8714) | 54734.33 | 4708.00 | 4586.00 |

| Order | Worst user decode | Worst TTFT | Worst completion | Aggregate | All decode ranges separate |
| --- | ---: | ---: | ---: | ---: | --- |
| AB | -1.338% | -1.289% | +1.098% | -1.086% | no |
| BA | -1.825% | -0.258% | +1.636% | -1.610% | no |

Users completed the same number of tokens in lockstep. Each engine step shared one timestamp across the users it advanced. The matching per-user rows reflect that measurement resolution. This test cannot establish fairness with uneven lengths or staggered arrivals.

## Build and rollback

- [Tested revision c989f59](https://github.com/n1024829/vllm-mi250/commit/c989f5944477079f74ecd208e0db65cb54e8230f) on 73d7637, checkpoint revision `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
- Image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
- Wheel SHA256 `d0f19b652949ed8005c7066b7ab8b991e383aaf6f71260f3d435eed0fd4da6b8`.
- Slurm completed 0:0 in 21m11s. All four workers verified 37 thread masks after initialization. The trace digest for all four arms was `a1324955441cecccf967eb268cac0a9a4738a88c9fa6993110a9342eb6e691bf`.

Rechecked the source changes through 8ef0b57. The intervening Nano options for combined routing and single-request QKV prefill were inactive here. The optional FP32 partial store in the shared kernel does not change this ordered expert path. The observation applies to the tested build and short inputs only. No long-context speed or serving change is claimed. The rejected helper and its dedicated tests were removed. The stock plan remains the control for [#277](https://github.com/n1024829/vllm-mi250/issues/277).
