# Nano short decode after caching the vocabulary head, 29 December 2026

**Start with ordered projections.** They occupy 40% of device busy
time. The 132 panel launches include 104 projections and 28 routers.
Test independent panel sums at the 80 signed projection sites with
the original FP32 fold order. Require the additional launch, scratch
and fold to pay for themselves in both orders. The [#269 screen](https://github.com/n1024829/vllm-mi250/issues/269#issuecomment-8197195147)
saved about 3.35 ms on those shapes. Even if fully exposed that
would give about 24.1 tokens/s from the slower median here.
Full-model verification is separate.

## Selection and coverage

[Job 12680](2026-12-28-nano-fused-vocabulary.md#short-decode-profile-and-limits)
used a split vocabulary projection. Its 130 head launches consumed
14.4% of device time. Recompute the profile after #252, keeping
the router, convolution, gated RMS and FP32 vocabulary cache.
The grouped projection and prompt graph passed the pilot and both
orders under #247. The [placed softmax](https://github.com/n1024829/vllm-mi250/pull/267)
then passed on that graph. The original reverse-order first-token
failure remains a rejection on the earlier configuration.

The following are unprofiled, scored diagnostics from job 12862,
revision 63b014b. Use six English or seven code prompt tokens on
one MI210, TP1, one live request in a two-slot 4K worker, no prefix
reuse or MTP. With natural stopping, all 64 outputs arrived. Divide
63 by the seconds between the first and last token. These are warm
medians and ranges over three trials per input in G1 H1 H2 G2 order.

| Input | H1 tokens/s | H2 tokens/s |
| --- | ---: | ---: |
| English | 22.334 (22.330–22.339) | 22.327 (22.322–22.331) |
| Code | 22.341 (22.334–22.341) | 22.328 (22.325–22.328) |

The medians leave 5.21–5.24 ms inside a 50 ms step budget. The
unscored #104 protocol still needs independent runs. Do not mix
these trials with the later installed worker or speculative decoding.

## Replay audit

Follow the [registered procedure](https://github.com/n1024829/vllm-mi250/issues/263#issuecomment-8186496489).
Private revision e70f975 combines the 63b014b worker, the #91
trace helpers from be35cda and [interval accounting](../../scripts/nano_retained_profile.py)
from 726ab2a. Both profile attempts used that source.
[Job 12863](https://github.com/n1024829/vllm-mi250/issues/263#issuecomment-8188266936)
failed on the first input. Capture contained 81 copies and two fills,
replay 83 copies. The extra checker demanded identical transfer
names. Keep that failure and exclude the partial trace.

Job 12865 used the #91 buffer rule. Match every non-buffer name and
component in order, verify both buffer lists and counts separately,
retain transfers as other and verify the full replay digest.
Each input had 4,131 aligned compute calls and 83 replay copies.
No trace overflow or dropped records were reported.

Run the diagnostic with a 16-output budget and EOS ignored. Verify
the first four output positions, including steady replay and follow-up,
then abort and check cleanup. The step below covers one steady token
per input. Body and head had already been captured and each advanced
once. Return to the same graph objects for a complete 64-output check.
Including the diagnostic and prompt replays, the English body ran
72 times and code 73. Both heads ran 66 times. Histories, scores,
top two, routes, state and probability checks passed. Restore the
control, verify both histories and repeat the five short controls.
Neither serving nor profiler defaults change.

| Input | Device span ms | Host marker ms | Gaps | Longest gap µs | Copy ms | Peak bytes | Free after trace |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| English | 50.628 | 7.995 | 3,925 | 469.76 | 0.332 | 60,531,125,248 | 4,626,317,312 |
| Code | 50.421 | 8.017 | 3,923 | 480.16 | 0.328 | 60,531,125,248 | 4,546,625,536 |

The host marker is asynchronous. Gaps include profiler effects.
Neither is an estimate of removable host time. The vocabulary
head used two launches. The rest includes body work, transfers and
unresolved calls. Eight score, softmax and mix launches each cover
the sparse layers. There are 32 grouped recurrent projections,
32 fused convolutions, 32 gated RMS calls, and 28 fused routes.
Of 129 RMS scale calls, 101 map to convolution and normalization,
28 to routing. All 128 recurrent step calls map to GDP.

## Device time by component

Count each interval once for device busy time. Component times
are unions within labels, so simultaneous labels can overlap.
For each removable group count only intervals with no other known
work running. The low estimate leaves every unknown interval intact.
The high estimate includes unknown intervals if unmasked. The
unresolved union includes transfers. Never sum upper endpoints.

### Code

4,214 device events occupied 47.333 ms. Summed overlap 0.007 ms. Gaps 3.087 ms. Other or unlabeled 1.83%.

| Component | Launches | Busy ms | Share | Exposed share interval |
| --- | ---: | ---: | ---: | ---: |
| projections | 448 | 19.032 | 40.21% | 40.21–42.04% |
| conv rms | 1870 | 8.455 | 17.86% | 17.86–19.69% |
| mxfp4 experts | 196 | 4.650 | 9.82% | 9.82–11.66% |
| sparse attention | 752 | 4.558 | 9.63% | 9.63–11.46% |
| routing | 224 | 3.676 | 7.77% | 7.77–9.60% |
| vocabulary head | 2 | 3.445 | 7.28% | 7.28–9.11% |
| gdp | 512 | 2.650 | 5.60% | 5.60–7.43% |
| unattributed | 127 | 0.546 | 1.15% | — |
| other | 83 | 0.328 | 0.69% | — |

### English

4,214 device events occupied 47.575 ms. Summed overlap 0.006 ms. Gaps 3.053 ms. Other or unlabeled 1.83%.

| Component | Launches | Busy ms | Share | Exposed share interval |
| --- | ---: | ---: | ---: | ---: |
| projections | 448 | 19.051 | 40.04% | 40.04–41.88% |
| conv rms | 1870 | 8.486 | 17.84% | 17.84–19.67% |
| mxfp4 experts | 196 | 4.805 | 10.10% | 10.10–11.93% |
| sparse attention | 752 | 4.568 | 9.60% | 9.60–11.43% |
| routing | 224 | 3.701 | 7.78% | 7.78–9.61% |
| vocabulary head | 2 | 3.440 | 7.23% | 7.23–9.06% |
| gdp | 512 | 2.653 | 5.58% | 5.58–7.41% |
| unattributed | 127 | 0.546 | 1.15% | — |
| other | 83 | 0.332 | 0.70% | — |

## Scenarios for the 50-token target

Dense head combines projections and the vocabulary head. Sparse adds
sparse attention, and norm adds the convolution and normalization
group. Each row represents a separate scenario. Kernel names below
abbreviate library specializations. The 679 widening and 454 narrowing
copies are conversions within compute kernels, separate from the
83 runtime transfers.

### Interpreting the removal bounds

Assume the replay’s exposed fraction f transfers to a full unprofiled step at rate r. Speeding that fraction by k gives the scenario r / (1 − f + f / k). To exceed 50 tokens/s, k must exceed f / (f − (1 − r / 50)). If the denominator is zero or negative, even removing that group cannot exceed 50. The optimistic column uses the upper exposed share of busy time. The fixed-gap column uses the lower exposed time divided by the span including observed gaps. The two columns explore sensitivity to attribution and gaps. Neither is a measured gain. Group rows overlap and must be considered separately. Kernel sums count concurrent execution and are used for ranking only.

### English

The lower of the two unprofiled medians was 22.327 tokens/s. To exceed 50 requires removing more than 55.35% of that step (24.789 ms).

| Measured group | Exposed busy share | Required factor, optimistic | Required factor, fixed gaps | Rate at 2×, optimistic |
| --- | ---: | ---: | ---: | ---: |
| dense head sparse norm | 74.71%–76.55% | 3.61× | 4.72× | 36.17 |
| dense head sparse | 56.88%–58.71% | 17.46× | unreachable | 31.60 |
| dense head | 47.27%–49.11% | unreachable | unreachable | 29.59 |
| projections | 40.04%–41.88% | unreachable | unreachable | 28.24 |
| conv rms | 17.84%–19.67% | unreachable | unreachable | 24.76 |
| mxfp4 experts | 10.10%–11.93% | unreachable | unreachable | 23.74 |
| sparse attention | 9.60%–11.43% | unreachable | unreachable | 23.68 |
| routing | 7.78%–9.61% | unreachable | unreachable | 23.45 |
| vocabulary head | 7.23%–9.06% | unreachable | unreachable | 23.39 |
| gdp | 5.58%–7.41% | unreachable | unreachable | 23.19 |

| Ranked kernel | Launches | Sum (ms) | Mean (µs) |
| --- | ---: | ---: | ---: |
| `_panels.kd` | 132 | 10.125 | 76.70 |
| `_project.kd` | 32 | 7.381 | 230.67 |
| `_expert_four.kd` | 56 | 4.058 | 72.47 |
| `cached FP32 GEMM` | 1 | 3.435 | 3435.36 |
| `BF16 to FP32` | 679 | 2.763 | 4.07 |
| `ordered_mv.kd` | 104 | 2.503 | 24.07 |
| `FP32 to BF16` | 454 | 1.896 | 4.18 |
| `FP32 binary` | 406 | 1.620 | 3.99 |
| `_rms_scale.kd` | 129 | 1.363 | 10.57 |
| `FP32 add` | 302 | 1.170 | 3.87 |
| `_route.kd` | 28 | 0.992 | 35.43 |
| `_step.kd` | 128 | 0.802 | 6.27 |

### Code

The lower of the two unprofiled medians was 22.328 tokens/s. To exceed 50 requires removing more than 55.34% of that step (24.787 ms).

| Measured group | Exposed busy share | Required factor, optimistic | Required factor, fixed gaps | Rate at 2×, optimistic |
| --- | ---: | ---: | ---: | ---: |
| dense head sparse norm | 74.98%–76.81% | 3.58× | 4.68× | 36.25 |
| dense head sparse | 57.12%–58.95% | 16.36× | unreachable | 31.66 |
| dense head | 47.49%–49.32% | unreachable | unreachable | 29.64 |
| projections | 40.21%–42.04% | unreachable | unreachable | 28.27 |
| conv rms | 17.86%–19.69% | unreachable | unreachable | 24.77 |
| mxfp4 experts | 9.82%–11.66% | unreachable | unreachable | 23.71 |
| sparse attention | 9.63%–11.46% | unreachable | unreachable | 23.69 |
| routing | 7.77%–9.60% | unreachable | unreachable | 23.45 |
| vocabulary head | 7.28%–9.11% | unreachable | unreachable | 23.39 |
| gdp | 5.60%–7.43% | unreachable | unreachable | 23.19 |

| Ranked kernel | Launches | Sum (ms) | Mean (µs) |
| --- | ---: | ---: | ---: |
| `_panels.kd` | 132 | 10.103 | 76.54 |
| `_project.kd` | 32 | 7.377 | 230.54 |
| `_expert_four.kd` | 56 | 4.065 | 72.58 |
| `cached FP32 GEMM` | 1 | 3.441 | 3440.80 |
| `BF16 to FP32` | 679 | 2.766 | 4.07 |
| `ordered_mv.kd` | 104 | 2.511 | 24.15 |
| `FP32 to BF16` | 454 | 1.873 | 4.13 |
| `FP32 binary` | 406 | 1.617 | 3.98 |
| `_rms_scale.kd` | 129 | 1.354 | 10.50 |
| `FP32 add` | 302 | 1.172 | 3.88 |
| `_route.kd` | 28 | 0.971 | 34.68 |
| `_step.kd` | 128 | 0.802 | 6.27 |

### Matrix operands on the cached single-request graph

The [layout](../../src/vllm_cdna2/models/mistral5_nano/layout.py)
gives 32 recurrent layers, eight sparse layers, 28 routed layers
and four dense feed-forward layers. Count each matrix once per
step, including only the ten selected experts at each router. The
calculation agrees with the projection, router and expert totals
from [#91](https://github.com/n1024829/vllm-mi250/blob/be35cda/src/vllm_cdna2/models/mistral5_nano/timeline_profile.py).
For the vocabulary head substitute the FP32 cache for the BF16
matrix. Charge only the matrix used in replay. Both are resident.

For each projection with a 3,072-wide input or output, multiply
the other dimension by 6,144 bytes for BF16 or 3,168 for MXFP8
including the scale codes. Each selected pair of MXFP4 matrices
contributes 2 × 4,096 × (768 / 2 + 768 / 32) bytes. Summing the
six recurrent inputs gives 32 × 113,836,032 bytes. The cached head
is 262,144 × 3,072 FP32 words.

| Matrix group | Logical bytes per step | Share | GB/s at 50 tokens/s |
| --- | ---: | ---: | ---: |
| Six GDP inputs | 3,642,753,024 | 37.43% | 182.14 |
| GDP output | 301,989,888 | 3.10% | 15.10 |
| Sparse projections and index | 240,058,368 | 2.47% | 12.00 |
| Shared and dense FFN | 1,038,090,240 | 10.67% | 51.90 |
| Expert down and up | 264,241,152 | 2.72% | 13.21 |
| Router and bias | 88,137,728 | 0.91% | 4.41 |
| Ten experts per routed layer | 935,854,080 | 9.62% | 46.79 |
| Cached vocabulary | 3,221,225,472 | 33.10% | 161.06 |
| Total | 9,732,349,952 | 100.00% | 486.62 |

This scenario requires 486.62 GB/s at 50 tokens/s. At the
[1.6 TB/s peak used in #220](https://github.com/n1024829/vllm-mi250/blob/8ef0b57/docs/research/2026-12-29-nano-single-row-loads.md)
one complete read would take 6.08 ms. The two largest groups
contribute 70.53% of the listed bytes. These counts omit embedding,
activations, state, KV, normalization, scratch and write traffic.
They measure neither time share nor actual memory traffic. Cache
hits can reduce off-chip reads, and repeated loads can increase them.
The calculation alone cannot establish that the 20 ms budget for
50 tokens/s is attainable.

## Next experiments

The [#79 retry conditions](https://github.com/n1024829/vllm-mi250/issues/79)
distinguish a changed bottleneck from one that has merely grown
as a share of the total.

- Expert share rose from 7.57–7.59% in 12680 to 9.82–10.10%.
  The absolute cost stayed near 4.65 ms on code and rose to 4.81 ms
  on English. This meets the share trigger for one matched streaming
  retry after the projection decision. The previous 0.46–0.77% gain
  alone does not justify a sweep.
- Prioritize a graph-safe way to combine the BF16 and FP32 conversions
  surrounding normalization with the adjacent operations. Preserve
  every cast boundary. Only revisit the residual writer with evidence
  of removed launches or traffic from #78.
- Keep stacked projections rejected. The grouped worker already
  uses the six original inputs without a duplicate weight bank.
  No new evidence fixes prefill index selection parity.

Even the optimistic joint removal of projections and vocabulary
falls short of 50 tokens/s. The two wider scenarios show why
accelerating several operations together matters. They do not model
a new critical path, register pressure or interactions after fusion.
Collect a new profile if the set of retained kernels changes.

## Build evidence

Job 12865 completed on one MI210 in 7 min 8 s. Runtime SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Profile wheel SHA-256
`9e411a7497787c88e22f97a5bf17fd562d3bb5e1befa862363e8be59d09601f6`.
Timing wheel SHA-256
`5aa56276488380add0a44eab00acaa92db25b7556cc13bfd24080eabf30ad754`.
