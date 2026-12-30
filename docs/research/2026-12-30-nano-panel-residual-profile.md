# What remains in Nano short decode after panel and residual fusion?

30 December 2026 UTC · [Measurement #289](https://github.com/n1024829/vllm-mi250/issues/289)

**Projection work alone cannot bridge the gap to 50 tokens/s under
the observed interval model.** Even assigning every unresolved interval
to projections gives at most 43.53% of busy time. The frozen workload
would need to remove about 47.43% of the entire step. A 2× projection
speedup would yield about 33.6 tokens/s in the optimistic scenario.

## Frozen comparison

Use [12893](https://github.com/n1024829/vllm-mi250/pull/283) H1 and H2,
the one-row graph with the cached FP32 vocabulary head, grouped GDP
projections, ordered softmax, convolution/SiLU, gated RMS, fused routing,
80 parallel signed panel sites and 101 residual pairs. Keep the 32-wide
expert loads. The [128-wide retry](https://github.com/n1024829/vllm-mi250/pull/291)
and [router fold](https://github.com/n1024829/vllm-mi250/issues/281)
are separate experiments. Their effects cannot be added to this profile.

Use TP1 on one MI210, scalar index, a 4,096-token limit, a budget of
512 and no prefix reuse or MTP. Feed six English or seven code tokens.
Job 12893 ran fresh G1 H1 H2 G2 workers. G had the original residual
operations and G2 repeated the control for rollback. H timed three
unscored 64-output requests after a scored warm-up. Divide 63 by the
first-to-last interval for decode. The table reuses the uninstrumented
medians and ranges. Memory columns give maxima.

| Input | Order | Decode tokens/s | TTFT s | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | --- | --- | --- | --- | --- |
| english | GH | 26.320 (26.318–26.323) | 0.212 (0.212–0.212) | 2.606 (2.605–2.606) | 57668.050 | 57816.000 |
| english | HG | 26.286 (26.283–26.287) | 0.212 (0.212–0.212) | 2.609 (2.609–2.609) | 57668.050 | 57816.000 |
| code | GH | 26.324 (26.323–26.328) | 0.246 (0.246–0.246) | 2.639 (2.639–2.640) | 57668.056 | 57816.000 |
| code | HG | 26.285 (26.283–26.285) | 0.246 (0.246–0.246) | 2.643 (2.643–2.643) | 57668.056 | 57816.000 |

## Capture, replay and checks

Job 12944 completed in 6m14s with exit 0:0 and no visible overlapping
allocation on the node. Trace one steady replay per input, excluding
graph capture from Kineto. Match the complete ordered sequence to the
annotated first decode. Verify the next output, abort and release the
short trace request, then confirm the scored 64-output history using
the same body and head. Check the original state and decision digests,
the five controls before and after, and restoration. Body counters were
72 and 73, head counters 66 each. The two captures, one replay delta
per sampled step and complete correlation passed with no reported losses.

The original offline reader failed because it expected the 28 router
scale calls alone. [The residual kernel](https://github.com/n1024829/vllm-mi250/pull/283)
preserves an ordered scale between prepare and apply. The corrected
reader requires exactly 101 contiguous prepare, scale, apply triples
and 28 other scales in routing. It rejected 1,020 synthetic faults.
The original traces and acceptance criteria are unchanged. Both traces
contain 80 partial and 80 fold calls in projections. Of the 52 remaining
panel calls, 24 belong to projections and 28 to routing. Attribute shared
symbols by position and enclosing operation. Capture had 81 copies and
two fills while replay had 83 copies. Match compute in order and account
for the buffers separately.

## Changes since [12865](https://github.com/n1024829/vllm-mi250/pull/275)

Device events fell from 4,214 to 2,981. The combined convolution/RMS and
GDP count fell by 1,313 while projections gained 80. The categories
below are measured for 12893's graph. Device busy time is the union of
intervals. Each component also uses a union within its label, so rows
may overlap. The replay timings include instrumentation and cannot be
substituted for latency. The trace supplies no HBM traffic counters.

| Component | Prior events | Current events | English ms | Code ms |
| --- | ---: | ---: | ---: | ---: |
| projections | 448 | 528 | 16.335 | 16.343 |
| mxfp4 experts | 196 | 196 | 4.644 | 4.647 |
| sparse attention | 752 | 752 | 4.589 | 4.574 |
| routing | 224 | 224 | 3.772 | 3.744 |
| vocabulary head | 2 | 2 | 3.458 | 3.455 |
| conv rms | 1870 | 525 | 3.109 | 3.088 |
| gdp | 512 | 544 | 2.837 | 2.838 |
| unattributed | 127 | 127 | 0.553 | 0.557 |
| other | 83 | 83 | 0.330 | 0.329 |

English had 39.619 ms busy, 2.792 ms of gaps, 6.56 µs overlap and 0.876 ms unresolved. Code had 39.568 ms busy, 2.843 ms of gaps, 6.40 µs overlap and 0.880 ms unresolved.

## Next experiment

The six-input BF16 projection still takes 7.36 ms across 32 GDP layers.
Its 113,836,032 logical weight bytes per layer correspond to about
495 GB/s at the observed mean. This ratio cannot distinguish cache hits
from device reads. [The wider load screen](2026-12-29-nano-single-row-loads.md)
missed its 32 µs per-layer gate. Keep that rejection. A distinct test
could stage consecutive loads before consuming them while preserving
the eight FP32 lane accumulators and the final reduction. First verify
that compilation actually changes the load schedule without introducing
spills. Reject a component result below 32 µs saved per layer in either
launch order before spending a full-model run. Even that saving across
32 layers would remove only about 1 ms. The 50-token objective requires
work across several components.

## Interval accounting

Split the replay at all starts and ends. For each group, count intervals
covered only by the selected components for the lower bound. For the upper
bound include unresolved labels when no known component outside the group
is active. Dense means projections, head adds vocabulary, sparse adds
attention and norm adds convolution/RMS. These are nested groups.
Long generated kernel names appear as numbered symbols within each table.

### Interpreting the removal bounds

Assume the replay’s exposed fraction f transfers to a full unprofiled step at rate r. Speeding that fraction by k gives the scenario r / (1 − f + f / k). To exceed 50 tokens/s, k must exceed f / (f − (1 − r / 50)). If the denominator is zero or negative, even removing that group cannot exceed 50. The optimistic column uses the upper exposed share of busy time. The fixed-gap column uses the lower exposed time divided by the span including observed gaps. The two columns explore sensitivity to attribution and gaps. Neither is a measured gain. Group rows overlap and must be considered separately. Kernel sums count concurrent execution and are used for ranking only.

### English

The lower of the two unprofiled medians was 26.286 tokens/s. To exceed 50 requires removing more than 47.43% of that step (18.043 ms).

| Measured group | Exposed busy share | Required factor, optimistic | Required factor, fixed gaps | Rate at 2×, optimistic |
| --- | ---: | ---: | ---: | ---: |
| dense head sparse norm | 69.39%–71.60% | 2.96× | 3.73× | 40.94 |
| dense head sparse | 61.54%–63.75% | 3.91× | 5.71× | 38.59 |
| dense head | 49.96%–52.17% | 11.00× | unreachable | 35.56 |
| projections | 41.23%–43.44% | unreachable | unreachable | 33.58 |
| mxfp4 experts | 11.72%–13.93% | unreachable | unreachable | 28.25 |
| sparse attention | 11.58%–13.79% | unreachable | unreachable | 28.23 |
| routing | 9.52%–11.73% | unreachable | unreachable | 27.92 |
| vocabulary head | 8.73%–10.94% | unreachable | unreachable | 27.81 |
| conv rms | 7.85%–10.06% | unreachable | unreachable | 27.68 |
| gdp | 7.16%–9.37% | unreachable | unreachable | 27.58 |

| Ranked kernel | Launches | Sum (ms) | Mean (µs) |
| --- | ---: | ---: | ---: |
| `_project.kd` | 32 | 7.365 | 230.15 |
| `_expert_four.kd` | 56 | 4.058 | 72.47 |
| `_partials.kd` | 80 | 3.777 | 47.21 |
| `other symbol 3 2 1` | 1 | 3.452 | 3452.32 |
| `_panels.kd` | 52 | 3.255 | 62.59 |
| `ordered_mv.kd` | 104 | 2.505 | 24.08 |
| `_rms_scale.kd` | 129 | 1.262 | 9.79 |
| `_route.kd` | 28 | 1.052 | 37.59 |
| `_step.kd` | 128 | 0.795 | 6.21 |
| `other symbol` | 180 | 0.786 | 4.37 |
| `prepare_rows.kd` | 160 | 0.692 | 4.32 |
| `other symbol` | 161 | 0.662 | 4.11 |

### Code

The lower of the two unprofiled medians was 26.285 tokens/s. To exceed 50 requires removing more than 47.43% of that step (18.044 ms).

| Measured group | Exposed busy share | Required factor, optimistic | Required factor, fixed gaps | Rate at 2×, optimistic |
| --- | ---: | ---: | ---: | ---: |
| dense head sparse norm | 69.40%–71.62% | 2.96× | 3.74× | 40.95 |
| dense head sparse | 61.59%–63.82% | 3.89× | 5.73× | 38.60 |
| dense head | 50.03%–52.26% | 10.82× | unreachable | 35.58 |
| projections | 41.30%–43.53% | unreachable | unreachable | 33.60 |
| mxfp4 experts | 11.75%–13.97% | unreachable | unreachable | 28.26 |
| sparse attention | 11.56%–13.78% | unreachable | unreachable | 28.23 |
| routing | 9.46%–11.69% | unreachable | unreachable | 27.92 |
| vocabulary head | 8.73%–10.96% | unreachable | unreachable | 27.81 |
| conv rms | 7.80%–10.03% | unreachable | unreachable | 27.67 |
| gdp | 7.17%–9.40% | unreachable | unreachable | 27.58 |

| Ranked kernel | Launches | Sum (ms) | Mean (µs) |
| --- | ---: | ---: | ---: |
| `_project.kd` | 32 | 7.359 | 229.96 |
| `_expert_four.kd` | 56 | 4.061 | 72.52 |
| `_partials.kd` | 80 | 3.785 | 47.32 |
| `other symbol 3 2 1` | 1 | 3.449 | 3449.44 |
| `_panels.kd` | 52 | 3.266 | 62.81 |
| `ordered_mv.kd` | 104 | 2.504 | 24.07 |
| `_rms_scale.kd` | 129 | 1.243 | 9.63 |
| `_route.kd` | 28 | 1.021 | 36.46 |
| `_step.kd` | 128 | 0.796 | 6.22 |
| `other symbol` | 180 | 0.785 | 4.36 |
| `prepare_rows.kd` | 160 | 0.694 | 4.34 |
| `other symbol` | 161 | 0.658 | 4.09 |


## Revisions

Both jobs used integration `71c533b7c71f1e66ddc28670faa7a29441e9595c`,
checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` and image SHA256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Wheel SHA256 for 12893 was `bddfa114ff09d98350b4a8757fb688e594d673a88a5df9c291e8e3c1a4cc1e3c`.
For 12944 it was `b0c6d720516ae65ee37f90c6f6a1c1219f72db1077b0b121ec76cd9fc84f2270`.
No runtime change. Omit profiling for the original measurement.
