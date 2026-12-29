# Ordered Nano projections for four active rows · 28 December 2026

[Issue #162](https://github.com/n1024829/vllm-mi250/issues/162)
starts from 1,184 unscaled BF16 projection calls per four-row replay in
[job 12567](https://github.com/n1024829/vllm-mi250/blob/8e5dfa1/docs/research/2026-12-28-nano-four-request-mi210.md).
Four independent rows can share weight loads without changing each
output's eight FP32 lanes or BF16 rounding. Limit this experiment to
the four-row graph body. Keep the one-row graph, prefill, packed
experts, vocabulary head and all public selectors unchanged.

## Projection screen

Use [`nano_c4_dense.py`](https://github.com/n1024829/vllm-mi250/blob/6bed8482badae966d28aca4fae64b14a680dc904/scripts/nano_c4_dense.py) at
`6bed8482badae966d28aca4fae64b14a680dc904` on one MI210. Job 12675 used runtime
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and wheel `02a9620ade28ce261dac43ab0ecf2f56def295e5dc44cacc032c2e7abc49fb94`.
Both GPU tests passed. Use Torch GPU generator seed 162. Draw FP32
standard normal inputs, then weights for the 296 ordered matrices,
rounding to BF16. A calls the original one-row kernel four times with
output concatenation. B uses one launch with independent rows. C tiles
all four rows at widths of at least 128 outputs and uses B below that.

After three warmups capture one graph per arm, replay three times,
then take nine paired HIP event samples per order. Refresh the inputs
between samples. Include output assembly. Check the BF16 bits and the
original weight hashes. Restore A and the original inputs after each
order. All 30 compiled variants reported zero spills and at most
47 registers. Logical bytes count each weight once per independent
row or shared tile. Hardware traffic can differ. The peak column is
additional allocation above the live tensors before capture.

| Order | Arm | Launches | Tiled | Logical weight B | ms median (range) | Peak B |
| --- | --- | --- | --- | --- | --- | --- |
| ABC | A | 1184 | 0 | 16,861,888,512 | 53.269 (53.142–53.446) | 6,452,224 |
| ABC | B | 296 | 0 | 16,861,888,512 | 35.222 (35.017–35.373) | 6,499,840 |
| ABC | C | 296 | 224 | 4,272,685,056 | 19.913 (19.855–19.978) | 6,499,840 |
| CBA | C | 296 | 224 | 4,272,685,056 | 19.975 (19.941–20.039) | 6,499,840 |
| CBA | B | 296 | 0 | 16,861,888,512 | 35.281 (35.121–35.512) | 6,499,840 |
| CBA | A | 1184 | 0 | 16,861,888,512 | 53.179 (53.048–53.396) | 6,452,224 |

Require a 20% reduction in median time with disjoint ranges in each
order. Both challengers passed. C had the smaller worst-case ratio
to A (0.376 against 0.663) and advanced alone. Saving about 33 ms
across the projection inventory bounds the component opportunity
on these synthetic inputs. The full model must also handle dispatch,
routing, recurrent state, sparse attention and the vocabulary head.

## Private model integration

Use the locked Nano checkpoint on one MI210 with TP1, the 4K kit,
the four-slot ordered graph, 512-token chunk limit and scalar index.
Disable prefix reuse, native MTP, chunked prefill optimizations,
experimental fusions and geometry overrides. Retain the original
fallback for all work outside a four-row body.

Only during four-row graph warmup and capture, apply C at the
following sites. Start from the implementation at `6bed848`.

- In `ordered_graph.recurrent_one`, compute Q, K, V, beta, decay and
  output-gate projections on four inputs. Supply one view per row to
  the original single-row recurrence with its original slot. Collect
  the readouts before the last projection, concatenate them, then
  project once. Keep state updates and output rounding ordered.
- In `model.routed`, apply the routed down projection once to the
  four inputs. Pass the original rows in order through routing and
  expert execution. Keep the IDs. Collect the four mixtures before
  applying the routed up projection once.
- Use the four-row inputs directly for the eligible sparse indexer
  projections. Verify the complete inventory by name and shape, with
  no duplicate or missing calls. Reject any compiler spill.

The integration checks the four-row body at graph construction.
Restore the ordinary replay call during timed trials. The private
dispatch and observation hooks had SHA-256 digests
`da8f23457793cfd0222479ae9f5edcc8d48f94f5570bb99a9957d815b18d18ae`
and `3e3bf5c109a376fc5bc9ad66b6765354f7947234ae8e896ae2911daf292a5228`.
Verify them before each allocation. The two jobs below used separate
wheel builds from the same commit, in the same runtime as 12675.

## Four-request correctness

Job 12682 completed in 23m58s with wheel
`4d4c754251ef31f0652a9978908ff12fa1daafd6bd8ca669cd75cafe8453641e`.
Run fresh workers A1, C1, C2, A2. Start each with the five sealed
controls. Use English, code, French and maths in that order, then
reverse it. Compare each solo history to its matching row. Check
the two- and three-row fallback, cancellation of three requests,
refill and completion of all four. Verify the 128 to 2,048 graph
transition with preemption and recovery in A1 and C1.

All four workers matched on tokens, scores and stops for both
eight- and 64-decision bursts. Each of the seven observed decode
steps matched on all 28 layers of expert IDs, 72 residual writes
and eight sets of sparse indices and attention outputs. Check four
distinct live slots per recurrent layer and compare their convolution
and recurrent state against the independent solo requests.

| Worker | Warmups | Captures | Four-row replays | Grouped projection calls |
| --- | --- | --- | --- | --- |
| A1 | 8 | 8 | 279 | 0 |
| C1 | 8 | 8 | 279 | 4,736 |
| C2 | 6 | 6 | 250 | 3,552 |
| A2 | 6 | 6 | 250 | 0 |

Counts include warmup and capture at 296 projections per pass in C.
The first pair has additional work from the transition checks. A2
restored the original dispatch and all control outputs.

## Unprofiled four-request timing

Job 12695 used wheel
`15d0d07b2971a386a1f7bfd17b980f399156bf49a937e1356e991a2cd8048f83`.
Use the same worker order, sealed controls and two arrival orders
as in 12682. For each arrival order start a fresh graph, warm once,
then take three timed bursts, resetting request state between them.
Verify no capture and 63 replays each for body and head during
every timed burst. Aggregate rate is 256 tokens divided by elapsed
time through the last completion. Per-request decode uses only the
63 intervals after the first token. Report medians (min–max). Peak
allocation is the maximum across the timed bursts for that order.

The [declared checks](https://github.com/n1024829/vllm-mi250/issues/162#issuecomment-8151578908)
require at least 3% faster aggregate median with disjoint ranges,
no more than 1% slower median decode or 5% higher median TTFT
for any request, and no increase in peak allocation. Compare C/A
minus one in each launch and arrival order. The worst decode
change is the smallest of four ratios, and the worst TTFT change
is the largest.

| Arrival | Arm | Aggregate t/s | Elapsed s | Peak B |
| --- | --- | --- | --- | --- |
| forward | A1 | 14.081 (14.078–14.083) | 18.181 (18.178–18.184) | 57,393,108,992 |
| forward | C1 | 16.296 (16.292–16.303) | 15.709 (15.703–15.714) | 57,393,108,992 |
| forward | A2 | 14.072 (14.070–14.076) | 18.192 (18.187–18.194) | 57,393,108,992 |
| forward | C2 | 16.199 (16.196–16.201) | 15.803 (15.802–15.807) | 57,393,108,992 |
| reverse | A1 | 14.076 (14.073–14.083) | 18.187 (18.177–18.191) | 57,393,108,992 |
| reverse | C1 | 16.283 (16.273–16.285) | 15.722 (15.720–15.731) | 57,393,108,992 |
| reverse | A2 | 14.047 (14.042–14.050) | 18.224 (18.221–18.231) | 57,393,108,992 |
| reverse | C2 | 16.137 (16.134–16.157) | 15.864 (15.844–15.867) | 57,393,108,992 |

| Arrival | Arm | Request | TTFT s | Decode t/s |
| --- | --- | --- | --- | --- |
| forward | A1 | english | 1.960 (1.957–1.961) | 3.884 (3.883–3.884) |
| forward | A1 | code | 1.960 (1.957–1.961) | 3.884 (3.883–3.884) |
| forward | A1 | french | 1.960 (1.957–1.961) | 3.884 (3.883–3.884) |
| forward | A1 | maths | 1.960 (1.957–1.961) | 3.884 (3.883–3.884) |
| forward | C1 | english | 1.956 (1.951–1.956) | 4.581 (4.579–4.581) |
| forward | C1 | code | 1.956 (1.951–1.956) | 4.581 (4.579–4.581) |
| forward | C1 | french | 1.956 (1.951–1.956) | 4.581 (4.579–4.581) |
| forward | C1 | maths | 1.956 (1.951–1.956) | 4.581 (4.579–4.581) |
| forward | A2 | english | 1.961 (1.955–1.962) | 3.881 (3.881–3.881) |
| forward | A2 | code | 1.961 (1.955–1.962) | 3.881 (3.881–3.881) |
| forward | A2 | french | 1.961 (1.955–1.962) | 3.881 (3.881–3.881) |
| forward | A2 | maths | 1.961 (1.955–1.962) | 3.881 (3.881–3.881) |
| forward | C2 | english | 2.046 (2.043–2.052) | 4.579 (4.579–4.580) |
| forward | C2 | code | 2.046 (2.043–2.052) | 4.579 (4.579–4.580) |
| forward | C2 | french | 2.046 (2.043–2.052) | 4.579 (4.579–4.580) |
| forward | C2 | maths | 2.046 (2.043–2.052) | 4.579 (4.579–4.580) |
| reverse | A1 | english | 1.969 (1.962–1.971) | 3.885 (3.884–3.885) |
| reverse | A1 | code | 1.969 (1.962–1.971) | 3.885 (3.884–3.885) |
| reverse | A1 | french | 1.969 (1.962–1.971) | 3.885 (3.884–3.885) |
| reverse | A1 | maths | 1.969 (1.962–1.971) | 3.885 (3.884–3.885) |
| reverse | C1 | english | 1.964 (1.964–1.974) | 4.579 (4.579–4.580) |
| reverse | C1 | code | 1.964 (1.964–1.974) | 4.579 (4.579–4.580) |
| reverse | C1 | french | 1.964 (1.964–1.974) | 4.579 (4.579–4.580) |
| reverse | C1 | maths | 1.964 (1.964–1.974) | 4.579 (4.579–4.580) |
| reverse | A2 | english | 1.967 (1.964–1.972) | 3.875 (3.875–3.876) |
| reverse | A2 | code | 1.967 (1.964–1.972) | 3.875 (3.875–3.876) |
| reverse | A2 | french | 1.967 (1.964–1.972) | 3.875 (3.875–3.876) |
| reverse | A2 | maths | 1.967 (1.964–1.972) | 3.875 (3.875–3.876) |
| reverse | C2 | english | 2.066 (2.048–2.070) | 4.566 (4.566–4.566) |
| reverse | C2 | code | 2.066 (2.048–2.070) | 4.566 (4.566–4.566) |
| reverse | C2 | french | 2.066 (2.048–2.070) | 4.566 (4.566–4.566) |
| reverse | C2 | maths | 2.066 (2.048–2.070) | 4.566 (4.566–4.566) |

| Arrival | Order | Aggregate | Worst decode | Worst TTFT | Extra peak B | Pass |
| --- | --- | --- | --- | --- | --- | --- |
| forward | AC | +15.73% | +17.95% | -0.23% | 0 | yes |
| forward | CA | +15.12% | +17.99% | +4.35% | 0 | yes |
| reverse | AC | +15.68% | +17.89% | -0.27% | 0 | yes |
| reverse | CA | +14.87% | +17.84% | +5.03% | 0 | no |

## Decision

**Reject C for this workload.** All four comparisons cleared the
throughput, per-user decode and allocation checks. Reverse arrival
in the C2 then A2 comparison failed on time to first token. The
unrounded medians were 2.066142 s and 1.967130 s, respectively,
an increase of 5.03335%. This exceeds the 5% bound by 0.656 ms.
Keep this failure even though the aggregate rate improved by
14.87–15.73%.

The four requests shared the first scheduler step in every trial.
Their first-token timestamps were identical within each burst.
Both arrival orders in C2 were slower to first token than in C1.
The grouped projections run only inside four-row decode, after
the first output. The timed requests used existing graphs and
recorded no capture. Slurm accounting showed no other visible
overlapping allocation on the same host for 12675, 12682 or 12695.
This does not isolate a cause for the first-step delay. Job 12695
completed in 23m45s and the final A2 worker restored stock dispatch.

The per-user decode medians imply 39.06–39.29 ms less time between
outputs for a four-row step. This exceeds the roughly 33 ms difference
in the isolated projection replay. The full graph also changes output
assembly, tensor lifetimes and launch order. Treat these as separate
measurements. The earlier 12567 profile and synthetic component times
are insufficient to apportion the full difference.

Remove the experimental helper and its tests. The
[tested revision](https://github.com/n1024829/vllm-mi250/commit/6bed8482badae966d28aca4fae64b14a680dc904)
retains the component code and the fixtures. There is no new runtime
selector. A future study with a materially different prefill path
should separate prompt execution, first-step host time and graph
replay before measuring both arrival orders again. These short
concurrent bursts give no result for long prompts, native MTP or
the single-request targets in #104 and #109.
