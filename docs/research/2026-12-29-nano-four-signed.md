# Signed projections in mixed Nano prefill and decode

29 December 2026 · [Experiment #272](https://github.com/n1024829/vllm-mi250/issues/272)

## What can transfer from a single request?

The [single-request study](https://github.com/n1024829/vllm-mi250/blob/2366cf5/docs/research/2026-12-28-nano-cold-panels.md)
qualified ordered 16 × 16 signed MXFP8 projections at 512 rows. Job
12742 verified the integrated 4K run. Each 512-row batch has 36 shared
or sparse projections in each of two directions and four dense
feed-forward projections in each direction. One open question is
whether a batch with both prompt and decode rows still uses the
same 80 calls and produces exactly the same outputs.

Job 12726 supplies component medians in milliseconds per call.
Weight each column by calls per step. B includes packing, input
layout and the ordered projection. These are isolated component
timings on MI210.

| Shape | Calls | A first | B second | B first | A second |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 × 3,072 | 36 | 8.077 | 2.222 | 2.220 | 8.077 |
| 3,072 × 4,096 | 36 | 9.610 | 2.260 | 2.267 | 9.717 |
| 12,288 × 3,072 | 4 | 24.147 | 6.272 | 6.272 | 24.149 |
| 3,072 × 12,288 | 4 | 25.157 | 6.633 | 6.626 | 25.143 |
| Weighted total | 80 | 833.948 | 212.972 | 213.124 | 837.752 |

With four 3,968 + 128 requests at a 512-token budget, 31 full steps
would expose 2,480 calls. The last mixed step has 48 rows and stays
on the original path. If every eligible call transfers and the time
is fully exposed, the differences sum to 19.25 and 19.36 seconds.
This estimate excludes effects from other kernels and allocation
lifetimes. It cannot be added to a measured recurrence improvement.

## Predeclared test

Use the [installed four-slot worker](https://github.com/n1024829/vllm-mi250/pull/271)
with the graph and wide projections enabled. Use one MI210 per
worker, TP1, 4K limit, scalar index, target only, prefix reuse off.
In the private B worker dispatch the original [panel helper](https://github.com/n1024829/vllm-mi250/blob/2366cf5/scripts/nano_cold_panels.py)
only on the four shapes above, signed truncation, no repetition,
no prefill tile and exactly 512 rows. Keep original calls for all
other shapes, tails and graph replay. Restore the original dispatcher
on exit.

Check all 80 sites against the actual loaded bank. Compare both FP32
results and BF16 output words with the unmodified ordered kernels.
Inspect the instructions for contraction and spills. Require unchanged
inputs and bank contents, the same state, histories, routes, token
IDs, scores and stops, untouched padding, safe cancellation, refill,
recovery and rollback. Recheck mixed prompt and decode rows explicitly.

For timing, first resolve the [budget](https://github.com/n1024829/vllm-mi250/issues/173),
the installed worker and the [chunk recurrence comparison](https://github.com/n1024829/vllm-mi250/issues/208).
Retain recurrence in both arms only if it passes. Run fresh A B B A
workers on one MI210. In each worker use both arrival orders, one
audit then three clean trials per order. Compare each adjacent pair
separately by arrival order. Require at least 5% lower median last
time to first token with separated ranges, at least 3% higher median
aggregate output rate, at most 5% regression for each user's median
first or final delivery or median worst gap, and at most 96 MiB extra
peak allocation in every comparison. Keep all defaults unchanged.
