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

## Device parity on mixed batches

**The 512-row substitution passed the correctness screen.** MI210 job
12896 finished in 21m32s on 29 December 2026 UTC. Two independent
TP1 steps ran on different MI210s in the same allocation. Both used
the installed four-slot worker at 7d03ed6 and the original signed
panel helper, integration `32482cb7a779069be149f4ace3068e10b103b1f4`.
One step ran base forward and chunk reverse, then base rollback.
The other ran chunk forward and base reverse, then chunk rollback.
Each rollback used a fresh process with the substitution disabled.

- The archived mixed case matched at all 80 sites in both arrival
  orders and both recurrence settings. One full step covers
  163,577,856 projection outputs. Both FP32 and BF16 words matched.
  The eight compiled profiles matched the earlier evidence with
  zero spills. The bank and input checks passed.
- In the additional forward workload the first 512 rows split as
  16, 17, 31 and 448 prompt tokens. The next step combined three
  live decode rows with 509 prompt tokens from the fourth request.
  Signed and ordered workers agreed on the batches, intermediate
  results and delivered answers in both recurrence settings.
- Serial and concurrent states, padding, three cancellations,
  overlapping refill, transitions across 128, 2,048 and 4,096
  and forced recovery passed. Each of the four enabled workers
  peaked at 58,327,142,912 bytes. The two rollbacks matched
  the frozen histories. The allocation, batch and both steps
  exited cleanly.

Image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Both steps built wheel SHA256 `76a15e1b69638fc8148e54644d1eae3920112d343acb77494adfd5b7d9b613b4`.
The original [panel helper](../../scripts/nano_cold_panels.py) now
on main matches the tested version byte for byte.

No timing claim follows from this screen. The installed control and
chunk recurrence decision must pass through the shared #208 and
#270 comparison before the long timing run.
