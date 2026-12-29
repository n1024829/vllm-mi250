# Single-request Nano timing checks · 26 December 2026

For [#73](https://github.com/n1024829/vllm-mi250/issues/73), job 12321
at `6eed1f92579a98dac82b0e84cd299ce8d3a38cfe` completed in 12m10s
with exit 0:0. Ruff, wheel build, 928 CPU, 519 draft CPU and 332 runtime
CPU tests passed. The retry used Torch-first test imports after duplicate
LLVM registration in 12313.

- Image SHA-256: `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Wheel SHA-256: `04c6f60d601e3a9639182aca8c3b7f348617946d00c6b32f0e0052e2ca45654f`

The runtime trace ends the decode interval before the profiler's final
synchronization. The original profiling mode keeps its previous scope.
In a synthetic 40 µs step, device activity covers 22 µs and the union
of annotated host intervals covers 30 µs. Only 18 µs of host activity
falls outside device activity. Adding inclusive categories would count
overlapping waits and launches more than once.

A second synthetic step leaves 5 µs outside device activity, of which
only 3 µs coincide with recorded host work. The remaining gap is
unattributed. Neither value predicts a speedup.

The follow-up below covers the device comparison. See the separate
[placement measurements](2026-12-29-nano-host-placement.md) for helper
threads, inference placement and initialization.

## Device follow-up, 28 December 2026

[Job 12564](https://github.com/n1024829/vllm-mi250/blob/955aaa7/docs/research/2026-12-28-nano-scheduling-mi210.md)
at `9ee12bc` on one MI210 measured 24 clean trials of the fixed
English and code prompts in eager, graph, graph, eager order. Median
decode latency dropped from 175–177 ms to 76 ms per token. This was
the existing graph switch. It was disabled in the last process for
eager rollback. The study also captured eight independent diagnostics.

The earlier 12557 worker looked up the external request name in the
scheduler. In the successful worker, record the key returned by
`LLMEngine.add_request`, wait for a positive scheduled count for
that key, then verify every reply against the original external name.
The SHA-256 of the executed study script in the 12564 receipt is
`e400b6f1b41e3d4419fba90a71d4081fba5cdcac2d39166d3e0df5bf7a515522`.
The original launcher directory retains the earlier version.

All entries below are microseconds from the four runtime traces, one
per case and mode. Enqueue ends when the engine returns the request key.
The next interval ends after the first scheduler call granting tokens.
It includes instrumentation setup. The remaining columns describe a
later decode step, after three outputs, with eight further outputs
observed after that step. The replay interval includes body and head.

| Case | Enqueue | Return to admission | Schedule | Commit | Output wait | Metadata | Replay | Scalar | Sync |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Eager English | 352.05 | 274.60 | 131.74 | 92.68 | 47.79 | — | — | 4.19 | 2.79 |
| Eager code | 345.09 | 203.50 | 132.27 | 80.78 | 46.55 | — | — | 3.77 | 3.00 |
| Graph English | 823.73 | 178.36 | 104.38 | 49.69 | 43.12 | 897.96 | 19,337.60 | 109.62 | 84.53 |
| Graph code | 306.17 | 184.21 | 105.89 | 54.56 | 44.60 | 896.99 | 17,103.52 | 118.34 | 92.79 |

Intervals can overlap. Clip device activity to the annotated host
step and subtract its union once. Then subtract only annotated host
time outside that union. Device activity includes copies and fills.

| Case | Step | Device within step | Exposed host | Unattributed |
| --- | ---: | ---: | ---: | ---: |
| Eager English | 295,218.75 | 72,555.61 | 135.93 | 222,527.22 |
| Eager code | 293,487.04 | 71,528.59 | 136.04 | 221,822.42 |
| Graph English | 24,662.00 | 20,803.90 | 1,549.81 | 2,308.29 |
| Graph code | 22,554.73 | 18,743.30 | 1,509.61 | 2,301.82 |

The marked graph step ends before asynchronous work drains. The
graph kernel spans were 89.37 and 89.28 ms. Do not divide the exposed
host time by these spans or infer a speedup from profiled waits.
The scheduler call alone is too small to explain the observed gap.
The [earlier validation-read experiment](2026-12-25-nano-timings.md#transfer-and-admission-follow-up)
already reduced calls from 631 to 127 for less than 0.4% change in
median decode. Keep its default unchanged.

Runtime SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Wheel SHA-256 `601ee8c7b680dd9c89059ad75a210026d9b73f1f21d8ae6e6ea6e1cf81c7d896`.
Ordered 4K target, TP1, one slot, scalar index, 512-token chunk.
Prefix caching, speculation, optimized prefill and both fusions were off.
Fixed 64 outputs for clean timings. This comparison does not measure
C4 or MTP.

## Prompt metadata reuse, 29 December 2026

**Reject the snapshot.** In [the registered comparison](https://github.com/n1024829/vllm-mi250/issues/73)
the first-token saving had to reach 3% with disjoint ranges on both
inputs in both orders. It reached only 0.22–0.52%. Steady decode
changed by −0.057% to +0.038%. Peak allocation was unchanged. No
serving path retains the experiment.

Job 12642 used [8d898a7](https://github.com/n1024829/vllm-mi250/commit/8d898a72c6314ee6f2eda6e649a8acd986552917)
on one MI210 in 8 min 48 s. Use a single 4K TP1 slot, 512 batched
tokens, scalar index, original prefill and graph replay. Disable
prefix reuse, fusions and MTP. Only on the eager prompt in B, copy
the read-only state indices, query offsets and initial-state flags
once per shared metadata object per forward. A leaves the original
GPU fields in place. Keep token indices, state updates, the graph
and all kernel choices fixed.

Each of the five short controls shared four metadata objects across
32 recurrent layers. The audit saw 160 observations per field per
arm, all on the device in A and on CPU in B. The values matched.
Tokens, scores, stops, routes and initial and final recurrent and
residual records agreed. Recreate the graph for each period, check
natural stops, warm once per input, then alternate English and code
for three clean requests each with EOS ignored and 64 outputs.
Require 63 replays and at most 1% median decode loss, no extra peak
allocation and the first-token gate above. Remove the hook and
reinitialize the graph for the five rollback controls.

Values are medians (minimum–maximum). CPU measures process time
around generation, so concurrent threads may exceed elapsed time.
Decode divides 63 by the seconds from first output to completion.

| Arm | Input | First token ms | Tokens/s | Elapsed s | Process CPU ms | Peak bytes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A1 | English | 698.6038 (697.8818–699.2984) | 13.1389 (13.1388–13.1394) | 5.4935 (5.4926–5.4943) | 5611.5432 (5610.5689–5612.3027) | 57,296,191,488 |
| A1 | Code | 804.7224 (804.1415–804.9133) | 13.1400 (13.1356–13.1401) | 5.5994 (5.5993–5.6003) | 5720.2984 (5720.1175–5720.6680) | 57,296,197,632 |
| B1 | English | 697.0434 (697.0080–697.7050) | 13.1315 (13.1312–13.1317) | 5.4948 (5.4947–5.4952) | 5612.1977 (5611.0785–5612.9815) | 57,296,191,488 |
| B1 | Code | 802.1040 (801.8831–802.8071) | 13.1340 (13.1318–13.1352) | 5.5995 (5.5981–5.5996) | 5719.2060 (5718.2874–5719.4193) | 57,296,197,632 |
| B2 | English | 698.4536 (698.3338–699.9472) | 13.1379 (13.1353–13.1382) | 5.4947 (5.4936–5.4951) | 5611.5135 (5609.9068–5611.8008) | 57,296,191,488 |
| B2 | Code | 806.0139 (803.7239–806.3397) | 13.1394 (13.1360–13.1421) | 5.5998 (5.5997–5.6011) | 5719.3492 (5719.2138–5720.7097) | 57,296,197,632 |
| A2 | English | 702.1238 (699.9802–702.3110) | 13.1352 (13.1323–13.1368) | 5.4984 (5.4957–5.4996) | 5615.1565 (5612.7955–5617.0389) | 57,296,191,488 |
| A2 | Code | 808.6724 (808.1171–808.9032) | 13.1344 (13.1341–13.1383) | 5.6048 (5.6040–5.6052) | 5724.9874 (5723.9574–5725.1116) | 57,296,197,632 |

Use the runtime image above. Job 12642 wheel SHA-256
`2538052d9e4abd185fb9340cde77b50ac931a3dfd23dd6b9b54a997cf0d30df4`.

### Scope and rollback

The retained change is an optional runtime trace in the diagnostic
profiler. Ordinary generation does not enter the profiler. The
existing profiler still includes its synchronization in the original
window. The new mode separates that barrier so it cannot be mistaken
for engine output waiting. There is no scheduler or affinity change
in the plugin. Do not fork the upstream scheduler for the measured
104–106 µs call.

The rejected snapshot targeted one nonspeculative slot. It never
ran on four requests or MTP. Separate checks of the unchanged paths
include [four-slot job 12733](https://github.com/n1024829/vllm-mi250/pull/264)
with cancellation, refill and graph replay, and [native depth one
in 12852](https://github.com/n1024829/vllm-mi250/pull/276) with 37
verification rounds on both 64-output fixtures and fresh rollback.
These establish control behavior only. Neither measures a cross-mode
speed effect of the snapshot. The lower CPU pair used in 12852 is
a private measurement control, with all six worker masks verified.
