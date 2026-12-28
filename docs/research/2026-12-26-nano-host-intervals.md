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

Device qualification remains open. Compare single-request English and
code runs with fixed kernels and output lengths, recording first-token
latency separately. Use unprofiled eager and graph runs in both orders
for timing. Use traces to investigate gaps and preserve the original
profiling mode as the control.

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
| Graph code | 306.17 | 184.20 | 105.89 | 54.56 | 44.60 | 896.99 | 17,103.52 | 118.34 | 92.79 |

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
