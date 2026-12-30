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

## Four simultaneous long prompts · 30 December 2026 UTC

**Retain signed panels at 512 rows for this profile.** The last user received
the first token in 149.32–150.25 seconds against 168.75–170.01 seconds.
Median savings of 18.53–20.41 seconds across matched comparisons are close
to the component estimate. Aggregate throughput rose by 9.91–11.82% and
peak allocation was unchanged. Users still experienced gaps of about
five seconds when another prompt was being processed.

MI210 job 12940 completed in 2h02m34s with exit 0:0 and no visible overlapping
allocation on the node. It used the pilot integration and image above,
checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` and wheel SHA256
`3413f455bea3ddf094d8402636d3e2b9dee698cfaedcb45b7d9d644d9b7e5177`.
The [512-token decision](https://github.com/n1024829/vllm-mi250/pull/273) and
[shared comparison](https://github.com/n1024829/vllm-mi250/pull/292)
selected chunk recurrence in both arms. Keep the 12746 and 256-token
failures. The plain wide worker comes from [#271](https://github.com/n1024829/vllm-mi250/pull/271).
The recurrent window and signed panel substitutions were private.

At TP1 without MTP or prefix reuse, submit four 3,968-token inputs together
and generate 128 tokens per user. F starts English, code, French, maths.
R reverses them. Lowercase a and b are the original panel controls. Only
x and y use signed panels. Compare a with x, then y with b. The final
fresh b worker restores the control. Each worker passed cancellation
and overlapping refill. During the excluded audit, each burst had 31 full
steps with 80 selected sites each, then 48 rows on the original path.
All 2,480 sites matched the expected bank and dispatch. Both arms covered
507,904 ordered updates in 1,120 chunks per burst. All 109 graph replays
per burst matched the expected schedule. The rate divides 512 generated
tokens by elapsed time through the last delivery, including prefill.

| Arrival | Launch | Worst gap | Output rate | Largest TTFT change | Largest finish change | Peak Δ MiB | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| forward | AB | -10.87% | +10.41% | -11.35% | -9.43% | +0.00 | pass |
| forward | BA | -11.12% | +11.23% | -11.70% | -10.10% | +0.00 | pass |
| reverse | AB | -10.24% | +9.91% | -10.98% | -9.02% | +0.00 | pass |
| reverse | BA | -11.37% | +11.82% | -12.01% | -10.31% | +0.00 | pass |

Three trials per arm. Times in seconds, rates in output tokens/s. Parentheses give the minimum and maximum. Memory columns report maxima.

| Run | Last TTFT | Worst gap | Elapsed | Output rate | Peak MiB | Reserved MiB | Mapped MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F 512a | 168.751 (168.704–168.818) | 5.689 (5.689–5.696) | 204.854 (204.793–204.893) | 2.499 (2.499–2.500) | 55223.30 | 55800.00 | 4702.00 |
| F 512x | 149.603 (149.560–149.608) | 5.071 (5.070–5.074) | 185.543 (185.459–185.552) | 2.759 (2.759–2.761) | 55223.30 | 55800.00 | 4702.00 |
| F 512y | 149.323 (149.311–149.606) | 5.069 (5.065–5.070) | 185.061 (185.044–185.324) | 2.767 (2.763–2.767) | 55223.30 | 55800.00 | 4702.00 |
| F 512b | 169.117 (169.090–169.124) | 5.703 (5.701–5.709) | 205.849 (205.715–205.862) | 2.487 (2.487–2.489) | 55223.30 | 55800.00 | 4702.00 |
| R 512a | 168.777 (168.702–168.821) | 5.690 (5.683–5.692) | 204.904 (204.823–204.941) | 2.499 (2.498–2.500) | 55143.30 | 55640.00 | 4702.00 |
| R 512x | 150.250 (149.882–150.463) | 5.107 (5.074–5.113) | 186.426 (186.208–187.214) | 2.746 (2.735–2.750) | 55143.30 | 55640.00 | 4702.00 |
| R 512y | 149.594 (149.572–149.668) | 5.073 (5.072–5.075) | 185.605 (185.567–185.654) | 2.759 (2.758–2.759) | 55143.30 | 55640.00 | 4702.00 |
| R 512b | 170.007 (169.860–170.115) | 5.723 (5.721–5.730) | 207.535 (207.440–207.716) | 2.467 (2.465–2.468) | 55143.30 | 55640.00 | 4702.00 |

Each gap column gives the median of the three per-burst statistics. The p99 uses the nearest rank.

| Run | User | TTFT | Finish | Decode | Median gap | p99 | Maximum |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F 512a | english | 45.629 (45.629–45.655) | 198.372 (198.321–198.434) | 0.831 (0.831–0.832) | 0.278 | 5.629 | 5.689 |
| F 512a | code | 89.436 (89.406–89.466) | 201.629 (201.573–201.680) | 1.132 (1.132–1.132) | 0.278 | 5.589 | 5.689 |
| F 512a | french | 133.776 (133.741–133.828) | 203.991 (203.934–204.036) | 1.809 (1.809–1.809) | 0.278 | 5.584 | 5.589 |
| F 512a | maths | 168.751 (168.704–168.818) | 204.854 (204.793–204.893) | 3.519 (3.518–3.520) | 0.278 | 0.563 | 1.140 |
| F 512x | english | 40.116 (40.101–40.118) | 179.130 (179.062–179.136) | 0.914 (0.913–0.914) | 0.277 | 5.007 | 5.071 |
| F 512x | code | 78.960 (78.943–78.971) | 182.379 (182.295–182.385) | 1.228 (1.228–1.229) | 0.277 | 4.971 | 5.071 |
| F 512x | french | 118.355 (118.335–118.373) | 184.701 (184.615–184.711) | 1.914 (1.914–1.916) | 0.277 | 4.968 | 4.971 |
| F 512x | maths | 149.603 (149.560–149.608) | 185.543 (185.459–185.552) | 3.534 (3.533–3.538) | 0.277 | 0.561 | 1.097 |
| F 512y | english | 40.039 (40.030–40.100) | 178.638 (178.633–178.924) | 0.916 (0.915–0.916) | 0.275 | 4.998 | 5.069 |
| F 512y | code | 78.818 (78.796–78.950) | 181.889 (181.871–182.159) | 1.232 (1.231–1.232) | 0.275 | 4.958 | 5.069 |
| F 512y | french | 118.152 (118.132–118.369) | 184.215 (184.198–184.484) | 1.922 (1.921–1.922) | 0.275 | 4.958 | 4.958 |
| F 512y | maths | 149.323 (149.311–149.606) | 185.061 (185.044–185.324) | 3.554 (3.554–3.556) | 0.275 | 0.557 | 1.089 |
| F 512b | english | 45.627 (45.625–45.654) | 198.825 (198.771–198.860) | 0.829 (0.829–0.829) | 0.278 | 5.634 | 5.703 |
| F 512b | code | 89.478 (89.463–89.487) | 202.414 (202.313–202.433) | 1.125 (1.124–1.126) | 0.278 | 5.609 | 5.703 |
| F 512b | french | 133.935 (133.914–133.952) | 204.998 (204.866–205.010) | 1.787 (1.786–1.791) | 0.278 | 5.607 | 5.609 |
| F 512b | maths | 169.117 (169.090–169.124) | 205.849 (205.715–205.862) | 3.457 (3.454–3.471) | 0.278 | 0.721 | 1.151 |
| R 512a | maths | 45.656 (45.636–45.663) | 198.409 (198.323–198.454) | 0.831 (0.831–0.832) | 0.277 | 5.629 | 5.690 |
| R 512a | french | 89.448 (89.427–89.479) | 201.681 (201.590–201.723) | 1.132 (1.131–1.132) | 0.277 | 5.590 | 5.690 |
| R 512a | code | 133.805 (133.743–133.827) | 204.043 (203.961–204.081) | 1.808 (1.808–1.809) | 0.277 | 5.585 | 5.590 |
| R 512a | english | 168.777 (168.702–168.821) | 204.904 (204.823–204.941) | 3.516 (3.515–3.516) | 0.277 | 0.565 | 1.162 |
| R 512x | maths | 40.220 (40.095–40.238) | 179.780 (179.304–180.078) | 0.910 (0.908–0.912) | 0.277 | 5.032 | 5.107 |
| R 512x | french | 79.268 (78.934–79.306) | 183.039 (182.964–183.750) | 1.221 (1.216–1.224) | 0.277 | 5.005 | 5.107 |
| R 512x | code | 118.934 (118.342–118.992) | 185.580 (185.364–186.368) | 1.889 (1.883–1.913) | 0.277 | 5.002 | 5.005 |
| R 512x | english | 150.250 (149.882–150.463) | 186.426 (186.208–187.214) | 3.475 (3.456–3.532) | 0.277 | 0.619 | 1.106 |
| R 512y | maths | 40.125 (40.110–40.133) | 179.180 (179.129–179.221) | 0.913 (0.913–0.914) | 0.277 | 5.011 | 5.073 |
| R 512y | french | 78.960 (78.948–79.015) | 182.437 (182.391–182.483) | 1.227 (1.227–1.228) | 0.277 | 4.970 | 5.073 |
| R 512y | code | 118.362 (118.350–118.449) | 184.761 (184.721–184.810) | 1.913 (1.913–1.914) | 0.277 | 4.968 | 4.970 |
| R 512y | english | 149.594 (149.572–149.668) | 185.605 (185.567–185.654) | 3.528 (3.527–3.529) | 0.277 | 0.563 | 1.095 |
| R 512b | maths | 45.907 (45.682–45.957) | 199.771 (199.663–199.943) | 0.825 (0.825–0.825) | 0.278 | 5.652 | 5.723 |
| R 512b | french | 89.908 (89.702–89.966) | 203.793 (203.684–203.968) | 1.114 (1.114–1.115) | 0.278 | 5.642 | 5.723 |
| R 512b | code | 134.562 (134.384–134.632) | 206.675 (206.579–206.853) | 1.759 (1.759–1.761) | 0.278 | 5.641 | 5.642 |
| R 512b | english | 170.007 (169.860–170.115) | 207.535 (207.440–207.716) | 3.380 (3.378–3.384) | 0.278 | 0.780 | 1.168 |

Intervals starting before the last first token count as overlap, including an interval ending at that token. Empty sets have no gap statistics.

| Run | User | Overlap n | Median | p99 | Maximum | Tail n | Median | p99 | Maximum |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F 512a | english | 24 | 5.511 | 5.689 | 5.689 | 103 | 0.278 | 0.563 | 1.140 |
| F 512a | code | 16 | 5.547 | 5.689 | 5.689 | 111 | 0.278 | 0.563 | 1.140 |
| F 512a | french | 8 | 5.580 | 5.589 | 5.589 | 119 | 0.278 | 0.563 | 1.140 |
| F 512a | maths | 0 | — | — | — | 127 | 0.278 | 0.563 | 1.140 |
| F 512x | english | 24 | 4.895 | 5.071 | 5.071 | 103 | 0.277 | 0.561 | 1.097 |
| F 512x | code | 16 | 4.929 | 5.071 | 5.071 | 111 | 0.277 | 0.561 | 1.097 |
| F 512x | french | 8 | 4.964 | 4.971 | 4.971 | 119 | 0.277 | 0.561 | 1.097 |
| F 512x | maths | 0 | — | — | — | 127 | 0.277 | 0.561 | 1.097 |
| F 512y | english | 24 | 4.889 | 5.069 | 5.069 | 103 | 0.275 | 0.557 | 1.089 |
| F 512y | code | 16 | 4.921 | 5.069 | 5.069 | 111 | 0.275 | 0.557 | 1.089 |
| F 512y | french | 8 | 4.956 | 4.958 | 4.958 | 119 | 0.275 | 0.557 | 1.089 |
| F 512y | maths | 0 | — | — | — | 127 | 0.275 | 0.557 | 1.089 |
| F 512b | english | 24 | 5.529 | 5.703 | 5.703 | 103 | 0.278 | 0.721 | 1.151 |
| F 512b | code | 16 | 5.563 | 5.703 | 5.703 | 111 | 0.278 | 0.721 | 1.151 |
| F 512b | french | 8 | 5.601 | 5.609 | 5.609 | 119 | 0.278 | 0.721 | 1.151 |
| F 512b | maths | 0 | — | — | — | 127 | 0.278 | 0.721 | 1.151 |
| R 512a | maths | 24 | 5.512 | 5.690 | 5.690 | 103 | 0.277 | 0.565 | 1.162 |
| R 512a | french | 16 | 5.548 | 5.690 | 5.690 | 111 | 0.277 | 0.565 | 1.162 |
| R 512a | code | 8 | 5.583 | 5.590 | 5.590 | 119 | 0.277 | 0.565 | 1.162 |
| R 512a | english | 0 | — | — | — | 127 | 0.277 | 0.565 | 1.162 |
| R 512x | maths | 24 | 4.927 | 5.107 | 5.107 | 103 | 0.277 | 0.619 | 1.106 |
| R 512x | french | 16 | 4.946 | 5.107 | 5.107 | 111 | 0.277 | 0.619 | 1.106 |
| R 512x | code | 8 | 4.997 | 5.005 | 5.005 | 119 | 0.277 | 0.619 | 1.106 |
| R 512x | english | 0 | — | — | — | 127 | 0.277 | 0.619 | 1.106 |
| R 512y | maths | 24 | 4.896 | 5.073 | 5.073 | 103 | 0.277 | 0.563 | 1.095 |
| R 512y | french | 16 | 4.926 | 5.073 | 5.073 | 111 | 0.277 | 0.563 | 1.095 |
| R 512y | code | 8 | 4.961 | 4.970 | 4.970 | 119 | 0.277 | 0.563 | 1.095 |
| R 512y | english | 0 | — | — | — | 127 | 0.277 | 0.563 | 1.095 |
| R 512b | maths | 24 | 5.550 | 5.723 | 5.723 | 103 | 0.278 | 0.780 | 1.168 |
| R 512b | french | 16 | 5.595 | 5.723 | 5.723 | 111 | 0.278 | 0.780 | 1.168 |
| R 512b | code | 8 | 5.635 | 5.642 | 5.642 | 119 | 0.278 | 0.780 | 1.168 |
| R 512b | english | 0 | — | — | — | 127 | 0.278 | 0.780 | 1.168 |
