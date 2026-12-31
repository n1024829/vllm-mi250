# Enable ordered chunk recurrence on the installed Nano four-slot graph

31 December 2026 UTC · [Issue #297](https://github.com/n1024829/vllm-mi250/issues/297)

**The installed option reproduced the [#208 measurement](2026-12-30-nano-four-recurrence.md).** It uses the original ordered chunk kernel on windows of 17–512 rows for a single request within a four-slot batch. Smaller windows and graph capture stay on the original path. This result measures agreement with an earlier experiment. The 39–42% throughput gain over scalar recurrence belongs to the original comparison in 12907.

## Configuration and rollback

Use [e6dff86](https://github.com/n1024829/vllm-mi250/commit/e6dff8654ab44247ee6475e16cbd2f0d64cacba0) on one MI210. Start with the [installed four-slot settings](2026-12-30-nano-installed-four.md) at TP1. Use 4,096 context, 512 scheduled tokens, eager fallback and scalar indexing. Disable prefix reuse, native MTP and sparse prefill. Set `VLLM_CDNA2_NANO_PREFILL_KERNEL=wide16_expert128_recurrent`. Restart with `wide16_expert128` for plain wide. See [model configuration](../models/mistral5-nano.md) for the other settings. Keep the 256-token failure from #173 and the register accounting failure in 12746.

## Installed checks

In 13036 use four fresh workers in order, plain wide, recurrent forward, recurrent reverse, plain wide rollback. Check both selector reads and the installed method. Each recurrent worker launched 32 chunks at each of widths 17, 31 and 448, plus 672 scalar calls. Both plain workers used 16,544 scalar calls. Match the frozen 12831.0 tokens, scores, stops, histories, state, routes and residuals. Verify padding, slot isolation, cancellation, refill and graph recovery. The chunk assembly matched the earlier wave64 kernel, with 256 ordinary registers, 14 accumulator registers, zero spills and no scratch. Peak allocation was 58,327,142,912 bytes in the measured pilot workers.

In 13057 use four fresh workers in the same control, candidate, candidate, control sequence. Submit all four 3,968-token prompts before stepping and request 128 output tokens each. Run forward and reverse arrival in each worker. Check dispatch, output, state, graph replays and refill. Cancel three requests during the recovery check and admit replacements while the survivor runs. Both installed recurrence workers executed 1,120 chunks per burst, covering 507,904 prompt updates in the audited schedule. The controls executed zero chunks. The final plain-wide worker restored the original execution.

For each matched 12907 recurrence cell require at least 95% of its aggregate throughput, at most 5% longer median last TTFT, worst gap, individual TTFT and individual completion, and at most 256 MiB higher peak allocation. Exclude the audit and warm-up from timing. All four comparisons passed. Gaps of more than five seconds remain during concurrent prefill.

## Reproduction against job 12907

Each change compares the installed recurrence with the same arrival and launch order of the earlier chunk worker. AB uses the first chunk worker and BA the second. The plain-wide workers provide fresh correctness and rollback checks. They have no timing rows in this run.

| Arrival | Launch | Last TTFT | Worst gap | Output rate | Largest TTFT change | Largest finish change | Peak Δ MiB | Checks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| forward | AB | +0.20% | +0.45% | +0.22% | +0.45% | +0.11% | +0.00 | pass |
| forward | BA | +0.01% | -0.01% | +0.08% | +0.01% | -0.08% | +0.00 | pass |
| reverse | AB | +0.37% | +0.36% | -0.74% | +0.37% | +0.74% | +0.00 | pass |
| reverse | BA | -0.14% | -0.18% | +0.22% | -0.14% | -0.22% | +0.00 | pass |

## Four simultaneous requests

Median (minimum–maximum) across three unscored bursts. The last TTFT is the wait until every request has a first token. The worst gap is the longest pause between successive tokens on any request. Aggregate rate divides all 512 output tokens by wall time including prefill. The Jain index uses the four individual decode rates. Peak allocation and reservation are maxima.

| Arrival | Launch | Run | Last TTFT s | Worst gap s | All done s | Output tokens/s | Jain index | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| forward | AB | 12907 | 168.77 (168.41–169.60) | 5.685 (5.675–5.728) | 205.49 (204.30–205.52) | 2.492 (2.491–2.506) | 0.753 (0.751–0.758) | 55223.30 | 55800.00 |
| forward | AB | installed | 169.11 (168.46–169.43) | 5.711 (5.679–5.725) | 205.05 (204.40–206.19) | 2.497 (2.483–2.505) | 0.753 (0.753–0.757) | 55223.30 | 55800.00 |
| forward | BA | 12907 | 168.63 (168.59–168.88) | 5.687 (5.679–5.690) | 204.43 (204.43–204.71) | 2.504 (2.501–2.505) | 0.752 (0.752–0.753) | 55223.30 | 55800.00 |
| forward | BA | installed | 168.65 (168.49–168.77) | 5.687 (5.684–5.692) | 204.28 (204.13–204.43) | 2.506 (2.505–2.508) | 0.751 (0.751–0.751) | 55223.30 | 55800.00 |
| reverse | AB | 12907 | 168.59 (168.51–168.74) | 5.685 (5.682–5.687) | 204.47 (204.42–204.64) | 2.504 (2.502–2.505) | 0.753 (0.753–0.753) | 55143.30 | 55640.00 |
| reverse | AB | installed | 169.22 (169.10–169.30) | 5.705 (5.700–5.707) | 205.99 (205.88–206.06) | 2.486 (2.485–2.487) | 0.758 (0.757–0.758) | 55143.30 | 55640.00 |
| reverse | BA | 12907 | 168.86 (168.74–168.98) | 5.693 (5.693–5.696) | 204.75 (204.62–204.84) | 2.501 (2.500–2.502) | 0.752 (0.752–0.753) | 55143.30 | 55640.00 |
| reverse | BA | installed | 168.63 (168.54–168.83) | 5.683 (5.681–5.690) | 204.30 (204.21–204.50) | 2.506 (2.504–2.507) | 0.751 (0.751–0.752) | 55143.30 | 55640.00 |

## Per-request results for the installed path

Times start at the common burst origin. Each individual decode rate divides 127 intervals by the time between first and last delivery. Changes use the corresponding median from 12907.

| Arrival | Launch | Request | First token s | Finish s | Decode tokens/s | TTFT change | Finish change |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| forward | AB | english | 45.67 (45.57–45.68) | 198.65 (197.99–199.04) | 0.830 (0.828–0.833) | +0.19% | +0.11% |
| forward | AB | code | 89.62 (89.28–89.64) | 201.86 (201.21–202.71) | 1.132 (1.123–1.135) | +0.37% | -0.10% |
| forward | AB | french | 134.16 (133.56–134.18) | 204.19 (203.54–205.33) | 1.814 (1.784–1.815) | +0.45% | -0.22% |
| forward | AB | maths | 169.11 (168.46–169.43) | 205.05 (204.40–206.19) | 3.534 (3.454–3.534) | +0.20% | -0.22% |
| forward | BA | english | 45.62 (45.59–45.63) | 197.96 (197.80–198.09) | 0.834 (0.833–0.834) | -0.04% | -0.08% |
| forward | BA | code | 89.39 (89.31–89.44) | 201.15 (201.00–201.29) | 1.136 (1.135–1.137) | -0.01% | -0.08% |
| forward | BA | french | 133.70 (133.59–133.78) | 203.44 (203.29–203.58) | 1.821 (1.819–1.822) | -0.00% | -0.08% |
| forward | BA | maths | 168.65 (168.49–168.77) | 204.28 (204.13–204.43) | 3.564 (3.561–3.565) | +0.01% | -0.08% |
| reverse | AB | maths | 45.60 (45.59–45.64) | 198.87 (198.75–198.93) | 0.829 (0.829–0.829) | -0.05% | +0.38% |
| reverse | AB | french | 89.49 (89.43–89.56) | 202.51 (202.40–202.59) | 1.124 (1.124–1.124) | +0.15% | +0.59% |
| reverse | AB | code | 133.99 (133.90–134.06) | 205.13 (205.02–205.20) | 1.785 (1.785–1.786) | +0.25% | +0.74% |
| reverse | AB | english | 169.22 (169.10–169.30) | 205.99 (205.88–206.06) | 3.454 (3.453–3.455) | +0.37% | +0.74% |
| reverse | BA | maths | 45.61 (45.58–45.69) | 197.95 (197.86–198.15) | 0.834 (0.833–0.834) | -0.17% | -0.23% |
| reverse | BA | french | 89.38 (89.33–89.51) | 201.16 (201.07–201.37) | 1.136 (1.135–1.137) | -0.15% | -0.22% |
| reverse | BA | code | 133.69 (133.62–133.86) | 203.46 (203.37–203.66) | 1.820 (1.820–1.821) | -0.15% | -0.22% |
| reverse | BA | english | 168.63 (168.54–168.83) | 204.30 (204.21–204.50) | 3.560 (3.560–3.561) | -0.14% | -0.22% |

## Build evidence

Both jobs completed 0:0. Wheel SHA-256 for 13036 was `2e0df22c7f7d7e88db293c4f21831353c69b5f752d5f7cf3bee5f8e7a4b76bd2` and for 13057 was `4c400480cd9f862786f08b64ff7fce73a1b0c559214b5db26643fb1ad30b8ad2`. The [#270 prerequisite](https://github.com/n1024829/vllm-mi250/pull/271) was already present on main. Applying the isolated change from 65313f5 to e6dff86 to main 59042f3 produced the same tree as the resolved integration before this report. That integration passed 132 targeted draft CPU tests and 19 runtime CPU tests. Device measurements above are from e6dff86.

All reported device runs used MI210 (gfx90a) and image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. The model runs used checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
