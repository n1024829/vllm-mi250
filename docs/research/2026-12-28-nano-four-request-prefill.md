# Mistral 5 Nano prefill with four concurrent requests on MI210

28 December 2026 · [Study #144](https://github.com/n1024829/vllm-mi250/issues/144)

**Keep the 16-token BF16 projections and streamed experts together
for the next scheduling experiment.** With four 3,968-token prompts
and 128 output tokens each, the last request received its first token
38.5–45.8 seconds sooner. All four paired comparisons passed. Median
time to that token fell from 290.1–294.9 to 249.1–251.8 seconds.
Maximum peak allocation across the trials stayed at 58,045,555,712 bytes.

The full burst finished 39.3–45.7 seconds sooner. Aggregate output
throughput increased by 13.7–16.0% across pairs, from 1.548–1.567 to
1.779–1.795 tokens/s. This measure includes all four prompts and the
time each request spent waiting. The single-request target-only decode
benchmark has a different denominator and workload.

The remaining delay matters for interactive use. In the first forward
pair, English started receiving tokens after 80.8 seconds on A and
69.7 seconds on B, yet averaged only 0.532 and 0.601 tokens/s after
that first token. The last request, maths, saw about 3.53 tokens/s
once it started. In the reverse order, English had the last turn.
The longest gap between consecutive deliveries on B was 8.53 seconds.
For gaps beginning after all four requests had started receiving
output, the maximum was 1.16 seconds. [Study #173](https://github.com/n1024829/vllm-mi250/issues/173)
will test whether halving the prompt budget reduces these stalls.

The measurements support this private combination at the tested
capacity. The serving configuration, precision and admission rules
remain unchanged. For rollback, discard the selector override and
restart the four-slot target with the original ordered kernels. The
final control used a fresh worker and verified the original outputs.

## Method and controls

The [#144 comparison](https://github.com/n1024829/vllm-mi250/issues/144)
uses the four-request graph from [#69](https://github.com/n1024829/vllm-mi250/pull/69)
with the prompt kernels from [#125](https://github.com/n1024829/vllm-mi250/pull/125).
A uses the original ordered kernels. B selects the `wide16_expert128`
geometry for the BF16 projections and packed experts. A private override
of `candidate.prefill_kernel` checked that the original selector returned
`off` before selecting the geometry in B. Each worker checked both
selector calls. The four-slot admission checks remained active. Both
arms kept attention and recurrent prefill optimisations disabled and
recorded zero calls through the separate fused prefill path.
The [later QKV geometry](https://github.com/n1024829/vllm-mi250/pull/167)
is a separate result.

One MI210, TP1, 4,096 positions per slot, four active slots, 512 batched
tokens and a scalar index. Graph replay was enabled. Prefix reuse and
MTP were disabled. Runtime image
SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Nano checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
Private integration `ac8d4983477c68c07f9cedd107989fe3cd1bc49b` combines
`406af9b`, `3019f37` and `b8cc593`. The timing, dispatch and state
harnesses are private. The policy and model kernel sources are linked
above. The [four-request controls](https://github.com/n1024829/vllm-mi250/blob/955aaa7/docs/research/2026-12-28-nano-four-request-mi210.md)
come from job 12555.

Job 12646, wheel `f938909efcfb7d0fb011c61d846e89952ea95abb37f32dfa801f4d2c62f2cc63`, tested
16, 17, 31 and 449 prompt tokens. Together these cross the 512-token
limit by one row. Both B orders matched A and the fresh A rollback
on all eight decisions per user, stops, scores, residuals, routes,
convolution history and recurrent state. Each B run issued 544 tiled
projection calls and 56 streamed expert calls, 28 for each expert
projection. A issued none of these calls. The observed B specializations reported zero spills. The solo and
joint state checks, three cancellations, refill and graph recovery from
128 to 2,048 and 2,048 to 4,096 after preemption passed.

Job 12697, wheel `2f87d17df479418af9d84747eeb39cdeee7fb7b326e917660e2c3eae39028921`, checked
four distinct 3,968-token inputs with 128 forced-length outputs each.
Each burst matched the retained IDs and stops and stayed within
0.10 nat per selected score. The graph body and vocabulary head each
replayed 102 times at width four and seven times at width one, in that
order. These timings include diagnostic hooks.

| Arrival | Arm | Last TTFT (s) | Worst gap (s) | Committed blocks | Mapped bytes |
| --- | --- | --- | --- | --- | --- |
| forward | A | 298.60 | 9.742 | 664 | 4,936,695,808 |
| forward | B | 264.12 | 8.760 | 663 | 4,930,404,352 |
| reverse | A | 298.20 | 9.754 | 664 | 4,936,695,808 |
| reverse | B | 266.94 | 8.748 | 663 | 4,930,404,352 |

The first offline audit expected exactly 664 committed blocks and failed.
At the same 0.94 memory policy, warm-up committed 664 for A and 663 for
B. The revised check reads each worker's measured block count and
requires scheduler capacity, worker commitment and physical bytes
(7,434,240 bytes per block rounded up together to 2 MiB) to agree.
The allocation difference alone cannot establish a memory gain.

## Decision rule

Within each arrival order, pair 1 compares A1 with B1 and pair 2
compares B2 with A2.
The study required at least 10% lower median last TTFT, no regression
in any user’s median TTFT and at most 5% median regressions in elapsed time,
individual completion time and individual decode throughput. Maximum
peak allocation can increase by at most 256 MiB in any pair. All four
comparisons must pass.

The arrival order is English, code, French, maths or its reverse.
These names identify prefixes of synthetic histories. Submit all four
requests before the first step. Cold-start each burst with the graph
invalidated and caches reset. Compute first delivery and completion
from submission, each user's decode rate as 127 divided by its own
post-first-token interval, and aggregate rate as 512 divided by time
to the final delivery. Waiting behind the other prompts affects those
metrics. Each delivered sequence contributes 127 gaps.

## Timing

Job 12709, wheel `9822646fd2433e07515bd6c5861f1cc765377f0c3fa3a60f2d98b88dce770f30`, used four fresh workers
in A1, B1, B2, A2 order. Each worker ran three uninstrumented bursts
per arrival order. All 24 bursts checked outputs, stops and scores,
and each counted 109 graph replays. Short refill passed after each
order. A2 restored the original kernels. TTFT spread measures the
difference between the first and last users’ first tokens in one burst. Times and rates are medians
(min–max). Memory and gap maxima are across all three repeats. The
steady gap includes only intervals beginning after every user has a
first token. Jain's index measures equality of rates, reaching one
when all four are equal.

### Aggregate

| Arrival | Arm | Last TTFT (s) | TTFT spread (s) | Completion (s) | Tokens/s |
| --- | --- | --- | --- | --- | --- |
| forward | A1 | 290.061 (289.237–292.197) | 209.223 (208.545–209.384) | 326.754 (325.111–328.104) | 1.567 (1.560–1.575) |
| forward | B1 | 251.522 (251.092–251.587) | 181.824 (181.377–181.837) | 287.468 (287.048–287.516) | 1.781 (1.781–1.784) |
| forward | B2 | 249.087 (248.220–249.160) | 180.266 (179.462–180.276) | 285.170 (284.251–285.212) | 1.795 (1.795–1.801) |
| forward | A2 | 294.913 (291.125–298.509) | 211.505 (209.918–215.104) | 330.839 (327.080–335.194) | 1.548 (1.527–1.565) |
| reverse | A1 | 290.442 (290.228–296.250) | 209.501 (209.277–212.905) | 327.205 (326.178–332.161) | 1.565 (1.541–1.570) |
| reverse | B1 | 251.847 (251.839–254.708) | 182.024 (182.021–184.807) | 287.822 (287.780–291.479) | 1.779 (1.757–1.779) |
| reverse | B2 | 249.583 (249.560–250.475) | 180.497 (180.446–181.235) | 285.707 (285.614–286.610) | 1.792 (1.786–1.793) |
| reverse | A2 | 292.212 (291.718–293.392) | 210.605 (210.254–211.825) | 328.228 (327.701–329.432) | 1.560 (1.554–1.562) |

### Per request

| Arrival | Arm | Prefix | TTFT (s) | Decode (tokens/s) | Completion (s) |
| --- | --- | --- | --- | --- | --- |
| forward | A1 | English | 80.838 (80.692–82.812) | 0.532 (0.532–0.534) | 319.610 (318.711–321.721) |
| forward | A1 | Code | 155.797 (155.493–157.895) | 0.760 (0.758–0.763) | 323.253 (321.922–324.924) |
| forward | A1 | French | 231.153 (230.739–233.500) | 1.355 (1.341–1.358) | 325.890 (324.253–327.247) |
| forward | A1 | Maths | 290.061 (289.237–292.197) | 3.537 (3.461–3.540) | 326.754 (325.111–328.104) |
| forward | B1 | English | 69.714 (69.698–69.751) | 0.601 (0.601–0.602) | 281.045 (280.639–281.082) |
| forward | B1 | Code | 134.841 (134.704–134.922) | 0.850 (0.850–0.851) | 284.281 (283.869–284.327) |
| forward | B1 | French | 200.367 (200.135–200.475) | 1.473 (1.472–1.476) | 286.618 (286.199–286.666) |
| forward | B1 | Maths | 251.522 (251.092–251.587) | 3.533 (3.532–3.535) | 287.468 (287.048–287.516) |
| forward | B2 | English | 68.821 (68.758–68.884) | 0.605 (0.605–0.607) | 278.709 (277.828–278.767) |
| forward | B2 | Code | 133.278 (133.049–133.329) | 0.854 (0.854–0.858) | 281.953 (281.056–282.007) |
| forward | B2 | French | 198.365 (197.729–198.396) | 1.478 (1.477–1.482) | 284.315 (283.397–284.355) |
| forward | B2 | Maths | 249.087 (248.220–249.160) | 3.523 (3.520–3.525) | 285.170 (284.251–285.212) |
| forward | A2 | English | 83.406 (81.207–83.409) | 0.527 (0.519–0.530) | 324.439 (320.669–328.127) |
| forward | A2 | Code | 160.381 (156.595–160.545) | 0.759 (0.742–0.759) | 327.644 (323.887–331.725) |
| forward | A2 | French | 236.068 (232.320–238.108) | 1.352 (1.320–1.352) | 329.985 (326.226–334.336) |
| forward | A2 | Maths | 294.913 (291.125–298.509) | 3.532 (3.462–3.535) | 330.839 (327.080–335.194) |
| reverse | A1 | English | 290.442 (290.228–296.250) | 3.533 (3.455–3.536) | 327.205 (326.178–332.161) |
| reverse | A1 | Code | 231.668 (231.532–237.610) | 1.354 (1.341–1.356) | 326.339 (325.318–331.302) |
| reverse | A1 | French | 156.126 (156.035–160.307) | 0.758 (0.753–0.761) | 323.681 (322.967–328.958) |
| reverse | A1 | Maths | 80.951 (80.940–83.345) | 0.531 (0.524–0.532) | 320.023 (319.735–325.737) |
| reverse | B1 | English | 251.847 (251.839–254.708) | 3.530 (3.454–3.534) | 287.822 (287.780–291.479) |
| reverse | B1 | Code | 200.674 (200.660–201.884) | 1.472 (1.431–1.472) | 286.972 (286.930–290.623) |
| reverse | B1 | French | 135.056 (135.040–135.231) | 0.849 (0.831–0.849) | 284.619 (284.588–287.988) |
| reverse | B1 | Maths | 69.826 (69.815–69.901) | 0.600 (0.592–0.600) | 281.361 (281.343–284.282) |
| reverse | B2 | English | 249.583 (249.560–250.475) | 3.516 (3.515–3.523) | 285.707 (285.614–286.610) |
| reverse | B2 | Code | 198.835 (198.813–199.485) | 1.477 (1.472–1.478) | 284.846 (284.757–285.753) |
| reverse | B2 | French | 133.736 (133.732–134.119) | 0.854 (0.851–0.854) | 282.476 (282.418–283.378) |
| reverse | B2 | Maths | 69.114 (69.086–69.240) | 0.604 (0.602–0.605) | 279.212 (279.184–280.113) |
| reverse | A2 | English | 292.212 (291.718–293.392) | 3.526 (3.524–3.530) | 328.228 (327.701–329.432) |
| reverse | A2 | Code | 233.251 (232.797–234.325) | 1.349 (1.348–1.350) | 327.373 (326.845–328.573) |
| reverse | A2 | French | 157.262 (156.919–158.243) | 0.757 (0.756–0.758) | 325.012 (324.492–326.213) |
| reverse | A2 | Maths | 81.567 (81.465–81.607) | 0.529 (0.526–0.530) | 321.780 (321.266–322.972) |

### Delivery gaps

| Arrival | Arm | Jain index of decode rates | Worst gap (s) | Worst after all started (s) |
| --- | --- | --- | --- | --- |
| forward | A1 | 0.6294 (0.6287–0.6340) | 9.6402 | 1.1561 |
| forward | B1 | 0.6623 (0.6623–0.6631) | 8.2774 | 1.1341 |
| forward | B2 | 0.6652 (0.6649–0.6660) | 8.2114 | 1.1571 |
| forward | A2 | 0.6277 (0.6275–0.6285) | 9.7696 | 1.1320 |
| reverse | A1 | 0.6291 (0.6265–0.6345) | 9.7438 | 1.1481 |
| reverse | B1 | 0.6623 (0.6621–0.6625) | 8.5253 | 1.1393 |
| reverse | B2 | 0.6649 (0.6643–0.6653) | 8.2546 | 1.1596 |
| reverse | A2 | 0.6282 (0.6277–0.6283) | 9.6970 | 1.1288 |

### Memory

All quantities except the block count are in bytes.

| Arrival | Arm | Blocks | Mapped | Peak allocated | Peak reserved | Minimum free |
| --- | --- | --- | --- | --- | --- | --- |
| forward | A1 | 664 | 4,936,695,808 | 58,045,555,712 | 58,651,049,984 | 4,926,210,048 |
| forward | B1 | 663 | 4,930,404,352 | 58,045,555,712 | 58,651,049,984 | 4,917,821,440 |
| forward | B2 | 663 | 4,930,404,352 | 58,045,555,712 | 58,651,049,984 | 4,917,821,440 |
| forward | A2 | 664 | 4,936,695,808 | 58,045,555,712 | 58,651,049,984 | 4,926,210,048 |
| reverse | A1 | 664 | 4,936,695,808 | 58,045,555,712 | 58,653,147,136 | 4,372,561,920 |
| reverse | B1 | 663 | 4,930,404,352 | 58,045,555,712 | 58,653,147,136 | 4,362,076,160 |
| reverse | B2 | 663 | 4,930,404,352 | 58,045,555,712 | 58,653,147,136 | 4,362,076,160 |
| reverse | A2 | 664 | 4,936,695,808 | 58,045,555,712 | 58,653,147,136 | 4,372,561,920 |

### Acceptance

| Arrival | Pair | Last TTFT reduction | Result |
| --- | --- | --- | --- |
| forward | 1 | 13.29% | pass |
| forward | 2 | 15.54% | pass |
| reverse | 1 | 13.29% | pass |
| reverse | 2 | 14.59% | pass |

## Scope of the evidence

The three jobs completed on one MI210 each in the MI210 partition. Slurm accounting showed
no overlapping allocation on the same host during any of them.
The 24 timing bursts checked 12,288 decisions against the same solo
controls. Each of the four paired comparisons used three bursts per
arm. Their ranges describe those observations. Fresh workers and a
single device limit what the data can say about variation across
restarts and hosts.

A source comparison with `73d7637` found the same ordered projection,
expert, isolation and graph implementations. With the opt-in long
context profile unset, the newer context guard resolves to the same
4,096 positions. The additional timing fields in the newer runner do
not enter these measurements. Any future serving integration needs
its own qualification, including dispatch and rollback.
