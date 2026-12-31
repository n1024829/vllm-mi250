# Chunking ordered recurrence during four simultaneous Nano prompts

**Retain chunk recurrence for four-request prefill experiments.** The last first token arrived in 168.59–168.86 s against 248.30–255.46 s on the installed control. Total throughput improved 39.00–42.30%. The longest gap fell from 8.16–8.46 s to 5.69 s. Users still wait several seconds between tokens during overlapping prefill.

## Scope and dispatch

[Issue #208](https://github.com/n1024829/vllm-mi250/issues/208) estimated that saving 49 μs per scalar prompt update could remove about 25 seconds. Keep the existing ordered weights, convolution, scheduler, projection tile and streamed experts. Scope the change to the active ordered bank. Outside graph capture, for one request's contiguous GDP window of 17–512 rows only, call `Tables.window` with `prefill=prefill.recurrent_chunk`. Delegate every other window to the original bound method. Restore the original method on exit. This is a private experiment using the existing kernels. No serving changes.

The full dispatch audit covered 507,904 prompt updates per burst (four inputs × 3,968 rows × 32 layers) in 1,120 chunk calls. This replaces 506,784 launches of the recurrence update. The 79.66–86.69 s reduction to the last first token corresponds to about 157–171 μs per original prompt update. It includes all downstream effects in the burst and does not measure isolated kernel latency.

## Correctness and earlier failure

- Job 12746 reached the intended dispatch, then the private checker incorrectly treated the combined register count as a vector-only count. It stopped before candidate parity. Keep this failure. Split the resource check by register class and require the previous assembly digest. The corrected parser rejected 33 corruptions.
- Step 12831.0 on 29 December used [73d7637](https://github.com/n1024829/vllm-mi250/commit/73d7637), the same image as below and wheel SHA256 `4a552cef2edafd7d9099ca129952d43fe1c25a6acb5789f6c4760b99e2e4cc86`. The 16/17/31/449 mix reduced 16,544 scalar calls to 672 scalar calls and 96 chunk calls (32 each at 17, 31 and 448). Both candidate workers used wave64 with 256 vector and 14 accumulator registers, zero shared bytes, scratch or reported spills. All widths matched assembly SHA256 `b022ad0f4af17ad52e2a1d6075b0ecd3ca57f75b6f48ed2e3af39d961813cc14`.
- The reference, candidates and fresh rollback matched histories, state, routes, residuals, IDs, scores and stops. Verify convolution, padding and slot isolation, cancel three requests, refill, test both graph transitions and verify recovery. The three full screens peaked at 58,327,142,912 bytes. Rollback restored the original scalar count.

## Full 4K bursts

Job 12907 on 30 December 2026 UTC used [7d03ed6](https://github.com/n1024829/vllm-mi250/commit/7d03ed6) on one MI210 at TP1. Slurm recorded exit code zero in 2h28m50s and no visible overlapping allocations. Use image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, wheel SHA256 `82e9ff367dcb50acc613cfd80a56a8848fdcc641146932ba6f5f2eb8d73f3ea1` and checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.

Set `VLLM_CDNA2_NANO_PREFILL_KERNEL=wide16_expert128` explicitly. Enable the four-slot 4K graph, eager fallback and scalar indexing. Use 512 scheduled tokens and no prefix reuse, native MTP or sparse prefill. The [256-token candidate](https://github.com/n1024829/vllm-mi250/pull/273) failed three comparisons. Submit four distinct 3,968-token inputs simultaneously in English, code, French, maths order (F) and the reverse (R). Require 128 outputs each. Audit dispatch on warm-up, then measure three clean bursts per order. The output rate divides 512 by elapsed time through the last completion, including prompt processing. Per-user decode counts the 127 intervals after each user's first output.

Run fresh workers 512a, 512x, 512y, 512b. The first and last are unchanged installed controls, shared with [#270](https://github.com/n1024829/vllm-mi250/pull/271). The middle two enable chunk recurrence. Compare a with x (AB) and b with y (BA). Check graph behaviour, state and cancellation with refill in each worker. The last worker restores unmodified installed dispatch. Peak allocation fell by 133.26 MiB in each comparison.

The last-TTFT ranges separated and all four median improvements exceeded the required 10%. No user's median first token or completion regressed. The largest user change is the least favourable signed percentage. The 5% regression checks on gaps and rate and the 256 MiB additional peak bound passed.

| Arrival | Launch | Worst gap | Output rate | Largest TTFT change | Largest finish change | Peak Δ MiB | Rejected checks |
| --- | --- | --- | --- | --- | --- | --- | --- |
| forward | AB | -32.41% | +41.69% | -33.93% | -29.43% | -133.26 | pass |
| forward | BA | -30.29% | +39.00% | -32.08% | -28.06% | -133.26 | pass |
| reverse | AB | -32.77% | +42.30% | -33.70% | -29.73% | -133.26 | pass |
| reverse | BA | -30.42% | +39.20% | -32.22% | -28.16% | -133.26 | pass |


Three trials per arm. Times in seconds, rates in output tokens/s. Parentheses give the minimum and maximum. Memory columns report maxima.

| Run | Last TTFT | Worst gap | Elapsed | Output rate | Peak MiB | Reserved MiB | Mapped MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F 512a | 255.461 (250.669–257.508) | 8.412 (8.227–8.435) | 291.171 (286.407–294.083) | 1.758 (1.741–1.788) | 55356.56 | 55934.00 | 4702.00 |
| F 512x | 168.772 (168.409–169.602) | 5.685 (5.675–5.728) | 205.492 (204.299–205.522) | 2.492 (2.491–2.506) | 55223.30 | 55800.00 | 4702.00 |
| F 512y | 168.634 (168.593–168.881) | 5.687 (5.679–5.690) | 204.433 (204.431–204.707) | 2.504 (2.501–2.505) | 55223.30 | 55800.00 | 4702.00 |
| F 512b | 248.296 (247.991–248.832) | 8.159 (8.144–8.173) | 284.163 (283.859–284.700) | 1.802 (1.798–1.804) | 55356.56 | 55934.00 | 4702.00 |
| R 512a | 254.278 (250.500–258.116) | 8.456 (8.207–8.474) | 290.963 (286.220–294.835) | 1.760 (1.737–1.789) | 55276.56 | 55774.00 | 4702.00 |
| R 512x | 168.589 (168.509–168.738) | 5.685 (5.682–5.687) | 204.467 (204.418–204.636) | 2.504 (2.502–2.505) | 55143.30 | 55640.00 | 4702.00 |
| R 512y | 168.859 (168.742–168.981) | 5.693 (5.693–5.696) | 204.746 (204.618–204.837) | 2.501 (2.500–2.502) | 55143.30 | 55640.00 | 4702.00 |
| R 512b | 249.122 (249.078–249.294) | 8.183 (8.181–8.184) | 285.017 (284.967–285.182) | 1.796 (1.795–1.797) | 55276.56 | 55774.00 | 4702.00 |

Each gap column gives the median of the three per-burst statistics. The p99 uses the nearest rank.

| Run | User | TTFT | Finish | Decode | Median gap | p99 | Maximum |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F 512a | english | 71.605 (69.517–71.749) | 284.809 (280.029–286.945) | 0.596 (0.590–0.603) | 0.275 | 8.402 | 8.412 |
| F 512a | code | 138.194 (134.450–138.571) | 288.013 (283.245–290.608) | 0.850 (0.833–0.854) | 0.275 | 8.402 | 8.412 |
| F 512a | french | 204.713 (199.766–205.209) | 290.324 (285.560–293.229) | 1.480 (1.443–1.483) | 0.275 | 8.220 | 8.224 |
| F 512a | maths | 255.461 (250.669–257.508) | 291.171 (286.407–294.083) | 3.554 (3.472–3.556) | 0.275 | 0.557 | 1.107 |
| F 512x | english | 45.585 (45.569–45.732) | 198.431 (197.935–199.139) | 0.831 (0.828–0.834) | 0.277 | 5.614 | 5.685 |
| F 512x | code | 89.287 (89.279–89.714) | 202.060 (201.146–202.341) | 1.128 (1.126–1.135) | 0.277 | 5.614 | 5.685 |
| F 512x | french | 133.564 (133.513–134.303) | 204.643 (203.451–204.664) | 1.806 (1.786–1.816) | 0.277 | 5.612 | 5.614 |
| F 512x | maths | 168.772 (168.409–169.602) | 205.492 (204.299–205.522) | 3.539 (3.456–3.539) | 0.277 | 0.556 | 1.107 |
| F 512y | english | 45.639 (45.599–45.678) | 198.123 (198.089–198.382) | 0.833 (0.832–0.833) | 0.277 | 5.623 | 5.687 |
| F 512y | code | 89.403 (89.367–89.522) | 201.303 (201.287–201.570) | 1.135 (1.133–1.135) | 0.277 | 5.580 | 5.687 |
| F 512y | french | 133.704 (133.664–133.916) | 203.590 (203.584–203.861) | 1.816 (1.816–1.817) | 0.277 | 5.579 | 5.580 |
| F 512y | maths | 168.634 (168.593–168.881) | 204.433 (204.431–204.707) | 3.545 (3.544–3.548) | 0.277 | 0.554 | 1.091 |
| F 512b | english | 68.808 (68.688–68.901) | 277.835 (277.538–278.367) | 0.608 (0.606–0.608) | 0.278 | 8.155 | 8.159 |
| F 512b | code | 133.097 (132.927–133.349) | 281.030 (280.727–281.563) | 0.859 (0.857–0.859) | 0.278 | 8.155 | 8.159 |
| F 512b | french | 197.788 (197.566–198.219) | 283.321 (283.015–283.857) | 1.485 (1.483–1.486) | 0.278 | 8.155 | 8.159 |
| F 512b | maths | 248.296 (247.991–248.832) | 284.163 (283.859–284.700) | 3.541 (3.541–3.541) | 0.278 | 0.554 | 1.076 |
| R 512a | maths | 69.500 (69.357–71.799) | 283.884 (279.853–287.744) | 0.592 (0.588–0.604) | 0.277 | 8.434 | 8.456 |
| R 512a | french | 135.105 (134.472–138.471) | 287.516 (283.070–291.383) | 0.833 (0.831–0.855) | 0.277 | 8.434 | 8.456 |
| R 512a | code | 202.009 (199.833–205.637) | 290.115 (285.376–293.982) | 1.441 (1.438–1.485) | 0.277 | 8.434 | 8.456 |
| R 512a | english | 254.278 (250.500–258.116) | 290.963 (286.220–294.835) | 3.462 (3.459–3.555) | 0.277 | 0.618 | 1.115 |
| R 512x | maths | 45.629 (45.611–45.650) | 198.109 (198.062–198.276) | 0.833 (0.832–0.833) | 0.277 | 5.620 | 5.685 |
| R 512x | french | 89.361 (89.331–89.444) | 201.326 (201.277–201.494) | 1.134 (1.133–1.134) | 0.277 | 5.589 | 5.685 |
| R 512x | code | 133.650 (133.603–133.785) | 203.623 (203.574–203.792) | 1.815 (1.814–1.815) | 0.277 | 5.584 | 5.589 |
| R 512x | english | 168.589 (168.509–168.738) | 204.467 (204.418–204.636) | 3.538 (3.537–3.540) | 0.277 | 0.557 | 1.086 |
| R 512y | maths | 45.686 (45.652–45.722) | 198.407 (198.271–198.488) | 0.832 (0.831–0.832) | 0.277 | 5.638 | 5.693 |
| R 512y | french | 89.516 (89.467–89.580) | 201.611 (201.478–201.697) | 1.133 (1.133–1.134) | 0.277 | 5.590 | 5.693 |
| R 512y | code | 133.891 (133.806–133.980) | 203.902 (203.772–203.993) | 1.814 (1.814–1.815) | 0.277 | 5.588 | 5.590 |
| R 512y | english | 168.859 (168.742–168.981) | 204.746 (204.618–204.837) | 3.540 (3.539–3.542) | 0.277 | 0.557 | 1.089 |
| R 512b | maths | 69.027 (69.023–69.122) | 278.670 (278.625–278.837) | 0.606 (0.606–0.606) | 0.278 | 8.180 | 8.183 |
| R 512b | french | 133.521 (133.513–133.699) | 281.882 (281.834–282.048) | 0.856 (0.856–0.856) | 0.278 | 8.180 | 8.183 |
| R 512b | code | 198.466 (198.439–198.637) | 284.175 (284.125–284.340) | 1.482 (1.482–1.482) | 0.278 | 8.180 | 8.183 |
| R 512b | english | 249.122 (249.078–249.294) | 285.017 (284.967–285.182) | 3.539 (3.538–3.539) | 0.278 | 0.557 | 1.076 |

Intervals starting before the last first token count as overlap, including an interval ending at that token. Empty sets have no gap statistics.

| Run | User | Overlap n | Median | p99 | Maximum | Tail n | Median | p99 | Maximum |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| F 512a | english | 24 | 8.266 | 8.412 | 8.412 | 103 | 0.275 | 0.557 | 1.107 |
| F 512a | code | 16 | 8.182 | 8.412 | 8.412 | 111 | 0.275 | 0.557 | 1.107 |
| F 512a | french | 8 | 8.209 | 8.224 | 8.224 | 119 | 0.275 | 0.557 | 1.107 |
| F 512a | maths | 0 | — | — | — | 127 | 0.275 | 0.557 | 1.107 |
| F 512x | english | 24 | 5.504 | 5.685 | 5.685 | 103 | 0.277 | 0.556 | 1.107 |
| F 512x | code | 16 | 5.536 | 5.685 | 5.685 | 111 | 0.277 | 0.556 | 1.107 |
| F 512x | french | 8 | 5.607 | 5.614 | 5.614 | 119 | 0.277 | 0.556 | 1.107 |
| F 512x | maths | 0 | — | — | — | 127 | 0.277 | 0.556 | 1.107 |
| F 512y | english | 24 | 5.510 | 5.687 | 5.687 | 103 | 0.277 | 0.554 | 1.091 |
| F 512y | code | 16 | 5.538 | 5.687 | 5.687 | 111 | 0.277 | 0.554 | 1.091 |
| F 512y | french | 8 | 5.576 | 5.580 | 5.580 | 119 | 0.277 | 0.554 | 1.091 |
| F 512y | maths | 0 | — | — | — | 127 | 0.277 | 0.554 | 1.091 |
| F 512b | english | 24 | 8.069 | 8.159 | 8.159 | 103 | 0.278 | 0.554 | 1.076 |
| F 512b | code | 16 | 8.098 | 8.159 | 8.159 | 111 | 0.278 | 0.554 | 1.076 |
| F 512b | french | 8 | 8.143 | 8.159 | 8.159 | 119 | 0.278 | 0.554 | 1.076 |
| F 512b | maths | 0 | — | — | — | 127 | 0.278 | 0.554 | 1.076 |
| R 512a | maths | 24 | 8.344 | 8.456 | 8.456 | 103 | 0.277 | 0.618 | 1.115 |
| R 512a | french | 16 | 8.372 | 8.456 | 8.456 | 111 | 0.277 | 0.618 | 1.115 |
| R 512a | code | 8 | 8.413 | 8.456 | 8.456 | 119 | 0.277 | 0.618 | 1.115 |
| R 512a | english | 0 | — | — | — | 127 | 0.277 | 0.618 | 1.115 |
| R 512x | maths | 24 | 5.505 | 5.685 | 5.685 | 103 | 0.277 | 0.557 | 1.086 |
| R 512x | french | 16 | 5.541 | 5.685 | 5.685 | 111 | 0.277 | 0.557 | 1.086 |
| R 512x | code | 8 | 5.580 | 5.589 | 5.589 | 119 | 0.277 | 0.557 | 1.086 |
| R 512x | english | 0 | — | — | — | 127 | 0.277 | 0.557 | 1.086 |
| R 512y | maths | 24 | 5.518 | 5.693 | 5.693 | 103 | 0.277 | 0.557 | 1.089 |
| R 512y | french | 16 | 5.550 | 5.693 | 5.693 | 111 | 0.277 | 0.557 | 1.089 |
| R 512y | code | 8 | 5.583 | 5.590 | 5.590 | 119 | 0.277 | 0.557 | 1.089 |
| R 512y | english | 0 | — | — | — | 127 | 0.277 | 0.557 | 1.089 |
| R 512b | maths | 24 | 8.100 | 8.183 | 8.183 | 103 | 0.278 | 0.557 | 1.076 |
| R 512b | french | 16 | 8.129 | 8.183 | 8.183 | 111 | 0.278 | 0.557 | 1.076 |
| R 512b | code | 8 | 8.171 | 8.183 | 8.183 | 119 | 0.278 | 0.557 | 1.076 |
| R 512b | english | 0 | — | — | — | 127 | 0.278 | 0.557 | 1.076 |
