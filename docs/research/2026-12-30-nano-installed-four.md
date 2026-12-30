# Installed four-slot Nano prefill on MI210

**Both installed workers reproduced the earlier four-request result.** All four pairings passed the [#270 limits](https://github.com/n1024829/vllm-mi250/issues/270). This measures reproducibility across allocations. There is no new paired speedup claim.

## Activation and rollback

Select `wide16_expert128` on the existing four-slot ordered target. Keep the 16-row projection tile and streamed experts, with recurrent and sparse prefill disabled. Both load sites must see the explicit setting without a selector override. Unset the variable and restart to restore the stock kernels. Unsupported slot counts, indexing, budgets and other experimental combinations stay outside this profile.

Job 12871 on 29 December 2026 used two exclusive TP1 MI210 steps. Load stock then enabled in the first step, enabled in reverse order then a fresh stock rollback in the second. Both used revision `7d03ed6dffb79bcc82773d0394a5c1c4fa81bc74`, the image below and wheel SHA256 `cbdf0784b386b133b8b20cc172c3c3f4e40e5cb01d6f6c6551e6e952dfd2e275`. Check the original mixed-batch records and actual kernel dispatch, state, sparse history, scores, tokens, stops, graph transitions, cancellation and refill, padded rows, isolation and cache release. All three full records peaked at 58,327,142,912 bytes. Both steps and the parent completed successfully.

## Long requests

Job 12907 on 30 December 2026 UTC used [7d03ed6](https://github.com/n1024829/vllm-mi250/commit/7d03ed6) on one MI210 at TP1. Slurm recorded exit code zero in 2h28m50s and no visible overlapping allocations. Use image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, wheel SHA256 `82e9ff367dcb50acc613cfd80a56a8848fdcc641146932ba6f5f2eb8d73f3ea1` and checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.

Set `VLLM_CDNA2_NANO_PREFILL_KERNEL=wide16_expert128` explicitly. Enable the four-slot 4K graph, eager fallback and scalar indexing. Use 512 scheduled tokens and no prefix reuse, native MTP or sparse prefill. The [256-token candidate](https://github.com/n1024829/vllm-mi250/pull/273) failed three comparisons. Submit four distinct 3,968-token inputs simultaneously in English, code, French, maths order (F) and the reverse (R). Require 128 outputs each. Audit dispatch on warm-up, then measure three clean bursts per order. The output rate divides 512 by elapsed time through the last completion, including prompt processing. Per-user decode counts the 127 intervals after each user's first output.

Use only 512a and 512b from the shared run. These fresh workers bracketed the separate [#208 recurrence experiment](https://github.com/n1024829/vllm-mi250/issues/208). Both ran unmodified installed prefill. Match each to the same worker and request order in job 12775. Allow at most 5% higher last TTFT or worst gap, at least 95% of the original output rate, and at most 256 MiB additional peak allocation.

| Arrival | Control | Last TTFT change | Worst gap change | Output rate change | Peak Δ MiB |
| --- | --- | --- | --- | --- | --- |
| forward | wide-512a | +2.45% | +2.71% | -2.14% | 0 |
| forward | wide-512b | -2.11% | -2.01% | +1.89% | 0 |
| reverse | wide-512a | +1.95% | +3.18% | -1.98% | 0 |
| reverse | wide-512b | -1.95% | -1.97% | +1.77% | 0 |

Three trials per arm. Times in seconds, rates in output tokens/s. Parentheses give the minimum and maximum. Memory columns report maxima.

| Run | Last TTFT | Worst gap | Elapsed | Output rate | Peak MiB | Reserved MiB | Mapped MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F 512a | 255.461 (250.669–257.508) | 8.412 (8.227–8.435) | 291.171 (286.407–294.083) | 1.758 (1.741–1.788) | 55356.56 | 55934.00 | 4702.00 |
| F 512b | 248.296 (247.991–248.832) | 8.159 (8.144–8.173) | 284.163 (283.859–284.700) | 1.802 (1.798–1.804) | 55356.56 | 55934.00 | 4702.00 |
| R 512a | 254.278 (250.500–258.116) | 8.456 (8.207–8.474) | 290.963 (286.220–294.835) | 1.760 (1.737–1.789) | 55276.56 | 55774.00 | 4702.00 |
| R 512b | 249.122 (249.078–249.294) | 8.183 (8.181–8.184) | 285.017 (284.967–285.182) | 1.796 (1.795–1.797) | 55276.56 | 55774.00 | 4702.00 |

Each gap column gives the median of the three per-burst statistics. The p99 uses the nearest rank.

| Run | User | TTFT | Finish | Decode | Median gap | p99 | Maximum |
| --- | --- | --- | --- | --- | --- | --- | --- |
| F 512a | english | 71.605 (69.517–71.749) | 284.809 (280.029–286.945) | 0.596 (0.590–0.603) | 0.275 | 8.402 | 8.412 |
| F 512a | code | 138.194 (134.450–138.571) | 288.013 (283.245–290.608) | 0.850 (0.833–0.854) | 0.275 | 8.402 | 8.412 |
| F 512a | french | 204.713 (199.766–205.209) | 290.324 (285.560–293.229) | 1.480 (1.443–1.483) | 0.275 | 8.220 | 8.224 |
| F 512a | maths | 255.461 (250.669–257.508) | 291.171 (286.407–294.083) | 3.554 (3.472–3.556) | 0.275 | 0.557 | 1.107 |
| F 512b | english | 68.808 (68.688–68.901) | 277.835 (277.538–278.367) | 0.608 (0.606–0.608) | 0.278 | 8.155 | 8.159 |
| F 512b | code | 133.097 (132.927–133.349) | 281.030 (280.727–281.563) | 0.859 (0.857–0.859) | 0.278 | 8.155 | 8.159 |
| F 512b | french | 197.788 (197.566–198.219) | 283.321 (283.015–283.857) | 1.485 (1.483–1.486) | 0.278 | 8.155 | 8.159 |
| F 512b | maths | 248.296 (247.991–248.832) | 284.163 (283.859–284.700) | 3.541 (3.541–3.541) | 0.278 | 0.554 | 1.076 |
| R 512a | maths | 69.500 (69.357–71.799) | 283.884 (279.853–287.744) | 0.592 (0.588–0.604) | 0.277 | 8.434 | 8.456 |
| R 512a | french | 135.105 (134.472–138.471) | 287.516 (283.070–291.383) | 0.833 (0.831–0.855) | 0.277 | 8.434 | 8.456 |
| R 512a | code | 202.009 (199.833–205.637) | 290.115 (285.376–293.982) | 1.441 (1.438–1.485) | 0.277 | 8.434 | 8.456 |
| R 512a | english | 254.278 (250.500–258.116) | 290.963 (286.220–294.835) | 3.462 (3.459–3.555) | 0.277 | 0.618 | 1.115 |
| R 512b | maths | 69.027 (69.023–69.122) | 278.670 (278.625–278.837) | 0.606 (0.606–0.606) | 0.278 | 8.180 | 8.183 |
| R 512b | french | 133.521 (133.513–133.699) | 281.882 (281.834–282.048) | 0.856 (0.856–0.856) | 0.278 | 8.180 | 8.183 |
| R 512b | code | 198.466 (198.439–198.637) | 284.175 (284.125–284.340) | 1.482 (1.482–1.482) | 0.278 | 8.180 | 8.183 |
| R 512b | english | 249.122 (249.078–249.294) | 285.017 (284.967–285.182) | 3.539 (3.538–3.539) | 0.278 | 0.557 | 1.076 |
