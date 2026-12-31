# Fuse ordered softmax in the packed Nano 4K decode experiment

31 December 2026 UTC · [Issue #320](https://github.com/n1024829/vllm-mi250/issues/320)

**Retain for further experiments.** All four comparisons improved median decode by 8.55–9.56%. Total time improved much less because both workers use the same prefill. The short-prompt TTFT failure in 12711 remains a failure.

## Isolation and checks

Use the [#296 B composition](https://github.com/n1024829/vllm-mi250/blob/59042f32d1fa9ad7ce468023de6dd9adf7b8acd9/docs/research/2026-12-30-nano-grouped-residual.md) on one MI210 at TP1. Disable prefix reuse and MTP. Keep signed panels, grouped and repaired experts on seven 512-row blocks, the ordered streamed tail, packed attention, convolution/SiLU, gated RMS and combined residual decode. Keep the #319 value mix candidate out of both arms.

A uses the original ordered vector softmax. B calls the [isolated wrapper](../../scripts/nano_packed_softmax.py) for one row, 16 heads and 2,048 keys. It reuses the ordered polynomial and disables denormal flushing. Leave eager execution, prefill and the installed short graph alone. Apply the substitution only in the packed call during warm-up and graph capture.

Job 13051 passed nine CPU, two draft CPU and three GPU tests before the model check. Verify changed page mappings, tails, masks, scores, probability bits and BF16 outputs. The B audit observed eight calls in warm-up and eight in capture, one wave each, 64 VGPRs, 4,096 bytes of LDS and zero spills. The assembly SHA-256 was `98ae88333c5e1bc3be14082d919235dc8117249058e2e6f34f8e8ad4fde9845d`. Both arms matched the earlier 12948 records, including grouped repairs, ordered tail, recurrent state, routes, sparse selections, residuals, IDs, scores, top two choices and stops. All five short controls passed. Restore ordered expert prefill in the audit. A2 starts fresh on the original packed softmax. No additional held-out coverage follows from these checks.

## Timing

Run A1 B1 B2 A2 with a fresh worker in each arm. Ignore EOS to fill 4,096 positions. Exclude one warm-up, then take three unscored trials per worker and input. Decode divides 127 or seven intervals by first-to-last delivery time. Prompt rate divides input length by TTFT. Report median (minimum–maximum) with peak and reserved memory maxima.

| Inputs | Worker | TTFT s | Prompt tokens/s | Decode tokens/s | Elapsed s | Peak MiB | Reserved MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 3968 | A1 | 13.819 (13.817–13.821) | 287.144 (287.109–287.174) | 14.864 (14.861–14.865) | 22.363 (22.361–22.366) | 55217.09 | 55642.00 |
| 3968 | B1 | 13.803 (13.802–13.804) | 287.475 (287.455–287.500) | 16.204 (16.199–16.207) | 21.640 (21.640–21.642) | 55217.09 | 55642.00 |
| 3968 | B2 | 13.821 (13.820–13.822) | 287.093 (287.083–287.125) | 16.196 (16.195–16.199) | 21.663 (21.660–21.664) | 55217.09 | 55642.00 |
| 3968 | A2 | 13.814 (13.813–13.815) | 287.238 (287.217–287.265) | 14.852 (14.850–14.852) | 22.366 (22.364–22.366) | 55217.09 | 55642.00 |
| 4088 | A1 | 14.026 (14.020–14.028) | 291.463 (291.425–291.587) | 14.960 (14.951–14.961) | 14.494 (14.488–14.496) | 55217.09 | 55486.00 |
| 4088 | B1 | 14.017 (14.016–14.021) | 291.647 (291.559–291.667) | 16.239 (16.237–16.240) | 14.448 (14.447–14.452) | 55217.09 | 55486.00 |
| 4088 | B2 | 14.017 (14.014–14.021) | 291.644 (291.559–291.713) | 16.336 (16.331–16.340) | 14.446 (14.442–14.450) | 55217.09 | 55486.00 |
| 4088 | A2 | 14.025 (14.022–14.031) | 291.479 (291.347–291.543) | 14.910 (14.905–14.919) | 14.495 (14.491–14.501) | 55217.09 | 55486.00 |

Require higher median decode and disjoint ranges in each order. Limit increases in TTFT to 5% and peak allocation to 4 MiB. Allow at most 1% longer elapsed time at eight outputs and no increase at 128 outputs. Each comparison passed, with identical peak allocation.

| Inputs | Order | Decode | TTFT | Elapsed |
| --- | ---: | ---: | ---: | ---: |
| 3968 | AB | +9.02% | -0.12% | -3.23% |
| 3968 | BA | +9.06% | +0.05% | -3.15% |
| 4088 | AB | +8.55% | -0.06% | -0.31% |
| 4088 | BA | +9.56% | -0.06% | -0.34% |

Job 13051 completed 0:0. Private integration `a5406959bdc489452f9d97268a43c7962b4ae262` adds [de20c3a](https://github.com/n1024829/vllm-mi250/commit/de20c3a4b40946319b293fb59cceb8908184b483) and the existing short softmax from 251269e to 8bd1434. Wheel SHA-256 `3cbac7540ec60ccfdac480b774ab38d96405fcbf0639ef8743a1296cf1b53ace`. Omit the substitution and rebuild the graph to roll back.

All reported device runs used MI210 (gfx90a) and image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. The model runs used checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
