# Fuse the first normalized read after each Nano residual write

31 December 2026 UTC · [Issue #312](https://github.com/n1024829/vllm-mi250/issues/312)

**Retain the installed opt-in.** Median target-only decode rose from 24.240–24.263 to 26.281–26.408 tokens/s (+8.32–8.95%). Peak allocation did not increase.

Start with the [installed panels setup](2026-12-31-nano-installed-panels.md) and its English and code fixtures. G selects `VLLM_CDNA2_NANO_SHORT_GRAPH=panels`. H selects `residual`. Restart with `panels` to roll back or unset the variable to disable short graph replay. Keep the 80 signed panels and the rest of the graph fixed. Only the single-row width-128 path changes. The model owns the chain and the next matching consumer takes its normalized result exactly once. Prefill and other shapes retain their existing paths.

The state audit matched all 72 writes and 101 reads, including 72 paired consumers and 29 other reads. Warm-up and capture counts agreed. The two 139-step histories matched each other and the earlier control. The graph replay, route, state, greedy output and length-stop checks passed. Compare 63 decode intervals for each 64-token completion. Require higher disjoint decode rates, no median elapsed regression, at most 5% longer median TTFT and at most 4 MiB extra peak allocation. All four comparisons also met the earlier panels study's 1 MiB and 2% criteria.

Job 13139 stopped before candidate timing. A diagnostic observer incorrectly rejected multi-row eager priming. Job 13148 corrected only the observer while preserving the single-row checks. After integrating main at f1249c5, the isolated changes passed 81 CPU, eight draft and 13 targeted runtime CPU tests including invalidation, failed consumption and slot reuse. The tested model and residual implementation are unchanged.

## Measurement

Use one MI210 at TP1, one live request, no prefix reuse and no speculation. Start fresh workers in G1, H1, H2, G2 order. The final worker restores the control. Exclude one warm-up per worker and input. Record three unscored trials per cell. Report median (minimum–maximum) and maximum allocated and reserved memory. These are paired diagnostics on this build. Held-out qualification and repeated production passes remain separate.

| Input | Worker | Decode tokens/s | TTFT ms | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| english | G1 | 24.263 (24.262–24.268) | 231.579 (231.222–233.316) | 2.828 (2.828–2.829) | 57668.050 | 57818.000 |
| english | H1 | 26.281 (26.278–26.287) | 212.351 (212.176–212.353) | 2.610 (2.609–2.610) | 57668.050 | 57816.000 |
| english | H2 | 26.401 (26.400–26.403) | 211.692 (211.533–211.764) | 2.598 (2.598–2.598) | 57668.050 | 57816.000 |
| english | G2 | 24.244 (24.240–24.245) | 231.539 (231.477–231.735) | 2.830 (2.830–2.831) | 57668.050 | 57818.000 |
| code | G1 | 24.263 (24.261–24.269) | 268.332 (268.330–268.671) | 2.865 (2.864–2.865) | 57668.056 | 57818.000 |
| code | H1 | 26.286 (26.285–26.292) | 246.395 (246.147–246.526) | 2.643 (2.643–2.643) | 57668.056 | 57816.000 |
| code | H2 | 26.408 (26.405–26.409) | 245.374 (245.193–245.443) | 2.631 (2.631–2.631) | 57668.056 | 57816.000 |
| code | G2 | 24.240 (24.223–24.245) | 268.819 (268.629–268.968) | 2.868 (2.867–2.870) | 57668.056 | 57818.000 |

## Reproduction

MI210 (gfx90a), job 13148, revision `85e8c3086a02627b9b36baad5471986758664e1c`. Wheel SHA-256 `e6c26c06e6a8a041a331db07da3a1d2637fdf7efbfc3184c179d7295fc4bdfdb`.

Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. Nano checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
