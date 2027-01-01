# Combine narrow Nano panels with the faster GDP projection

31 December 2026 UTC · [Issue #381](https://github.com/n1024829/vllm-mi250/issues/381)

**Retain for fused experiments.** Adding 24 narrow projections improved median target-only decode from 30.763–30.859 to 31.929–31.996 tokens/s (+3.47–4.01%). Median elapsed time and TTFT fell in all four comparisons. Peak allocation was unchanged.

G reproduces [job 13056 H](2026-12-30-nano-gdp-prefetch.md) with 32 GDP groups, 80 larger signed panels, residual fusion, expert streaming and the folded router. H adds only the [24 narrow panels](2026-12-31-nano-narrow-panels.md) from job 13095. Use the same English and code inputs and 64-token greedy completions. Add the unchanged narrow study script to the 0674de1 experimental build. Disable its narrow dispatch and rebuild the graph to roll back. This combination leaves installed serving unchanged.

Before timing, compare the input weights, dispatch sequence and intermediate words across two matching 139-step histories. Check the original GDP FP32 words, narrow projection outputs, residual and expert words, routing, sparse selections, recurrent state, generated IDs and stops. All 278 snapshots agreed with the respective controls. The final control recovered the original path. Require disjoint higher decode rates in both orders, no median elapsed regression, at most 5% longer median TTFT and at most 1 MiB extra peak allocation. All four pairs passed. This measures the increment directly and leaves the earlier negative results intact.

## Measurement

Use one MI210 at TP1, one live request, no prefix reuse and no speculation. Start fresh workers in G1, H1, H2, G2 order. The final worker restores the control. Exclude one warm-up per worker and input. Record three unscored trials per cell. Report median (minimum–maximum) and maximum allocated and reserved memory. These are paired diagnostics on this build. Held-out qualification and repeated production passes remain separate.

| Input | Worker | Decode tokens/s | TTFT ms | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| english | G1 | 30.859 (30.858–30.860) | 178.754 (178.754–178.761) | 2.220 (2.220–2.220) | 57668.050 | 57816.000 |
| english | H1 | 31.929 (31.926–31.931) | 172.324 (172.275–172.528) | 2.145 (2.145–2.146) | 57668.050 | 57816.000 |
| english | H2 | 31.985 (31.980–31.991) | 171.866 (171.756–171.981) | 2.142 (2.141–2.142) | 57668.050 | 57816.000 |
| english | G2 | 30.783 (30.782–30.783) | 179.417 (179.354–179.472) | 2.226 (2.226–2.226) | 57668.050 | 57816.000 |
| code | G1 | 30.835 (30.834–30.851) | 207.026 (207.023–207.157) | 2.250 (2.249–2.250) | 57668.056 | 57816.000 |
| code | H1 | 31.944 (31.942–31.947) | 199.234 (199.050–199.500) | 2.172 (2.171–2.172) | 57668.056 | 57816.000 |
| code | H2 | 31.996 (31.993–31.997) | 198.763 (198.668–198.900) | 2.168 (2.168–2.168) | 57668.056 | 57816.000 |
| code | G2 | 30.763 (30.758–30.764) | 207.554 (207.533–207.582) | 2.256 (2.255–2.256) | 57668.056 | 57816.000 |

## Reproduction

MI210 (gfx90a), job 13153, private integration `2ed94a659188319b860e40daeac6b35b6b17f592`. Wheel SHA-256 `d148abdf1279d85280bf413e5e4ecc6ff38d081a54a110ec108c36f01da14c2a`.

Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. Nano checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
