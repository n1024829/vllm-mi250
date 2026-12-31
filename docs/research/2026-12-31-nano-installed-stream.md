# Stream ordered expert weights in the Nano short graph

31 December 2026 UTC · [Issue #313](https://github.com/n1024829/vllm-mi250/issues/313)

**Retain the opt-in for combined testing.** Median decode rose from 26.261–26.373 to 26.724–26.861 tokens/s (+1.36–2.23%). Peak allocation and reserved memory were unchanged. Time to first token and total elapsed time fell for each input in both orders.

Use the [installed residual setup](2026-12-31-nano-installed-residual.md) with the same English and code fixtures and greedy 64-token completions. G sets `VLLM_CDNA2_NANO_SHORT_GRAPH=residual` and H selects `stream`. Keep signed panels, residual fusion and router selection fixed. Restart with `residual` to restore G or unset the variable to disable the short graph. Keep the standalone stream flag off.

At each of 28 routed layers the width-128 graph used one W1 and one W2 projection during warm-up and again at capture. Each 16-row tile loads 128 columns and reduces four groups of 32 in order. Both streaming binaries matched job 12905, used 84 vector registers and 4,096 bytes of shared memory, and had no spills or fused FP32 multiply-adds. The two 139-step histories matched exactly, including raw expert and residual outputs. The route, state, graph replay, token, score and stop checks passed. The final control restored the original dispatch.

For each pair require the slowest candidate decode above the fastest control, lower median elapsed time, at most 5% longer median TTFT and at most 4 MiB more peak allocation. All four passed. Divide 63 decode intervals by time from first to last token.

Job 13170 stopped in both control workers before candidate timing. Its observer incorrectly required the graph to be active during eager prompt processing. Job 13186 scoped launch checks and counter deltas to each graph forward. The observer tests now exercise eager calls outside that scope. The model revision, workloads and acceptance criteria stayed fixed. The same source patch applied to the updated residual branch. The intervening change in the weights module concerns multi-row prefill.

## Measurement

Use one MI210 at TP1, one live request, no prefix reuse and no speculation. Start fresh workers in G1, H1, H2, G2 order. The final worker restores the control. Exclude one warm-up per worker and input. Record three unscored trials per cell. Report median (minimum–maximum) and maximum allocated and reserved memory. These are paired diagnostics on this build. Held-out qualification and repeated production passes remain separate.

| Input | Worker | Decode tokens/s | TTFT ms | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| english | G1 | 26.365 (26.364–26.372) | 211.737 (211.722–211.750) | 2.601 (2.601–2.601) | 57668.050 | 57816.000 |
| english | H1 | 26.724 (26.723–26.725) | 208.707 (208.639–208.837) | 2.566 (2.566–2.566) | 57668.050 | 57816.000 |
| english | H2 | 26.844 (26.843–26.851) | 207.772 (207.530–207.851) | 2.555 (2.554–2.555) | 57668.050 | 57816.000 |
| english | G2 | 26.261 (26.256–26.262) | 212.454 (212.304–212.490) | 2.612 (2.611–2.612) | 57668.050 | 57816.000 |
| code | G1 | 26.373 (26.368–26.375) | 245.703 (245.570–246.016) | 2.635 (2.635–2.635) | 57668.056 | 57816.000 |
| code | H1 | 26.736 (26.734–26.744) | 242.011 (241.970–242.281) | 2.598 (2.598–2.599) | 57668.056 | 57816.000 |
| code | H2 | 26.861 (26.860–26.861) | 240.553 (240.534–240.627) | 2.586 (2.586–2.586) | 57668.056 | 57816.000 |
| code | G2 | 26.275 (26.272–26.280) | 246.328 (246.218–246.414) | 2.644 (2.644–2.644) | 57668.056 | 57816.000 |

## Reproduction

MI210 (gfx90a), job 13186, revision `b166308c352b520f64f7787a7031650ac3623462`. Wheel SHA-256 `a8d4f9cb2d237e6a98d74a8bbc35b5915de10985431162f6501ba8484d1964c2`.

Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. Nano checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
