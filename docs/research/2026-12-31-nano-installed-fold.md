# Fold Nano router projection into expert selection

31 December 2026 UTC · [Issue #314](https://github.com/n1024829/vllm-mi250/issues/314)

**Retain the opt-in for combined testing.** Median decode rose from 26.694–26.833 to 27.926–27.941 tokens/s (+4.10–4.64%). Median TTFT fell 4.30–4.73% and elapsed time fell 3.98–4.46%. Peak allocation and reservation stayed unchanged.

Use the [installed streaming graph](2026-12-31-nano-installed-stream.md) with the same English and code fixtures and 64-token greedy completions. G selects `VLLM_CDNA2_NANO_SHORT_GRAPH=stream`. H selects `fold`. Keep signed panels, residual fusion and ordered expert streaming fixed. Restart with `stream` to restore G or unset the variable to disable the short graph. Keep prefill and noneligible shapes on the original route.

In warm-up and capture the control called logits projection and selection at all 28 routed layers. H skipped the standalone logits projection and used the folded parts and finish kernels at each site. Neither kernel spilled. The ordered top ten IDs and FP32 gains matched the experimental control in job 12943. Both 139-step histories matched, including expert and residual outputs. Replay, recurrent and sparse state, tokens, scores, stops and fresh rollback passed.

For each input and order require the lowest H decode rate above the highest G rate, no median elapsed regression, at most 5% longer median TTFT and at most 4 MiB extra peak allocation. Divide 63 decode intervals by time from first to last token. All four pairs passed. The separate installed-versus-experimental comparison and cancellation checks belong to #315.

## Measurement

Use one MI210 at TP1, one live request, no prefix reuse and no speculation. Start fresh workers in G1, H1, H2, G2 order. The final worker restores the control. Exclude one warm-up per worker and input. Record three unscored trials per cell. Report median (minimum–maximum) and maximum allocated and reserved memory. These are paired diagnostics on this build. Held-out qualification and repeated production passes remain separate.

| Input | Worker | Decode tokens/s | TTFT ms | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| english | G1 | 26.694 (26.690–26.697) | 208.907 (208.820–208.962) | 2.569 (2.569–2.569) | 57668.050 | 57816.000 |
| english | H1 | 27.933 (27.922–27.942) | 199.031 (198.987–199.140) | 2.455 (2.454–2.455) | 57668.050 | 57816.000 |
| english | H2 | 27.941 (27.937–27.949) | 198.992 (198.788–199.162) | 2.454 (2.453–2.454) | 57668.050 | 57816.000 |
| english | G2 | 26.827 (26.827–26.836) | 207.939 (207.770–207.951) | 2.556 (2.555–2.556) | 57668.050 | 57816.000 |
| code | G1 | 26.698 (26.698–26.705) | 242.087 (241.883–242.181) | 2.602 (2.601–2.602) | 57668.056 | 57816.000 |
| code | H1 | 27.926 (27.925–27.927) | 230.859 (230.713–230.950) | 2.487 (2.487–2.487) | 57668.056 | 57816.000 |
| code | H2 | 27.933 (27.932–27.942) | 230.608 (230.526–230.684) | 2.486 (2.485–2.486) | 57668.056 | 57816.000 |
| code | G2 | 26.833 (26.827–26.837) | 241.026 (240.967–241.100) | 2.589 (2.589–2.590) | 57668.056 | 57816.000 |

## Reproduction

MI210 (gfx90a), job 13195, revision `fd262e0c651bb5890f8b7864efc8dd059209c8f1`. Wheel SHA-256 `7b3309e8b8ed1fd2d40243b282dce0a177d204b5856b73acad75d77bc66a4b1c`.

Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. Nano checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
