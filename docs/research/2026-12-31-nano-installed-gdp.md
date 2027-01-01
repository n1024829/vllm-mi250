# Overlap GDP reads in the installed Nano short graph

31 December 2026 UTC · [Issue #396](https://github.com/n1024829/vllm-mi250/issues/396)

**Retain for further testing.** Median decode rose from 27.906–27.929 to 30.743–30.792 tokens/s (+10.17–10.27%). Median elapsed time fell 9.29–9.38% and TTFT fell 9.95–10.12%. Peak allocation stayed unchanged.

Use the [installed fold configuration](2026-12-31-nano-installed-fold.md) and its two 64-output fixtures. G selects `VLLM_CDNA2_NANO_SHORT_GRAPH=fold` and H selects `gdp32`. The latter changes only the 32 one-row GDP projection calls during graph warm-up and capture. It issues 32 independent eight-column reads before consuming the operands in their original order. Keep the six BF16 matrices, FP32 lane order, final tree and BF16 conversion. Restart with `fold` for rollback.

Before launching workers run `python -m pytest -q --tier gpu tests/gpu/test_nano_gdp_prefetch.py` in the pinned environment. Both aligned and shifted cases matched FP32 and BF16 words, including cancellation, ties and allocation boundaries. The [original kernel](2026-12-30-nano-gdp-prefetch.md) moved into the plugin without changes to its implementation. The installed model imported no experiment scripts.

Compare scored tokens, chosen scores, top two and length stops before measuring 63 decode intervals per completion. In both cancellation directions, abort after three delivered tokens, refill without clearing and compare with isolated execution. All four workers matched the 88 state slices and reserved storage checks from job 13201. Warm-up, capture, replay, dispatch and fresh rollback passed. Require the slowest H rate above the fastest G rate, lower median elapsed, at most 5% longer median TTFT and at most 1 MiB extra peak allocation for each input and order. All four pairs passed. This separate diagnostic leaves the #315 elapsed failure intact.

## Measurement

Use one MI210 at TP1, one live request, no prefix reuse and no speculation. Start fresh workers in G1, H1, H2, G2 order. The final worker restores the control. Exclude one warm-up per worker and input. Record three unscored trials per cell. Report median (minimum–maximum) and maximum allocated and reserved memory. These are paired diagnostics on this build. Held-out qualification and repeated production passes remain separate.

| Input | Worker | Decode tokens/s | TTFT ms | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| english | G1 | 27.906 (27.904–27.909) | 199.416 (199.063–199.439) | 2.457 (2.456–2.457) | 57667.986 | 57816.000 |
| english | H1 | 30.743 (30.738–30.749) | 179.573 (179.442–179.617) | 2.229 (2.228–2.229) | 57667.986 | 57816.000 |
| english | H2 | 30.792 (30.790–30.793) | 179.275 (179.181–179.519) | 2.225 (2.225–2.225) | 57667.986 | 57816.000 |
| english | G2 | 27.924 (27.923–27.927) | 199.461 (199.460–199.518) | 2.456 (2.455–2.456) | 57667.986 | 57816.000 |
| code | G1 | 27.911 (27.909–27.913) | 230.675 (230.562–230.968) | 2.488 (2.488–2.488) | 57667.992 | 57816.000 |
| code | H1 | 30.753 (30.748–30.754) | 207.658 (207.616–207.803) | 2.256 (2.256–2.257) | 57667.992 | 57816.000 |
| code | H2 | 30.784 (30.772–30.785) | 207.582 (207.523–207.710) | 2.254 (2.254–2.255) | 57667.992 | 57816.000 |
| code | G2 | 27.929 (27.922–27.931) | 230.899 (230.842–231.184) | 2.487 (2.486–2.488) | 57667.992 | 57816.000 |

## Reproduction

MI210 (gfx90a), job 13214, revision `dc0e265e208840adec0563b15dfac85115728047`. Wheel SHA-256 `faaeb957dc7dd8856aef6658e7c741b18e788a44f5e1b18b088db9c94fc4e672`.

Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. Nano checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
