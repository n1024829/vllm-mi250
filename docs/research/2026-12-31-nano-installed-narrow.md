# Extend the installed Nano short graph to 24 narrow projections

31 December 2026 UTC · [Issue #398](https://github.com/n1024829/vllm-mi250/issues/398)

**Retain for further testing.** Median decode rose from 30.752–30.801 to 31.880–31.965 tokens/s (+3.51–3.95%). Median elapsed time fell 3.42–3.82% and TTFT fell 3.76–4.12%. Peak allocation stayed unchanged.

Use the [installed GDP setup](2026-12-31-nano-installed-gdp.md) and its two 64-output fixtures. G selects `VLLM_CDNA2_NANO_SHORT_GRAPH=gdp32` and H selects `narrow`. Keep 32 grouped GDP calls and the folded router in both arms. Restart with `gdp32` to restore G. The default does not change.

The candidate schedules 104 panel projections in checkpoint order during warm-up and capture. The 24 additional signed projections are K, V and the index query at each of eight attention layers. The router has the same output width as the index query, so eligibility checks both name and shape. Keep activation preparation separate for each input. Use the existing FP32 partials and ordered final sum with eight panels of 320 and two of 256 columns.

Before model timing, run `python -m pytest -q --tier gpu tests/gpu/test_nano_parallel_panels.py` in the pinned environment. All six shapes matched FP32 and BF16 words with shifted operands, cancellation and output guards. Neither kernel spilled. All workers matched scored tokens, chosen scores, top two and length stops. Aborting after three outputs and immediately refilling in both directions reproduced job 13214 across the 88 state slices and reserved storage. Graph identity, replay counts and fresh rollback passed.

Measure 63 decode intervals per completion. Require the slowest candidate rate above the fastest control, lower median elapsed, at most 5% longer median TTFT and at most 1 MiB extra peak allocation for each input and order. All four passed. This diagnostic leaves the separate #315 qualification on hold.

## Measurement

Use one MI210 at TP1, one live request, no prefix reuse and no speculation. Start fresh workers in G1, H1, H2, G2 order. The final worker restores the control. Exclude one warm-up per worker and input. Record three unscored trials per cell. Report median (minimum–maximum) and maximum allocated and reserved memory. These are paired diagnostics on this build. Held-out qualification and repeated production passes remain separate.

| Input | Worker | Decode tokens/s | TTFT ms | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| english | G1 | 30.801 (30.798–30.809) | 179.209 (179.073–179.399) | 2.225 (2.224–2.225) | 57667.986 | 57816.000 |
| english | H1 | 31.883 (31.874–31.884) | 172.464 (172.362–172.525) | 2.149 (2.148–2.149) | 57667.986 | 57816.000 |
| english | H2 | 31.946 (31.938–31.948) | 172.014 (171.779–172.053) | 2.144 (2.144–2.144) | 57667.986 | 57816.000 |
| english | G2 | 30.757 (30.755–30.757) | 179.233 (179.118–179.283) | 2.228 (2.228–2.228) | 57667.986 | 57816.000 |
| code | G1 | 30.789 (30.784–30.792) | 207.420 (207.409–207.596) | 2.254 (2.253–2.254) | 57667.992 | 57816.000 |
| code | H1 | 31.880 (31.879–31.883) | 199.605 (199.379–199.621) | 2.176 (2.176–2.176) | 57667.992 | 57816.000 |
| code | H2 | 31.965 (31.962–31.968) | 198.889 (198.888–198.936) | 2.170 (2.170–2.170) | 57667.992 | 57816.000 |
| code | G2 | 30.752 (30.751–30.759) | 207.439 (207.359–207.573) | 2.256 (2.256–2.256) | 57667.992 | 57816.000 |

## Reproduction

MI210 (gfx90a), job 13215, revision `671939991f526b2d3fad1ddc81b0ab9c1b6f7e7f`. Wheel SHA-256 `236790f473727deefa7ed676bf4e8b3b80ad3245f8f6282824cb1e8f086c07da`.

Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. Nano checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
