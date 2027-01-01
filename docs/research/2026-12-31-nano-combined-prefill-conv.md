# Fuse Nano convolution on the grouped 4K prefill graph

31 December 2026 UTC · [Issue #379](https://github.com/n1024829/vllm-mi250/issues/379)

**Retain for fused experiments.** Median time to first token fell 11.27–11.62% across both inputs and both launch orders. Peak allocation fell by 355,432,448 bytes. The largest decode regression was 1.01% on the 3,968-token input in the second order. Median elapsed time still fell 6.84% there. Neither input reached 500 prompt tokens/s.

A uses [job 13051 B](2026-12-31-nano-packed-softmax.md), with grouped experts, fused residuals and packed softmax. B adds only the multi-row [ordered mixing wrapper](../../scripts/nano_prefill_memory.py) to the a540695 integration. Keep single-row decode fixed. Restore the original multi-row calls and rebuild the worker for rollback. Use the same 4,088 + 8 and 3,968 + 128 length fixtures. Divide input count by host TTFT in seconds. Divide seven or 127 decode intervals by time from first to last token.

Each input exercised 224 full 512-row calls and 32 calls of 504 or 384 rows. B intercepted all 256, A and rollback intercepted none. The separate audit matched every BF16 output and carried history word, probability and state records, routing, tokens and stops. The device checks and CPU checks included the short tail, eight successive windows and scratch-free compilation. The bundled CPU study finished before timing. Require lower disjoint TTFT ranges, no increase in peak allocation and at most 5% median regressions in elapsed time or decode. All four comparisons passed.

The first offline review incorrectly expected the exact comparison marker after the rollback trace. The submitted worker compared A and B before entering rollback. Replay with only the marker order corrected verified the original records, including the rollback trace and restoration marker. No sample or numerical threshold changed. The 114 negative receipt cases and a wrong-order control were rejected.

## Measurement

Use one MI210 at TP1, one live request, no prefix reuse and no speculation. Start fresh workers in A1, B1, B2, A2 order. The final worker restores the control. Exclude one warm-up per worker and input. Record three unscored trials per cell. Report median (minimum–maximum) and maximum allocated and reserved memory. These are paired diagnostics on this build. Held-out qualification and repeated production passes remain separate.

| Input | Worker | Decode tokens/s | TTFT ms | Prompt tokens/s | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| boundary-4088 | A1 | 16.300 (16.289–16.310) | 14026.261 (14025.126–14028.495) | 291.453 (291.407–291.477) | 14.456 (14.454–14.458) | 55217.087 | 55486.000 |
| boundary-4088 | B1 | 16.284 (16.270–16.285) | 12396.031 (12390.350–12399.355) | 329.783 (329.695–329.934) | 12.826 (12.820–12.830) | 54878.121 | 55124.000 |
| boundary-4088 | B2 | 16.304 (16.300–16.331) | 12395.114 (12393.829–12399.696) | 329.807 (329.685–329.842) | 12.825 (12.822–12.829) | 54878.121 | 55124.000 |
| boundary-4088 | A2 | 16.317 (16.302–16.317) | 13996.172 (13992.387–14000.552) | 292.080 (291.988–292.159) | 14.426 (14.421–14.430) | 55217.087 | 55486.000 |
| natural-3968 | A1 | 16.222 (16.220–16.222) | 13815.431 (13814.764–13817.638) | 287.215 (287.169–287.229) | 21.644 (21.644–21.647) | 55217.087 | 55642.000 |
| natural-3968 | B1 | 16.230 (16.226–16.231) | 12236.525 (12235.771–12237.331) | 324.275 (324.254–324.295) | 20.062 (20.060–20.063) | 54878.121 | 55280.000 |
| natural-3968 | B2 | 16.235 (16.234–16.235) | 12229.727 (12229.659–12232.003) | 324.455 (324.395–324.457) | 20.053 (20.052–20.055) | 54878.121 | 55280.000 |
| natural-3968 | A2 | 16.401 (16.401–16.405) | 13782.347 (13782.228–13783.213) | 287.905 (287.886–287.907) | 21.526 (21.524–21.527) | 55217.087 | 55642.000 |

## Reproduction

MI210 (gfx90a), job 13149, private integration `e47ab351b38c2caae1cb6ae089904aa1c4994687`. Wheel SHA-256 `fdd217f0698785aa7dbb148ae7c4aaed1391e0a29abb65373e5cf5b806d5ee41`.

Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. Nano checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
