# Screen guarded FP32 contraction for Nano prefill projections

31 December 2026 UTC · [Issue #380](https://github.com/n1024829/vllm-mi250/issues/380)

**Reject this implementation.** At 512 rows the K median fell 3.58–3.66%, but sample ranges overlapped. Q slowed 2.78–3.10% and V was nearly flat. No shape passed both orders. Retain the ordered projection and remove the experiment from the branch tip. The [tested revision](https://github.com/n1024829/vllm-mi250/commit/7c4240c5ea2d21c9273986bb73c555094e84725c) preserves the study and tests. No serving changes or full-model speed claim.

A keeps separate FP32 multiply and add. B permits contraction only when both BF16 operands contain signed zeros or magnitudes from 2⁻⁵⁶ to 2⁵⁶ inclusive. Nonzero products then need at most 16 significant bits and have magnitudes from 2⁻¹¹² to 2¹¹². Each product fits exactly in normal FP32. Keep all eight accumulation lanes, the final tree and the BF16 cast. Scan both contiguous operands on every call with stable storage. Outside the interval use A. CPU tests covered all 65,536 BF16 encodings and deliberate underflow and overflow counterexamples. This argument does not extend to different reduction orders.

Use layer-zero Q, K and V from the checkpoint with 3,072, 9,216 and 4,608 output rows. Draw a 512 by 3,072 device FP32 normal matrix with seed 380, cast to BF16 and slice the leading rows. Use tile 16, four waves and two stages. The 20 device tests passed, including fallback. All nine shapes matched raw FP32 and rounded BF16 words. Restoring A recovered the original binary and ordered output. At 512 K the compiler replaced 16 packed multiplies and 16 packed adds with 32 packed FMAs. Both used 68 VGPRs, 8,192 bytes of LDS, zero spills and seven final scalar FP32 adds. The instruction count explains why contraction alone offered little leverage.

## Measurement

Use three warm-ups and 11 synchronized host samples per arm in A1, B1, B2, A2 order. Include both live operand scans, the host decision and the BF16 conversion. Report median (minimum–maximum) in milliseconds. Peak is maximum allocated MiB for each arm. Require the slowest B to beat the fastest A on all three 512-row shapes in both orders. The shorter tails are diagnostic.

| Projection | Rows | Order | A ms | B ms | Change | Peak A / B MiB |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Q | 512 | AB | 1.542 (1.536–1.552) | 1.585 (1.581–1.617) | +2.78% | 112.000 / 112.000 |
| Q | 512 | BA | 1.540 (1.534–1.554) | 1.588 (1.582–1.607) | +3.10% | 112.000 / 112.000 |
| Q | 504 | AB | 1.539 (1.534–1.548) | 1.585 (1.582–1.613) | +2.96% | 111.953 / 111.953 |
| Q | 504 | BA | 1.539 (1.534–1.550) | 1.585 (1.581–1.739) | +2.97% | 111.953 / 111.953 |
| Q | 384 | AB | 1.183 (1.181–1.198) | 1.244 (1.240–1.264) | +5.16% | 109.750 / 109.750 |
| Q | 384 | BA | 1.184 (1.183–1.197) | 1.242 (1.239–1.265) | +4.87% | 109.750 / 109.750 |
| K | 512 | AB | 4.509 (4.364–4.526) | 4.348 (4.339–4.364) | -3.58% | 130.000 / 130.000 |
| K | 512 | BA | 4.508 (4.358–4.525) | 4.343 (4.341–4.369) | -3.66% | 130.000 / 130.000 |
| K | 504 | AB | 4.509 (4.357–4.517) | 4.342 (4.338–4.359) | -3.70% | 129.859 / 129.859 |
| K | 504 | BA | 4.510 (4.356–4.519) | 4.341 (4.337–4.360) | -3.73% | 129.859 / 129.859 |
| K | 384 | AB | 3.385 (3.289–3.410) | 3.308 (3.303–3.329) | -2.27% | 123.250 / 123.250 |
| K | 384 | BA | 3.391 (3.288–3.480) | 3.306 (3.304–3.325) | -2.51% | 123.250 / 123.250 |
| V | 512 | AB | 2.275 (2.235–2.292) | 2.268 (2.267–2.289) | -0.30% | 116.500 / 116.500 |
| V | 512 | BA | 2.267 (2.235–2.292) | 2.268 (2.264–2.286) | +0.05% | 116.500 / 116.500 |
| V | 504 | AB | 2.263 (2.235–2.289) | 2.267 (2.264–2.287) | +0.14% | 116.289 / 116.289 |
| V | 504 | BA | 2.259 (2.233–2.377) | 2.267 (2.265–2.291) | +0.33% | 116.289 / 116.289 |
| V | 384 | AB | 1.719 (1.710–1.743) | 1.760 (1.757–1.781) | +2.39% | 114.000 / 114.000 |
| V | 384 | BA | 1.720 (1.711–1.738) | 1.759 (1.757–1.784) | +2.27% | 114.000 / 114.000 |

## Reproduction

MI210 (gfx90a), job 13152, revision `7c4240c5ea2d21c9273986bb73c555094e84725c`. Wheel SHA-256 `5608a65590f86eac50b43eac68efdf5a6b79e66ba443160285873a904e912b6c`.

Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. Nano checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
