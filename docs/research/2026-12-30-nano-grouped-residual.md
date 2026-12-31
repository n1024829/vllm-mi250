# Residual fusion after grouped Nano prefill on MI210

**Retain for further experiments.** On one MI210, 3,968 input tokens and 128 outputs gave 14.88–14.89 tokens/s with the residual pair and 14.29 without it. First-token time with the pair was 13.79 s.

## Comparison

[Issue #296](https://github.com/n1024829/vllm-mi250/issues/296) asks whether the [residual result](2026-12-29-nano-residual.md) from job 12904 transfers to the [grouped prefill result](2026-12-28-nano-grouped-experts.md) from 12902. Both arms use the faster prefill. This comparison isolates the change to decode.

Use the 4K TP1 configuration from [#280](https://github.com/n1024829/vllm-mi250/pull/288) with signed panels, packed attention, convolution/SiLU and gated RMS. Keep scalar indexing and disable prefix reuse and speculation. For each request, run repaired grouped experts on the seven full blocks of 512 prompt tokens. Use ordered streaming on the final 504 or 384 tokens. In A keep the ordered residual operations. In B fuse the 72 residual writes with their first normalized reads and use the measured read kernel for the other 29. The final A2 worker restores the control.

## Correctness before timing

Both arms reproduced the 196 grouped calls per prompt in 12902, including the BF16 matrix-core estimates and ordered repair. The audit ran 392 additional ordered projections for comparison, giving 448 streamed projections with the tail. Each timed request ran only the tail's 56. Both arms matched all 640 signed panel calls per prompt.

| Input | W1 differences before repair | W2 differences before repair | Remaining differences |
| ---: | ---: | ---: | ---: |
| 4,088 | 321 | 17,124 | 0 |
| 3,968 | 362 | 18,289 | 0 |

These are BF16 word counts for one execution of each prompt. All changed words were covered on these inputs. The earlier failures and limits of the empirical repair mask in #107 still apply. This check adds no new held-out coverage.

The audit required the pinned greedy tokens, scores, top two choices and length stops. The two arms matched routes, recurrent state, sparse selections and outputs, residual streams and normalized reads at every decode position against 12904. The audit checked graph replay, dispatch and a return to ordered prefill on each prompt. Each worker passed the five short controls.

## Timings

Run fresh A1, B1, B2, A2 workers. Ignore EOS to fill 4,096 positions. Exclude one warm-up per worker and input. Report median (minimum–maximum) across three unscored trials and maximum memory in MiB. Decode counts 7 or 127 first-to-last intervals.

| Input | Arm | TTFT s | Prompt tokens/s | Decode tokens/s | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | --- | --- | --- | --- | ---: | ---: |
| 4,088 + 8 | A1 | 14.019 (14.016–14.019) | 291.614 (291.601–291.671) | 14.373 (14.369–14.373) | 14.506 (14.503–14.506) | 55217.09 | 55486.00 |
| 4,088 + 8 | B1 | 14.007 (14.003–14.007) | 291.858 (291.847–291.940) | 14.962 (14.950–14.964) | 14.475 (14.471–14.475) | 55217.09 | 55486.00 |
| 4,088 + 8 | B2 | 14.011 (14.007–14.012) | 291.767 (291.744–291.848) | 14.958 (14.956–14.974) | 14.479 (14.475–14.480) | 55217.09 | 55486.00 |
| 4,088 + 8 | A2 | 14.029 (14.029–14.031) | 291.396 (291.357–291.399) | 14.350 (14.339–14.358) | 14.517 (14.516–14.519) | 55217.09 | 55486.00 |
| 3,968 + 128 | A1 | 13.798 (13.797–13.799) | 287.574 (287.566–287.603) | 14.294 (14.294–14.298) | 22.682 (22.681–22.684) | 55217.09 | 55642.00 |
| 3,968 + 128 | B1 | 13.792 (13.790–13.792) | 287.699 (287.699–287.738) | 14.884 (14.883–14.885) | 22.324 (22.324–22.325) | 55217.09 | 55642.00 |
| 3,968 + 128 | B2 | 13.790 (13.789–13.792) | 287.741 (287.702–287.773) | 14.891 (14.887–14.891) | 22.319 (22.319–22.321) | 55217.09 | 55642.00 |
| 3,968 + 128 | A2 | 13.815 (13.815–13.816) | 287.216 (287.200–287.222) | 14.290 (14.290–14.294) | 22.702 (22.700–22.704) | 55217.09 | 55642.00 |

Require higher median decode and separated ranges in both orders for each input, at most 5% TTFT regression and at most 4 MiB additional peak allocation. Allow at most 1% longer elapsed time for eight outputs and no increase for 128 outputs.

With 8 outputs, decode rose 4.09–4.24% and elapsed time fell 0.21–0.26%. With 128 outputs, decode rose 4.13–4.20% and elapsed time fell 1.57–1.69%. Prefill accounts for most of the request, particularly at eight outputs. Peak allocation was unchanged. These are diagnostic results. They do not change serving defaults.

## Reproduction

Job 12948 on 30 December 2026 UTC used one MI210 (gfx90a), PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385 and Triton 3.8.0. Slurm recorded no visible overlapping allocation. Use the private integration from 12904 with only `scripts/nano_grouped_repair.py` and `scripts/nano_grouped_screen.py` from [6213a64](https://github.com/n1024829/vllm-mi250/commit/6213a64) added. The residual kernels and study are identical to [f5ba646](https://github.com/n1024829/vllm-mi250/commit/f5ba646). Keep the prompts and unfiltered receipts private.

Integration `8bd143481c55d11c4e18f5d7f6d4425e92f7bfa3`, image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, wheel SHA256 `60a2abd783bf547af0fb5ef4510ac47da9d7b9f6a0dbe0c2e3e98724577f2c15`.
