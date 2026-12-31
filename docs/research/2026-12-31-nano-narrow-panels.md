# Parallelize 24 narrow projections in the Nano single-row experiment

31 December 2026 UTC · [Issue #311](https://github.com/n1024829/vllm-mi250/issues/311)

**Retain for further integration.** All four full-model comparisons improved by 3.16–3.47% over the folded router configuration. The separate [#304 study](https://github.com/n1024829/vllm-mi250/pull/344) used a different substitution. There is no combined measurement.

## Isolated screen

Job 13043 used [d6e527d](https://github.com/n1024829/vllm-mi250/commit/d6e527d3c16ca78dc265a5a961fc07aa14551053) and wheel SHA-256 `8d3b0d28cbb8eef1f91182aae780eda61c1a821720b969b05c6fbff36ac289b4`. At each of eight sparse layers the key and value projections have 256 outputs each and the index query has 512. The 24 inputs have width 3,072. All matrices used the signed conversion with scale codes 112–118. Leave index normalization and input preparation unchanged.

Reuse the [parallel panel kernels](2026-12-29-nano-parallel-panels.md). Each product retains the ordered FP32 sum inside eight 320-column and two 256-column panels, then folds the ten partials in order. The [isolated launch](../../scripts/nano_narrow_panels.py) needs 10 or 20 KiB of scratch. Check aligned and shifted inputs, exact words, cancellation, signed zero, unchanged operands, both launches and absence of contraction and spills. Both shapes passed.

Use one MI210, seed 269 and eight aligned banks per shape. Report median (minimum–maximum) across nine paired event samples of 32 replays per arm with both launches included. Weight by 16 and eight sites respectively. Require at least 600 µs saved in each order, separated weighted ranges, no shape regression and at most 1 MiB extra live scratch.

| Outputs × inputs | Order | Original µs | Panels µs | Original peak bytes | Panels peak bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 256x3072 | AB | 58.153 (58.115–59.056) | 9.470 (9.438–9.548) | 5120 | 15360 |
| 256x3072 | BA | 58.189 (58.148–59.421) | 10.828 (10.806–10.846) | 5120 | 15360 |
| 512x3072 | AB | 63.592 (63.526–64.796) | 10.996 (10.956–11.034) | 9216 | 29696 |
| 512x3072 | BA | 63.605 (63.554–64.128) | 11.486 (11.438–11.523) | 9216 | 29696 |

The weighted median fell from 1,439.18 to 239.49 µs in AB and from 1,439.86 to 265.13 µs in BA. The partial and fold kernels used 44 and 12 VGPRs at width 256 and 44 and 13 at width 512.

## Full target-only graph

Start from [#302 H](https://github.com/n1024829/vllm-mi250/pull/302) at private revision 7eb80b6 and add only the narrow study script. Hold the 80 larger panels, residual fusion, expert streaming, router fold and cached FP32 head fixed. G uses the original 24 projections. H selects both panel launches at these sites only inside the one-row graph. Run G1, H1, H2 and G2 as fresh TP1 workers on the [#104 workload](2026-12-29-nano-target-baseline.md) without prefix reuse or MTP. G2 restores the original.

Check weights, scale pointers, launch order and compiler resources. Require matching BF16 words across 24 outputs at each step of two identical 139-step histories. Compare routes, gains, recurrent and attention state, token decisions and stops to the pinned controls. After a scored warm-up measure three unscored requests per worker and prompt without the observer on replay. Each generated 64 tokens and stopped at length. Divide 63 by the first-to-last delivery interval. Report median (minimum–maximum) and maximum memory. Require higher median and disjoint decode ranges, no median elapsed regression, at most 5% higher TTFT and at most 1 MiB extra peak on each pair.

| Input | Worker | Decode tokens/s | TTFT ms | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| English | G1 | 27.905 (27.904–27.907) | 199.295 (199.229–199.547) | 2.457 (2.457–2.457) | 57668.050 | 57816.000 |
| English | H1 | 28.873 (28.873–28.879) | 192.187 (192.050–192.247) | 2.374 (2.374–2.374) | 57668.050 | 57816.000 |
| English | H2 | 28.869 (28.866–28.874) | 191.872 (191.870–191.928) | 2.374 (2.374–2.374) | 57668.050 | 57816.000 |
| English | G2 | 27.983 (27.979–27.986) | 198.875 (198.818–199.149) | 2.450 (2.450–2.451) | 57668.050 | 57816.000 |
| Code | G1 | 27.921 (27.915–27.924) | 230.959 (230.856–231.076) | 2.487 (2.487–2.488) | 57668.056 | 57816.000 |
| Code | H1 | 28.862 (28.859–28.863) | 222.871 (222.847–222.954) | 2.406 (2.406–2.406) | 57668.056 | 57816.000 |
| Code | H2 | 28.854 (28.849–28.855) | 222.464 (222.284–222.683) | 2.406 (2.406–2.406) | 57668.056 | 57816.000 |
| Code | G2 | 27.971 (27.963–27.973) | 230.649 (230.430–230.779) | 2.483 (2.483–2.484) | 57668.056 | 57816.000 |

| Input | Order | Decode change | Time saved ms/token | TTFT change | Elapsed change | Peak Δ bytes | Checks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| English | GH | +3.469% | +1.201 | -3.566% | -3.371% | 0 | pass |
| English | HG | +3.166% | +1.097 | -3.521% | -3.103% | 0 | pass |
| Code | GH | +3.370% | +1.168 | -3.502% | -3.283% | 0 | pass |
| Code | HG | +3.158% | +1.095 | -3.548% | -3.103% | 0 | pass |

Job 13095 at `0fc685fb51ab71d4fbb273a71aec07a4b82af297` used wheel SHA-256 `693242355d957012b73e88fa04c547f69469a333e3b6725486c792661eec6dc3`.

The full model saved 1.095–1.201 ms per token. Both jobs completed 0:0. No new installed selector is enabled. Omit the narrow call and capture a fresh graph for rollback.

All reported device runs used MI210 (gfx90a) and image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. The model runs used checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.
