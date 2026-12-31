# Overlap ordered BF16 reads in Nano single-token GDP projections

30 December 2026 UTC · One MI210 · Target-only diagnostic

**Retain 32 groups for fused testing.** The short English and code runs reached 30.724–30.735 tokens/s, up 10.22–10.29% over the fused control. First-token latency fell 9.96–10.44% with identical peak allocation. The [study](../../scripts/nano_gdp_prefetch.py) leaves installed workers unchanged.

## Why overlap reads?

[The one-row profile](2026-12-30-nano-panel-residual-profile.md) measured 7.36 ms across the 32 grouped GDP input projections. [The earlier wider loads](2026-12-29-nano-single-row-loads.md) missed the 32 µs per-layer gate. The 16-wide implementation saved only about 17 µs. The 32-wide implementation lost about 94 µs. Those failures stand.

[Issue #304](https://github.com/n1024829/vllm-mi250/issues/304) keeps eight FP32 lanes per output and eight outputs per wave. Issue several independent groups of eight-column reads before consuming them. Each lane still adds products in ascending column order. Keep the final reduction tree, FP32 scratch output, separate BF16 rounding and original six pointers. There is no packed weight copy. Unlike increasing the reduction width, this approach spends registers to expose independent memory requests.

## One-row screen

Use [8998374](https://github.com/n1024829/vllm-mi250/commit/8998374e781a2327093de6ab815d724ce484896d) on one MI210. Run both cases of `tests/gpu/test_nano_gdp_prefetch.py` with the GPU tier. Check FP32 and BF16 words against independent ordered projections on all six matrices with aligned operands and a one-word offset. Include cancellation, rounding ties, row guards, distinct matrix boundaries and unchanged input words. Reject fused operations, private scratch and spills.

A uses the installed short kernel. B uses the indicated unroll. Draw eight banks with seed 304 on the device. Draw FP32 normals and round to BF16, first one input row and then 3,072, 9,216, 4,608, 72, 24 and 1,536 weight rows with 3,072 columns. Warm each path three times, capture the eight banks including the cast and retain the results. Negate the first input in place, check all replays, restore it and replay eight times. Take nine paired event samples of 32 graph replays per arm. Divide each time by 256 bank calls. Peak is the increment over live memory for capture and first replay.

Run 12 AB, 16 BA, 24 AB, 32 BA and then reverse the sequence with opposite launch order. Restore the original and independent references and check addresses and hashes after every pair. Require at least 32 µs saved at median with separated ranges and no extra peak in each order. Select the greatest minimum saving, then the smaller group count. Timings are medians (minimum–maximum) per layer.

The instruction counts are static, for aligned arguments. Blocks per CU are a HIP residency limit. Neither measures achieved occupancy or overlap. Each kernel used one wave, one stage and no spills.

Job 13038 used wheel SHA-256 `99da4710ecfeb189c356bf960977f4547d22056b4c3c6c8348326175f5fd951e`.

| Groups | Input loads before wait | Weight loads before wait | First vmcnt | VGPRs | LDS bytes | Blocks per CU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 8 | 8 | 15 | 31 | 256 | 32 |
| 12 | 12 | 12 | 23 | 35 | 256 | 32 |
| 16 | 16 | 16 | 31 | 41 | 256 | 32 |
| 24 | 24 | 24 | 45 | 59 | 256 | 32 |
| 32 | 30 | 32 | 61 | 72 | 256 | 28 |

| Groups | Order | A µs | B µs | Saved µs | A peak bytes | B peak bytes | Checks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 12 | AB | 238.415 (238.298–239.087) | 162.070 (161.978–162.223) | 76.345 | 374272 | 374272 | pass |
| 12 | BA | 238.403 (238.216–239.260) | 162.591 (162.518–163.031) | 75.811 | 374272 | 374272 | pass |
| 16 | AB | 238.508 (238.409–238.763) | 133.760 (133.648–134.401) | 104.748 | 374272 | 374272 | pass |
| 16 | BA | 238.487 (238.279–239.237) | 134.050 (133.886–134.318) | 104.438 | 374272 | 374272 | pass |
| 24 | AB | 238.627 (238.455–238.762) | 130.081 (129.833–130.261) | 108.546 | 374272 | 374272 | pass |
| 24 | BA | 238.322 (238.242–238.493) | 130.412 (130.210–130.623) | 107.910 | 374272 | 374272 | pass |
| 32 | AB | 238.537 (238.333–238.722) | 120.673 (120.513–120.927) | 117.864 | 374272 | 374272 | pass |
| 32 | BA | 238.472 (238.345–238.850) | 120.921 (120.871–122.312) | 117.551 | 374272 | 374272 | pass |

All four schedules passed. The 32-group version saved at least 117.55 µs per layer despite the lower residency ceiling. Dividing 113,836,032 logical weight bytes by the median time gives about 477 GB/s for A and 941–943 GB/s for the winner. At the [1.6 TB/s peak used for #220](2026-12-29-nano-single-row-loads.md) one read would take about 71 µs. The calculation does not measure HBM traffic, cache hits or stalls. Full transfer of the smaller saving to all 32 sites would remove about 3.76 ms from a 35.8 ms step, or about 31.2 tokens/s at fixed other costs.

## Fused model

Start both arms from the [H composition in 12943](2026-12-30-nano-router-fold.md), including the signed panels, residual fusion, expert streaming and router fold. Use private revision `0674de170adf83f348101c5d2cda1f55191e9457`, which adds only the study script to `7eb80b69fb6d8d3aebf5b0eab5eebd60edbc33e7`. Keep the [#104 short target workload](2026-12-29-nano-target-baseline.md), scalar indexing, cached FP32 vocabulary, one live request on TP1, no speculation or prefix reuse. G keeps the installed grouped projection and H uses 32 groups during construction of the one-row graph. Run G1, H1, H2 and G2 as fresh workers, with G2 restoring the control.

Check weight identity in order at all 32 sites, both in warm-up and capture. Verify the deployed load schedule and zero spills. Compare unrounded FP32 words at each step of two matching 139-step histories during the separate state audit. Keep the 12943 checks on residual and expert words, selected IDs and gains, attention, recurrence, histories and token decisions. Repeat five controls before and after each arm. Exclude one scored warm-up then time three unscored requests per prompt with no observer on replay. Require 64 tokens and a length stop. Divide 63 by first-to-last delivery time.

For English and code in both orders, require higher median decode and the slowest H trial faster than the fastest G trial. Limit median TTFT regression to 5% and extra peak allocation to 1 MiB. Report median (minimum–maximum) across three trials and maximum memory.

| Input | Worker | Decode tokens/s | TTFT ms | Elapsed s | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| English | G1 | 27.874 (27.873–27.875) | 199.572 (199.533–199.714) | 2.460 (2.460–2.460) | 57668.050 | 57816.000 |
| English | H1 | 30.724 (30.717–30.726) | 179.686 (179.482–179.740) | 2.230 (2.230–2.230) | 57668.050 | 57816.000 |
| English | H2 | 30.725 (30.713–30.726) | 179.240 (179.210–179.585) | 2.230 (2.230–2.231) | 57668.050 | 57816.000 |
| English | G2 | 27.860 (27.854–27.865) | 199.815 (199.734–200.105) | 2.461 (2.461–2.462) | 57668.050 | 57816.000 |
| Code | G1 | 27.882 (27.878–27.886) | 231.121 (231.066–231.215) | 2.491 (2.490–2.491) | 57668.056 | 57816.000 |
| Code | H1 | 30.735 (30.729–30.737) | 207.852 (207.771–208.046) | 2.258 (2.258–2.258) | 57668.056 | 57816.000 |
| Code | H2 | 30.724 (30.721–30.725) | 207.658 (207.470–207.763) | 2.258 (2.258–2.258) | 57668.056 | 57816.000 |
| Code | G2 | 27.857 (27.856–27.860) | 231.858 (231.814–231.930) | 2.493 (2.493–2.494) | 57668.056 | 57816.000 |

| Input | Order | Decode change | Time saved ms/token | TTFT change | Elapsed change | Peak Δ bytes | Checks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| English | GH | +10.222% | +3.327 | -9.964% | -9.329% | 0 | pass |
| English | HG | +10.282% | +3.346 | -10.297% | -9.402% | 0 | pass |
| Code | GH | +10.231% | +3.329 | -10.068% | -9.358% | 0 | pass |
| Code | HG | +10.293% | +3.350 | -10.437% | -9.432% | 0 | pass |

Job 13056 at `0674de170adf83f348101c5d2cda1f55191e9457` used wheel SHA-256 `490928e1594a8a9a11847e0e59e93d630516b22a982b0605010e4a244e9a8485`.

Both jobs completed with exit 0:0 using image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. The model run used checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`.

For all four workers, assembly hashes matched the corresponding aligned screen in parity, state and measurement. Each worker recorded 64, 64 and 128 warm-up and capture calls respectively. All four state audits gave the same FP32 sequence digest `6c381d03ca75316eac3330a3b511e1936fb66061409a9ff17c01a0444c72d076`. Controls, routing, state, token and stop checks passed including rollback in G2. To reproduce the control, omit the replacement of the grouped projection during capture and rebuild the graph.

The model saved 3.33–3.35 ms/token, about 89% of the isolated estimate. This comparison covers one short target-only graph on a private integration. It leaves concurrent execution, longer prompts, MTP and installed performance unqualified. The separate 50 tokens/s goal remains open.

The study script matches the integration byte for byte. All nine targeted runtime CPU tests passed with main `023d5ea`.
