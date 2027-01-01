# Share Nano GDP weight reads across two verification rows

31 December 2026 UTC · [Issue #323](https://github.com/n1024829/vllm-mi250/issues/323)

**Retain the 32-group variant for integration testing.** It saved 449.60–450.37 µs per layer over six separate launches on two rows. Multiplying by the 32 recurrent layers gives 14.39–14.41 ms per verification round if the entire saving transfers. This does not measure speculative throughput, draft acceptance or single-row decode.

## Experiment

Use [a4b6001](https://github.com/n1024829/vllm-mi250/commit/a4b60017ee082e97cfba32410b1d6f24afe8d914) on one MI210. Preserve the [#157 result](https://github.com/n1024829/vllm-mi250/issues/157). A uses the original ordered two-row projections and QKV concatenation. B shares the same six BF16 weight pointers across two independent FP32 sums, with the original reduction order and separate BF16 rounding. The row labelled 6 is the existing `short_gdp` schedule. The study kernel accepts only 8, 16, 24 and 32. Test the [new schedules](../../scripts/nano_verify_loads.py) with 8, 16, 24 and 32 groups.

Check raw FP32 and rounded BF16 words against independent projections on both rows. Include aligned and offset operands, matrix boundaries, rounding ties and cancellation. The GPU tests in `tests/gpu/test_nano_verify_loads.py` cover these cases. No compiled schedule spilled. The aligned load counts below are static instructions before the first wait on the pinned Triton 3.8.0 compiler. Triton 3.9.0 can issue its first wait before any weight read with 32 groups. Compare issue order only within the same compiler build. The blocks per CU figure is a residency ceiling.

Use device RNG seed 323 and eight banks. Draw FP32 normals and convert to BF16, first two input rows, then six matrices of widths 3,072 with 3,072, 9,216, 4,608, 72, 24 and 1,536 outputs. Warm each arm three times. Capture all eight banks. Negate row zero then row one separately in the first bank, check changed replay and restore each input. Warm replay eight times. Take nine paired event samples of 32 replays per arm. Divide each event time by 256 bank calls. Include assembly of contiguous outputs. Report median (minimum–maximum).

Run 6 AB, 8 BA, 16 AB, 24 BA, 32 AB, then reverse the sequence with opposite launch order. Restore the original and check inputs after every pair. Require disjoint ranges, at least 125 µs saved per layer in each order and at most 1 MiB extra peak across eight banks. Maximize the smaller saving, preferring the existing grouped path and then smaller groups on ties.

Job 13063 used wheel SHA-256 `1c70cdc7d76389b25b6b4afce6b126c3372983c7e8404c6278ac1cb797f99785`.

| Groups | Input loads before wait | Weight loads before wait | First vmcnt | VGPRs | LDS bytes | Blocks per CU |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 12 | 6 | 17 | 37 | 512 | 32 |
| 8 | 16 | 8 | 23 | 47 | 512 | 32 |
| 16 | 32 | 16 | 47 | 78 | 512 | 24 |
| 24 | 44 | 15 | 55 | 82 | 512 | 20 |
| 32 | 48 | 12 | 58 | 88 | 512 | 20 |

| Groups | Order | A µs | B µs | Saved µs | A peak bytes | B peak bytes | Checks |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 6 | AB | 618.493 (615.344–622.246) | 299.273 (298.923–299.905) | 319.220 | 666624 | 821760 | pass |
| 6 | BA | 618.683 (615.860–621.344) | 300.454 (299.989–300.654) | 318.230 | 666624 | 821760 | pass |
| 8 | AB | 618.280 (614.583–619.780) | 253.037 (252.849–253.248) | 365.244 | 666624 | 821760 | pass |
| 8 | BA | 615.282 (614.526–621.742) | 252.067 (251.981–252.332) | 363.215 | 666624 | 821760 | pass |
| 16 | AB | 618.138 (613.762–620.476) | 170.176 (170.068–170.469) | 447.961 | 666624 | 821760 | pass |
| 16 | BA | 618.236 (616.788–619.888) | 171.490 (171.404–171.978) | 446.746 | 666624 | 821760 | pass |
| 24 | AB | 618.483 (614.420–623.280) | 188.801 (188.521–189.095) | 429.682 | 666624 | 821760 | pass |
| 24 | BA | 617.840 (616.691–619.868) | 188.895 (188.746–189.167) | 428.945 | 666624 | 821760 | pass |
| 32 | AB | 619.250 (616.398–620.490) | 168.883 (168.816–169.565) | 450.367 | 666624 | 821760 | pass |
| 32 | BA | 618.798 (617.977–621.418) | 169.199 (169.121–169.328) | 449.599 | 666624 | 821760 | pass |

The winner used 155,136 extra bytes across the eight banks. The 16-group case was close, with 446.75 µs saved in its weaker order and a higher residency ceiling. Use 32 groups for the predeclared next comparison. Leave the six-launch path in place for rollback. Job 13063 completed 0:0. No production decoder changed.

All reported device runs used MI210 (gfx90a) and image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
