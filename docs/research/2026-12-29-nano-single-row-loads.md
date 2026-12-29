# Wider weight loads for single-token Nano GDP projections

29 December 2026 · [Experiment #220](https://github.com/n1024829/vllm-mi250/issues/220)

**Retire both widths.** Loading 16 columns saved 16.9–17.4 µs per
recurrent layer on one MI210. Loading 32 columns increased time by
39.6–39.9%. Neither qualified for a model test. The original weights,
decoder and serving settings are unchanged. Keep the #158, #172 and
#210 rejections.

## Decision

A uses the grouped single-row kernel from
[8264424b](https://github.com/n1024829/vllm-mi250/blob/8264424b803a9ea0c661cb4d993d706c18a84661/scripts/nano_short_gdp.py).
Each wave computes eight outputs and reads eight BF16 columns per
row at a time. B reads 16 or 32 columns, then restores successive
groups of eight in order. The input, six separate weight matrices,
eight FP32 accumulators per output, reduction tree, BF16 conversion
and return views stay fixed. The output projection depends on the
recurrent result and is outside this comparison.

The [declared gate](https://github.com/n1024829/vllm-mi250/issues/220#issuecomment-8175597704)
requires at least 32 µs lower median time, disjoint ranges, no peak
increase and zero spills in both orders. That would represent 1.024 ms
per token across 32 layers if all savings transferred. The 16-column
result scales to only 0.541–0.556 ms under that assumption. This
component study cannot establish model throughput.

| Width | Order | A median µs (range) | B median µs (range) | Saved µs |
| --- | --- | --- | --- | --- |
| 16 | AB | 237.794 (237.737–238.449) | 220.405 (220.358–220.599) | 17.389 |
| 32 | BA | 237.611 (237.426–238.007) | 332.357 (332.121–333.082) | −94.745 |
| 32 | AB | 237.906 (237.628–238.006) | 331.998 (331.747–332.282) | −94.091 |
| 16 | BA | 237.648 (237.458–238.300) | 220.732 (220.628–220.920) | 16.916 |

All eight graph captures and initial replays used the same incremental
allocation peak of 374,272 bytes per eight banks. No additional weight
copy was required. One bank contains 113,836,032 weight bytes. At
[MI210 peak bandwidth](https://www.amd.com/en/products/accelerators/instinct/mi200/mi210.html)
of 1.6 TB/s a single read would take about 71 µs. Dividing logical
weight bytes by each median gives 478.5–479.1 GB/s for A, 515.7–516.5
for 16 columns and 342.5–342.9 for 32. Actual cache and HBM traffic
were not measured.

## Loaded programs

One wave64 per eight outputs, one stage, FP contraction off.
The table reports static counts for aligned operands on gfx90a. HIP
reported a ceiling of 32 active workgroups per compute unit in all
six compilations. Actual occupancy was not measured.

| Columns | Global loads | Buffer ushort loads | FP32 multiply / add | Registers | LDS bytes |
| --- | --- | --- | --- | --- | --- |
| 8 | 8 ushort | 8 | 8 / 15 | 31 | 256 |
| 16 | 4 dword | 8 | 8 / 15 | 29 | 256 |
| 32 | 3 dwordx2 | 12 | 6 packed / 19 | 42 | 512 |

The 32-column program doubled shared storage and used more registers
and a different instruction mix. Static counts alone cannot explain
its regression. With operands shifted by one BF16 word, global loads
used ushort at all widths. Register counts were 31, 25 and 36, with
unchanged LDS sizes. Both alignments passed bitwise checks. Only
aligned operands were timed.

## Reproduction and rollback

Job 12773 completed 0:0 in 1m26s without a visible overlapping
allocation on the same host. Start with [3057f06](https://github.com/n1024829/vllm-mi250/commit/3057f069355faadb3dcd4d508f0cf77ca982f893)
on 73d7637. Private integration
`af41cdf29333ddfaeb7a2ffbf7a600c17cd45f8a` adds only the original
control script. Torch 2.13.0+rocm10.1.0, HIP 7.16.26385, Triton 3.8.0.
The runtime image SHA-256 was
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
The wheel SHA-256 was
`c73c58c67357d111595c8e3105dc4868c4efdee2e9d38bec820941079025ee57`.

1. Run the five runtime CPU checks and the two GPU cases in the
   corresponding tiers of `test_nano_wave_load.py` at 3057f06.
   Check independent ordered products before and after rounding.
   Exercise both alignments, matrix boundaries, ties, input integrity
   and guard rows. Both the single-lane cancellation witness and
   the final-tree witness returned 1, where summing the same inputs
   exactly would give 2.
2. Seed a CUDA generator with 220. For each of eight banks draw
   standard normal FP32 values and round to BF16, first one input row,
   then matrices with 3,072 columns and 3,072, 9,216, 4,608, 72, 24
   and 1,536 rows. Check all 56 addresses and operand hashes. Compare
   FP32 words at all three widths with six independent `ordered_mv`
   calls, repeating with a separate one-word-offset bank. Check
   compiled dispatch, zero scratch and spills, multiply and add,
   and no fused FP32, dot or matrix instructions.
3. In the table's order, warm each arm three times. Capture all eight
   banks including the cast and return views. Retain the outputs.
   Check replay after negating the first input in place, restore
   it and warm eight more times. Take nine paired HIP event samples
   of 32 graph replays per arm. Divide each time by 256 bank calls.
4. Verify all BF16 outputs against the original six products after
   timing. Release both graphs, repeat both references and require
   all input addresses and hashes to match. All four rollbacks passed.
   The experiment and its tests remain available at 3057f06. They
   were removed from the final change.
