# Single-row BF16 projection stores on one MI210

29 December 2026 · [Experiment #210](https://github.com/n1024829/vllm-mi250/issues/210)

**Reject the direct BF16 store.** Removing 296 conversion launches
saved 0.668 ms per aggregate graph replay in the first order. This
missed the required 1 ms even though the timing ranges were disjoint.
The first order alone rules out promotion. No full model run or serving
change follows. Restore the original wrapper by omitting the helper.

## Scope and expectation

[Trace 12739](https://github.com/n1024829/vllm-mi250/blob/de5a3f5/docs/research/2026-12-28-nano-short-gdp.md#where-the-savings-came-from)
found 296 single-row unscaled BF16 projections in the D graph,
among 800 projection launches. Moving 19.42–19.47 tokens/s to 20
would require about 4.6–5.1 µs per eligible call if nothing else
changed. The first order saved 2.26 µs per call on average in
isolation. That result cannot determine a model rate.

A runs `ordered_mv.project` with tile size one. B launches the same
wave64 kernel with a BF16 destination. Both use the same eight FP32
lanes, reduction tree, one warp, one stage and disabled FP fusion. B
eliminates the FP32 intermediate and its separate cast, potentially
avoiding one write and one read of 799,776 FP32 words per replay.
This is logical traffic. Cache effects and actual HBM traffic were
not measured. Both arms still read the same 4,215,472,128 weight bytes.

## Reproduction and checks

Use [revision ca2523b](https://github.com/n1024829/vllm-mi250/commit/ca2523b4625b4478d678788415d77369f057d61e)
based on `73d7637`. The helper and GPU tests remain available there.
The [original protocol](https://github.com/n1024829/vllm-mi250/issues/210#issuecomment-8168464358)
requires exact words, no spills, disjoint ranges, no increase in peak
allocation and at least 1 ms median saving separately in both orders.

Enumerate two-dimensional unscaled BF16 layer weights in TP1 schema
order. Skip the router gates and any weights with a matching
`qscale_weight`. For K = 3,072 use 32 each of M = 3,072, 9,216, 4,608,
72, 24 and 1,536, 28 of M = 768 and eight each of M = 4 and 128.
The remaining matrices have M = 3,072 and K = 1,536 (32) or 768 (28).
With CUDA seed 210 generate one separate standard normal FP32 input
and matrix per call and round both to BF16. Repeat one case per shape
at an offset of one BF16 word for both operands.

Check every output bit, the original inputs and their addresses. Test
ties with even and odd low bits, adjacent values, carry, both signs and
masked rows. Separately take each finite BF16 upper word with FP32
low words 0, 32767, 32768 and 32769, including signed zeros and the
normal/subnormal boundary. For round-to-nearest-even increment the
upper word if the low word exceeds 32768 or equals it with odd upper
word. Native store and separate cast both matched this integer rule on
all 261,120 cases.

### Failures and corrections

Job 12747 stopped on a compiler guard before timing. The guard
rejected an integer multiply-add along with FP32 contraction.
The [offline check](https://github.com/n1024829/vllm-mi250/issues/210#issuecomment-8173967744)
traced one `v_mad_u32_u24` to shifted integer addresses. In 12761 all
11 shapes at both alignments matched that single instruction count,
eight FP32 multiplies, 15 FP32 additions, one ordered FP32 comparison
and a short store. These are counts in the compiled program, before
loop repetition. All reported 30 vector registers, 256 bytes of shared
memory and zero spills. The kernel and timing criteria stayed fixed.

In 12761, AB passed all correctness and rollback checks. The job
subsequently failed during the fourth profile. In BA the profiler
recorded 296 of 296 kernels for B, then 560 of 592 kernels for A,
including only 280 of 296 expected GEMVs. The cause of the incomplete
count is unknown. No BA timing or rollback from 12761 was accepted.

### Timing method

Before capture run each arm three times. Capture a graph per arm,
retaining all outputs. Negate the first input in place, check replay,
then restore the input and verify the original values and launch counts.
Profile separately from timing. Warm both graphs four more times. For
each order take eleven paired samples, timing 24 replays with HIP
events per sample. Divide each interval by 24. Record incremental
allocated peak during graph capture and initial replay. Recheck all
outputs, the original wrapper and unchanged inputs after timing.

## Diagnostic results

Job 12764 repeated BA only. Before each profile it filled every
output with NaNs and required replay to restore all BF16 words.
Both accepted orders recorded 296 projection and 296 cast launches
for A, and 296 projection launches for B. All seven GPU tests passed
in each job. The changed input, exact output, compiler, address,
rollback and launch checks passed for the two reported orders.

| Order and job | A median ms (range) | B median ms (range) | Saving ms |
| --- | --- | --- | --- |
| AB 12761 | 13.553 (13.541–13.557) | 12.885 (12.876–12.901) | 0.668 |
| BA 12764 | 13.558 (13.543–13.574) | 12.894 (12.884–12.911) | 0.664 |

The aggregate capture and replay peak fell from 1,650,688 to
1,633,280 bytes in each order. The model was never loaded. Neither
the timings nor the 17,408-byte reduction estimate end-to-end gains.
The helper and trial tests have been removed. The production wrapper
and earlier rejection decisions for #158 and #172 are unchanged.

### Build records

All jobs used one MI210 and runtime image SHA-256
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Each built a fresh wheel at the same candidate revision.

| Job | Elapsed | Status | Wheel SHA-256 |
| --- | --- | --- | --- |
| 12747 | 1m14s | failed compiler guard | `7510828a6343d4b0f9e59d779108a6783a84c7db2802ea563531b81d42847a09` |
| 12761 | 1m26s | failed second order profile | `8d694d7cdcae80b649846c87c8cd5261db591fe8b806e167d6821d1a81ce812b` |
| 12764 | 1m26s | completed reverse order | `92272f2824c788e030d63cdd09607fc92fdf90087b19c8cc753544d0950eeb5f` |
