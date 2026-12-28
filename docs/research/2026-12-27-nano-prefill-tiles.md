# Nano ordered prefill experiments · 27 December 2026

[Job 12422](https://github.com/n1024829/vllm-mi250/pull/91#issuecomment-8115270352)
put three kernels at 88.56–88.79% of summed GPU kernel time across eight
long prefill traces. Decode attribution failed review on that run. Use the
prefill ranking to choose tests only. The [isolated MI210 results](2026-12-27-nano-tile-results.md) cover individual kernels. See the [later integrated comparison](2026-12-28-nano-prefill-integrated.md) for full-model results.

## Independent candidates

Set `VLLM_CDNA2_NANO_4K=1` and `VLLM_CDNA2_NANO_PREFILL_4K=1` for the
ordered TP1 target with speculation off. Select a single value of
`VLLM_CDNA2_NANO_PREFILL_KERNEL` per fresh worker. Set it to `off` for
the original control and rollback. Leaving it unset now selects
`wide16_expert128` on the eligible 4K graph profile. Keep the default expert layout and disable
independent fusion, arithmetic, router and finalist switches. Decode,
verification and chunks of at most 16 rows retain the original launches.

| Value | Baseline share at 4,088 tokens | Hypothesis and risk |
| --- | ---: | --- |
| `mv2`, `mv4`, `mv8`, `mv16` | 42.43% | Share an 8×8 BF16 weight block across prompt tokens. Larger groups reuse more weights but require more registers and expose fewer independent programs. |
| `expert128` | 31.82% | Use the existing packed MXFP4 stream kernel on W1 and W2. Load 128 columns per iteration and accumulate four groups of 32 in order. Wider loads may increase register pressure. Nonmultiples of 128 fall back. |
| `panel2` | 14.38% | Decode a panel once per pair of tokens. Preserve the FP32 partial sums and flush boundaries. The separate router and packed experts stay unchanged. |

Shares cover entire baseline kernel names, including any calls outside the
eligible shapes. These are upper bounds on affected time. None of the
candidates repacks model weights or allocates a persistent second bank.
The BF16 projection retains its existing FP32 output temporary.

## CPU evidence and first GPU choices

Triton 3.7 CPU interpreter comparisons use the existing kernels as controls.
Check FP32 bits before rounding for BF16 projections, BF16 bits for both
packed expert passes and panel output bits on odd and even token counts.
The tests also cover fallback dispatch at 16 rows, the first eligible 17-row
case, tail masking, conflicting flags and reinitialisation.

Offline wave64 compilation for gfx90a with aligned pointers and FP fusion
disabled gave these vector register counts. No spills were reported.

| Kernel | Widths | Registers per work item |
| --- | --- | --- |
| `ordered_mv_tiled`, 2 / 4 / 8 / 16 tokens | 768, 1536, 3072 | 26 / 28 / 36 / 54 |
| `_panels` → `_panels_tiled`, trunc_signed | 768, 1536, 3072 | 70 → 73 |
| `_panels` → `_panels_tiled`, lookup | 768, 1536, 3072 | 83–84 → 83 |

An eight-output panel variant needed 75 registers for trunc_signed and
83 for lookup. Keep the 16-output tile for the first screen. Start with
`mv4` and `mv8` given their reuse and moderate register counts. The
compiler cannot establish occupancy, bandwidth or throughput on hardware.

## Qualification still required

Coordinate with the [#97 owner](https://github.com/n1024829/vllm-mi250/issues/97)
and keep [profiling](https://github.com/n1024829/vllm-mi250/pull/91) first.
Allow 30–45 MI210 minutes for isolated shape checks, then roughly 90–120
minutes per four-arm finalist comparison based on job 12422. Keep raw
receipts outside Git. Build a fresh wheel from a published draft revision.

1. Compare intermediate values, recurrent state, routes and exact greedy
   outputs including stops against the ordered baseline. Require chosen-token
   error within 0.10 nat. Include 16/17, full 512-row chunks, tails and both
   long prompts. Stop on any mismatch.
2. Verify actual launches of `ordered_mv_tiled`, `_expert_stream` or
   `_panels_tiled` on qualifying rows and the original path in decode.
   Record the expert `prefill_stream` dispatch counter for W1 and W2.
3. Time without tracing in both launch orders. Report prompt throughput,
   first-token latency, subsequent decode, medians, ranges, peak memory and
   spills. Retain a candidate only if it improves long-prompt latency in
   both orders without a repeatable decode regression. Otherwise restore
   `off` and document the negative result.

## Full-model development comparison

Compare `wide16` (16 tokens at output widths of at least 128) and
`wide16_expert128` (same plus the packed stream for W1 and W2) separately
against `off`. The [MI210 shape screen](2026-12-27-nano-tile-results.md)
found regressions at 24 outputs and mixed results at 72. Keep panels on
the original implementation. Use the scalar index, ordered 4K graph and
no fusion or speculation. Require parity, actual dispatch, exact timed
outputs and three warm trials per prompt in both orders. Compare long
first-token latency and decode speed separately. Restore `off` on drift,
a dispatch failure or a repeatable decode regression. Allow three hours
for two concurrent four-arm studies on separate MI210s.
