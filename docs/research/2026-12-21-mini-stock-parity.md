# R1.1 Mini stock parity investigation, 21 December 2026

## CPU recheck of prior MI210 runs

All 16 untuned score records from both launch orders on 23d00c9 and 3282f22
match the [earlier](2026-12-14-review.md) ordinary eager and decode-graph
records exactly. Both profiles repeat across builds. All winners and streams
agree. The absolute score gaps in nats separate two effects.

| Decision | Default | Stock | Earlier unsplit stock |
| --- | ---: | ---: | ---: |
| 2 | 0.00000775 | 0.164523 | 0 |
| 6 | 0.00000045 | 0.054758 | 0.044079 |

- On the earlier stock trace, layer 0 attention first differed at both
  failures. At decision 2 the physical replay matched decode. Split and
  unsplit differed in 16 gated BF16 words. One split matched unsplit and
  unsplit matched the teacher. Splitting changes where local normalisation
  and BF16 rounding occur.
- Without splitting, decision 5 passed the score gate but layer 5 attention
  differed in 183 projected coordinates. On fixed inputs, changing the query
  bound changed 558 pre-gate words, two log masses and two gated BF16 words.
  At decision 6 the first difference moved to the layer 5 attention
  convolution. Replacing only lag one eliminated all 13 differing outputs.
  The history reconstruction found zero cache misses.
- These are archived measurements. The local archive contains summaries,
  without raw tensors for a new replay. Equal final scores support testing
  the same explanation on the new wheel. They cannot prove the internal
  path. The default also changes other kernels and all 16 teacher scores.

A [129-key CPU example](../../tests/draft_cpu/test_mini_split_rounding.py)
isolates the split effect. Give the first 64 keys score 0 and value -1,
and the next 65 score -0.5 and value +1. With zero gate and sink logits
the FP32 controls agree. Rounding the value-dot weights to BF16 gives
-0.11767578125 with independent maxima and -0.1181640625 with a running
maximum. This demonstrates a mechanism without reconstructing the model.

The [CPU launch test](../../tests/runtime_cpu/test_mini_teacher_tile_launch.py)
intercepts the actual unsplit reader and compiles its Triton kernel for
gfx90a without a device. The original singleton uses a 1 x 8 x 1 grid,
16 rows and four waves. The diagnostic singleton and teacher both use a
5 x 8 x 1 grid, 128 rows and eight waves. The singleton retains one query
and 133 keys. This checks dispatch and compilation, leaving device arithmetic open.

## Next discriminating test

After separate approval allow 35-50 minutes for the supervised Mini diagnostic
with the [M2.16 driver](https://github.com/n1024829/vllm-mi250/pull/30)
and this wheel. Use its optional `--teacher-tile` arm. Compare default, stock,
unsplit stock, unsplit stock with teacher geometry, stock, default in fresh
eager workers. Keep the fixed 128 + 16 fixture and all previous checks.
Only the fourth worker raises the singleton query bound from 1 to 144,
changing the launch grid and row tile from 16 to 128 rows. Actual sequence
lengths and masks remain unchanged. Require all 48 visits and 15 decode
tags per visit. Check decision 5 before interpreting decision 6. Confirm
on captured inputs, including the observed split count. Retain tensors privately.

Require matching top tokens and absolute gaps below 0.02 at every decision.
A passing intervention alone cannot qualify stock. Repeat the ordinary
profile checks in both orders before merge. No timing or default change.
Roll back by discarding the diagnostic worker, clearing probe flags and
restarting the default control. Stop on control drift or missing evidence.

## Integrated profile-switch qualification · 23 December 2026

PR #8 carried the R1.1 implementation while qualifying the revised M1.1
target planner. Slurm job `11996` ran on one MI210 gfx90a GCD of `electra019`
at PR #8 head `7d4caa8` in 18m23s with exit `0:0` (wheel SHA-256
`511820f9b1ab33545a8f2898a91b1b867351a94d7a5f0cfb4354f5cfdbf07028`). Both
in-process switch sequences exercised all seven attention functions and the
profile-keyed linear settings through the R1.1 call-time dispatch and returned
to the starting profile.

The four fresh isolation workers and six drift arms then passed. Default and
untuned each repeated exactly across the two orders and produced the same
greedy token streams on all ten probes. Maximum teacher gaps were
`7.7486e-06` nats default and `7.3761e-07` nats untuned; default layer 0/5
used 17/26 decode splits with 17/64 logical tiles, and untuned used zero split
programs with one tile. Raw evidence remains outside Git under
`runs/pr8/evidence/integrated-target-11996/`.

The later commit `08b47ea` in this PR only replaces `triton.next_power_of_2`
with an integer helper for the CPU runtime image's Triton placeholder and
loads the real Triton module in the offline compilation test; device
arithmetic and dispatch are unchanged. Final local pinned checks passed
785 `cpu`, 475 `draft_cpu` and 288 `runtime_cpu` tests; PR #8 completed 790
`cpu`, 477 `draft_cpu` and 287 `runtime_cpu` on the integrated tree.
