# Ordered QKV prefill on one MI210 · 28 December 2026

[Issue #156](https://github.com/n1024829/vllm-mi250/issues/156)
starts from the 16-token tile and streamed experts of
[#125](https://github.com/n1024829/vllm-mi250/pull/125).
Only the 32 recurrent layers' unscaled BF16 projections for Q, K and V
are in scope. The 512-row K projection cost about 12–13 ms in job 12623.
Multiplying by 32 layers and eight chunks gives roughly 3.2 s out of a
25.8 s first-token budget if the cost transfers to this model. The real
last chunk has 504 rows for a 4,088-token prompt.

## Component selection

Job 12650 at `a342354` exited 1 in 2m07s. The offline test looked for
literal scalar instructions. It failed on three compilations before
timing and did not record the opcode counts. Keep that failure. Check
actual instruction names including packed FP32 multiply and add. Reject
fused multiply-add, matrix and dot instructions. Require both FP32 and
BF16 bit comparisons independently of this check.

Job 12672 at [`ed0faae`](https://github.com/n1024829/vllm-mi250/tree/ed0faae209e000567196a87323e47f9a175eb128)
completed in 2m49s with five offline and two GPU tests.
The runtime and wheel SHA-256 digests were
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
and `40db1549bb530b729ea3f3c7dbb9d1b617d1b335b297343d00c419b94e46f625`.
Use the plan list in that revision, Torch seed 156, random FP32 normal
weights then inputs rounded to BF16, 3,072 columns, contiguous 17, 504
and 512 input rows. Include unaligned operands in the separate GPU
test. Compare with `ordered_mv_tiled` at 16 tokens, eight outputs,
one wave and one stage, FP fusion disabled. Warm each path once, then
use nine timed HIP event pairs in each order, including output cast.
Reject mismatches or spills before timing.

Each plan lists outputs per program, waves, groups of eight columns per
load, unroll and pipeline stages. Ratios divide candidate median time by
control median time. Use the larger ratio across orders at 17 rows
(limit 1.05) and across both orders at 504 and 512 rows (limit 0.90).
Pick the smallest qualifying large-row maximum.

| K plan | 17 rows | Large rows | Registers | LDS bytes | Waves/CU ceiling | Eligible |
| --- | --- | --- | --- | --- | --- | --- |
| 8, 1, 1, 1, 1 | 1.0278 | 1.1020 | 54 | 4096 | 16 | no |
| 4, 1, 1, 1, 1 | 1.1471 | 1.2794 | 42 | 2048 | 32 | no |
| 16, 1, 1, 1, 1 | 0.8790 | 0.4583 | 88 | 8192 | 8 | yes |
| 8, 2, 1, 1, 1 | 1.3014 | 0.9631 | 40 | 4096 | 32 | no |
| 16, 2, 1, 1, 1 | 0.5589 | 0.4176 | 50 | 8192 | 16 | yes |
| 16, 4, 1, 1, 1 | 0.5181 | 0.7395 | 47 | 8192 | 32 | yes |
| 8, 1, 1, 2, 1 | 1.0383 | 1.0296 | 50 | 4096 | 16 | no |
| 8, 1, 1, 4, 1 | 1.0152 | 1.0048 | 56 | 4096 | 16 | no |
| 8, 1, 1, 1, 2 | 1.0125 | 1.0576 | 54 | 4096 | 16 | no |
| 8, 1, 2, 1, 1 | 0.6197 | 0.6131 | 74 | 4096 | 16 | yes |
| 8, 2, 2, 1, 1 | 0.3844 | 0.3818 | 44 | 4096 | 32 | yes |
| 8, 2, 2, 1, 2 | 0.3988 | 0.3717 | 44 | 4096 | 32 | yes |
| 8, 2, 4, 1, 1 | 0.4261 | 0.3739 | 72 | 4096 | 28 | yes |
| 16, 4, 4, 1, 2 | 0.3011 | 0.3585 | 68 | 8192 | 28 | yes |

All fourteen plans matched raw FP32 and rounded BF16 bits with zero
spills. The first, matched-geometry check ranged from 0.941 to 1.102
across the six comparisons. Small differences between eligible plans
do not establish a ranking beyond this selection rule. Only the chosen
plan (16, 4, 4, 1, 2) advanced. Measure V and Q separately on this plan.
Both passed. Each used 68 registers and 8,192 B LDS with zero spills.
The driver reported a residency ceiling of seven workgroups (28 waves)
per CU. This is a resource bound. The selected K assembly contained
16 packed multiplies, 16 packed adds and seven unpacked FP32 adds.

## Selected projection timings

Times are diagnostic medians in ms (min–max). A is the original tile
and B the selected geometry. Each shape has one peak measurement
across AB and BA, repeated in both rows. After warm-up the harness
reset peak statistics and subtracted the initial live allocation from
the maximum live allocation after both orders.

For Q at 504 rows the job 12672 receipt records 9,388,032 bytes.
The FP32 output and BF16 conversion contain 9,289,728 bytes in total.
The measurement exceeds this payload by 98,304 bytes. The harness
did not record an allocation trace, so the cause is unknown. The
full-model peaks below come from separate measurements.

| Shape | Rows | Order | A | B | Peak bytes |
| --- | --- | --- | --- | --- | --- |
| K 9216 | 17 | AB | 1.301 (1.252–1.323) | 0.392 (0.389–0.405) | 940032 |
| K 9216 | 17 | BA | 1.304 (1.268–1.354) | 0.388 (0.388–0.401) | 940032 |
| K 9216 | 504 | AB | 12.461 (11.785–14.193) | 4.356 (4.351–4.368) | 27869184 |
| K 9216 | 504 | BA | 13.526 (12.109–13.987) | 4.354 (4.349–4.453) | 27869184 |
| K 9216 | 512 | AB | 12.175 (10.771–13.533) | 4.365 (4.353–4.376) | 28311552 |
| K 9216 | 512 | BA | 12.666 (11.407–13.919) | 4.360 (4.353–4.463) | 28311552 |
| V 4608 | 17 | AB | 1.353 (1.347–1.371) | 0.252 (0.249–0.261) | 470016 |
| V 4608 | 17 | BA | 1.341 (1.328–1.359) | 0.249 (0.248–0.264) | 470016 |
| V 4608 | 504 | AB | 3.990 (3.966–4.021) | 2.226 (2.221–2.234) | 13934592 |
| V 4608 | 504 | BA | 3.988 (3.961–4.068) | 2.228 (2.222–2.260) | 13934592 |
| V 4608 | 512 | AB | 4.023 (3.966–4.057) | 2.230 (2.227–2.236) | 14155776 |
| V 4608 | 512 | BA | 4.032 (3.960–4.071) | 2.230 (2.224–2.265) | 14155776 |
| Q 3072 | 17 | AB | 0.207 (0.205–0.333) | 0.202 (0.200–0.207) | 313344 |
| Q 3072 | 17 | BA | 0.205 (0.203–0.211) | 0.201 (0.200–0.212) | 313344 |
| Q 3072 | 504 | AB | 2.657 (2.612–2.707) | 1.524 (1.522–1.528) | 9388032 |
| Q 3072 | 504 | BA | 2.666 (2.618–2.704) | 1.526 (1.521–1.539) | 9388032 |
| Q 3072 | 512 | AB | 2.690 (2.653–2.719) | 1.530 (1.526–1.541) | 9437184 |
| Q 3072 | 512 | BA | 2.677 (2.662–2.707) | 1.528 (1.524–1.540) | 9437184 |

## Model checks

Job 12681 at `7ee423d89ddbbf4ccde1ffcd3bdc34242f6c35b9` integrated
`ed0faae` with `1dac937` privately. Wheel
`a713d7902c72b6df6fee2b42ae0ff10cdc523158f5301e10e870dbe5f7cad950`.
Job 12683 at `bfc04cc7e5a35b812e8aa27dfa017cbba3bc3613` repeated the checks on the selected
implementation. Wheel
`f97e917195a1ba6c4ab35755d6b8ec22446b4380fb5fb3e80b0ff0432d9e9bb7`. Both used the above runtime and the
locked Nano publisher checkpoint on one MI210. The integrated job
also passed 53 draft, three runtime CPU and ten GPU tests.

Use the 4K kit with TP1, one slot, 512-token chunks, ordered prefill,
scalar index and graph decode. Disable prefix caching, speculation
and decode fusions. Begin with five sealed prompts. For matched
histories of 16, 17, 504 and 512 tokens, compare the default, the
selected kernel and a restored default. Use eight greedy decisions.
The 16-row fallback made zero QKV launches. Each eligible chunk made
96 selected launches. All 558,514,176 eligible FP32 and rounded BF16
results matched in each job, with no spills. Check the original
projection operands as well as output words. Convolution history,
recurrent memory and readout, ordered expert IDs, gains, routing
margins, sparse selection, attention outputs and residuals matched.
Both jobs agreed on IDs, scores, top two and finishes, including
all four rollback checks.

## Unprofiled model timing

Use the two fixed workloads of `scripts/nano_prefill_compare.py`
and force the declared lengths with EOS ignored. Before timing,
verify 768 integrated projection calls per prompt and exact keys,
greedy decisions, scores, top two and finishes with a fresh rollback
request. The shape and state checks above also cover Q and V.
Compare fresh workers A B B A. Leave
`VLLM_CDNA2_NANO_PREFILL_KERNEL` unset for A (the default
`wide16_expert128`). Select `wide16_expert128_qkv` for B.
Rebuild the graph per input, warm once, then measure three trials.
Each warmup captures the graph with one fewer replay. Every timed
request replays seven or 127 times and reproduces the reference IDs.
Decode excludes the first token. Times and rates show medians
(min–max). Memory columns give maximum allocated and reserved
bytes over the measured trials.

| Tokens | Arm | TTFT s | Prompt t/s | Decode t/s | Elapsed s | Peak | Reserved |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4088+8 | A1 | 25.703 (25.686–25.703) | 159.05 (159.05–159.15) | 11.171 (11.168–11.173) | 26.329 (26.313–26.330) | 57899312640 | 58181287936 |
| 4088+8 | B1 | 22.114 (22.098–22.121) | 184.86 (184.80–184.99) | 11.274 (11.272–11.274) | 22.735 (22.719–22.742) | 57899312640 | 58181287936 |
| 4088+8 | B2 | 22.101 (22.096–22.108) | 184.97 (184.91–185.01) | 11.252 (11.251–11.256) | 22.723 (22.718–22.730) | 57899312640 | 58181287936 |
| 4088+8 | A2 | 25.717 (25.693–25.727) | 158.96 (158.90–159.11) | 11.168 (11.161–11.168) | 26.344 (26.320–26.353) | 57899312640 | 58181287936 |
| 3968+128 | A1 | 24.999 (24.992–25.005) | 158.73 (158.69–158.77) | 11.140 (11.137–11.141) | 36.398 (36.396–36.405) | 57899312640 | 58181287936 |
| 3968+128 | B1 | 21.476 (21.470–21.476) | 184.77 (184.76–184.81) | 11.190 (11.188–11.190) | 32.826 (32.820–32.827) | 57899312640 | 58181287936 |
| 3968+128 | B2 | 21.480 (21.478–21.482) | 184.73 (184.72–184.75) | 11.159 (11.158–11.164) | 32.859 (32.858–32.861) | 57899312640 | 58181287936 |
| 3968+128 | A2 | 24.994 (24.977–25.002) | 158.76 (158.71–158.87) | 11.153 (11.152–11.155) | 36.379 (36.364–36.390) | 57899312640 | 58181287936 |

Use B/A minus one on each paired median. The
[predeclared gates](https://github.com/n1024829/vllm-mi250/issues/156#issuecomment-8151505246)
require at least 3% lower TTFT with disjoint ranges, no more than
1% slower decode and no peak allocation increase in every row.

| Tokens | Order | TTFT | Decode | Extra peak bytes | Pass |
| --- | --- | --- | --- | --- | --- |
| 4088+8 | A1 B1 | -13.96% | +0.92% | 0 | yes |
| 4088+8 | B2 A2 | -14.06% | +0.75% | 0 | yes |
| 3968+128 | A1 B1 | -14.09% | +0.44% | 0 | yes |
| 3968+128 | B2 A2 | -14.06% | +0.05% | 0 | yes |

## What the component measurements predict

For the 4,088-token prompt, multiply seven 512-row medians and one
504-row median by 32 layers, then sum across Q, K and V. This puts the
original projections at 4.84 s in AB and 4.99 s in BA. With the new
geometry the same calculation gives 2.08 s in each order. If all other
work and the component costs were fixed, this would save 2.76–2.91 s.
The input distribution and surrounding kernels differ between the
component tests and the model. The isolated timings do not establish
how much of each end-to-end change came from an individual projection.

## Decision and rollback

Keep the selected geometry as a single-request opt-in. Time to first
token fell by 13.96–14.09% with disjoint ranges on both prompts in
both orders. Decode medians moved by +0.05% to +0.92%. The comparison
does not establish a decode speedup. Maximum allocated and reserved
memory stayed at 57,899,312,640 and 58,181,287,936 bytes respectively.
Job 12683 completed in 35m03s with exit code zero. Slurm accounting
showed no overlapping MI210 allocation on that host.

Unset the selector and construct a fresh worker to restore A, as in A2.
Explicit `off` also disables the 16-token and streamed-expert paths.
Neither default behavior nor the decoder changes. These measurements
do not qualify four requests, mixed prompt lengths, longer contexts,
speculation or combinations with the decode fusions.
