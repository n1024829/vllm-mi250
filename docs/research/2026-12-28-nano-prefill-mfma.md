# Nano BF16 key projection on MI210 · 28 December 2026

**Diagnostic only.** Both matrix paths cleared the [#110 component screen](https://github.com/n1024829/vllm-mi250/issues/110).
Neither reproduced the ordered BF16 result on general inputs. The
fastest 504 and 512 row implementation was Triton. Direct substitution
failed at 17 tokens. A separate selective correction passed the
component, short model and two 4K checks. It missed every disputed
word in a separate adversarial test. Reject it as an exact replacement.
The original ordered projection remains the reference and default.

## Reproduction and dispatch

MI210 job 12623 completed in 153 s at
`51253591011a54b391a9ee988ef8cc09f7c76b21`. Two focused runtime tests
passed. The pinned image was
`e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Wheel SHA-256 was
`fce77dbccef8e4227414baf697835c93b72b9ebbaa44defa6dd58c6f8c996d1e`.
Torch 2.13.0+rocm10.1.0, HIP 7.16.26385 and Triton 3.8.0 reported
MI210 and gfx90a. There was no checkpoint or second weight bank.

1. With Torch seed 91 draw CUDA integer input and weight tensors with
   `torch.randint(-4, 5, shape, device="cuda")` at 512 × 3,072 and
   9,216 × 3,072. Then draw independent standard normal tensors in the
   same order without reseeding. Cast each to BF16. Slice the same
   first 17, 504 and 512 rows for every arm.
2. Run the original one-row kernel and the [16-row ordered control](https://github.com/n1024829/vllm-mi250/blob/a8fc98c/src/vllm_cdna2/models/mistral5_nano/ordered_mv.py)
   with one wave, one stage and FP fusion disabled. Run
   [multiply and compare](../../scripts/nano_prefill_mfma.py) on the
   same operands. Verify FP32 accumulators and the final BF16 casts
   before timing. Use `TORCH_BLAS_PREFER_HIPBLASLT=0`. Record a
   rocBLAS trace with `ROCBLAS_LAYER=1` and profile the 512-row calls.
3. Start another process with tracing off. Require identical summaries
   on all six probes, warm both kernels, then time seven alternating
   pairs in each order on the normal inputs. Device event times include
   the final BF16 conversion. Reset allocator peaks before each set.
   The 17-row case pads Triton's row tile. The 504-row case exercises
   the tail of a 4,088-token request.

The actual Triton device event was `_project.kd`. All three compiled
variants emitted `v_mfma_f32_32x32x8bf16_1k`. Triton reported 64
registers, zero spills and 8,192 bytes of shared memory for the matrix
kernel, compared with 54, zero and 4,096 for the ordered tile.
The library trace reported `rocblas_gemm_ex` with T,N operands,
BF16 input and FP32 output and compute types at all three shapes.
The 512-row device kernel contained `MT64x32x64_MI16x16x16x1`.
To check actual instructions, strip the event's `.kd` suffix and
match the entire symbol (SHA-256
`0410fd6be4324abbd7c93249a22330ec62acf08f34230196a9d72cf4301f5ee8`).
Unbundle the image's gfx90a BF16 HPA Alik/Bljk contraction objects
with LLVM and disassemble from that global function up to the next
distinct global function address. Include the preloaded entry point.
The generic and CU104 objects contain the same 5,888 bytes (SHA-256
`e50d3280d91d6c9a675a1710d0a0d520fcd73f4e35d1230ac7ebc46351eae221`).
Both contain 40 static `v_mfma_f32_16x16x16bf16_1k` instructions.
The metadata reports wave64, 120 VGPRs, 64 SGPRs, no spills, zero
private bytes, and 13,824 LDS bytes per workgroup. With 64 KiB of LDS
this permits at most four resident groups per CU. See the [later measurements](#hardware-occupancy-on-the-512-row-projection)
for achieved occupancy.

## Numerical differences

Every small integer dot matched FP64 exactly. Both ordered implementations
were identical on every probe. All results satisfied the stated forward
error bound for FP32 accumulation. This loose bound catches implementation
defects and cannot establish model quality. For each changed BF16 element
compare the FP64 dot rounded through FP32 with the two results.

| Rows | Path | FP32 changes | BF16 changes | Ordered matches | Trial matches | Neither | Max absolute FP64 error |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 17 | Triton | 144,596 | 47 | 27 | 17 | 3 | 0.000313073 |
| 17 | rocBLAS | 144,851 | 48 | 28 | 16 | 4 | 0.000262447 |
| 504 | Triton | 4,289,980 | 1,385 | 881 | 440 | 64 | 0.000339558 |
| 504 | rocBLAS | 4,293,048 | 1,392 | 884 | 436 | 72 | 0.00031817 |
| 512 | Triton | 4,358,138 | 1,408 | 893 | 449 | 66 | 0.000339558 |
| 512 | rocBLAS | 4,361,277 | 1,412 | 892 | 445 | 75 | 0.00031817 |

## Component times

Each value gives the median and minimum–maximum in milliseconds. A is
the 16-row ordered tile, B is the named matrix kernel. Peak extra bytes
are the allocator increase for the pair, excluding already live tensors.

| Rows | B | A first | B second | B first | A second | Peak extra bytes |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 17 | Triton | 1.334 (1.288–1.414) | 0.173 (0.171–0.176) | 0.173 (0.171–0.188) | 1.307 (1.287–1.391) | 940,032 |
| 17 | rocBLAS | 1.279 (1.243–1.352) | 0.138 (0.137–0.143) | 0.140 (0.136–0.140) | 1.298 (1.278–1.338) | 940,032 |
| 504 | Triton | 13.173 (12.359–13.384) | 0.625 (0.624–0.632) | 0.627 (0.623–0.629) | 12.762 (11.200–13.927) | 27,869,184 |
| 504 | rocBLAS | 12.843 (11.469–13.372) | 0.842 (0.834–0.845) | 0.839 (0.836–0.849) | 13.051 (12.090–14.513) | 27,869,184 |
| 512 | Triton | 12.382 (11.546–13.273) | 0.629 (0.627–0.632) | 0.628 (0.627–0.632) | 12.528 (12.104–13.172) | 28,311,552 |
| 512 | rocBLAS | 13.077 (12.028–14.164) | 0.848 (0.837–0.854) | 0.842 (0.830–0.847) | 13.106 (12.193–13.916) | 28,311,552 |

At 512 rows the Triton median corresponds to approximately 46 TFLOP/s
using two operations per multiply-add. The isolated delta is about
12 ms per 512-row call. Even 256 comparable calls would save only about
three seconds if all savings reached the critical path. The earlier
[ordered prefill comparison](https://github.com/n1024829/vllm-mi250/blob/a8fc98c/docs/research/2026-12-28-nano-prefill-integrated.md)
measured about 26 s to first token at 4,088 input tokens. Directly
measure the model only if numerical checks permit.

## Model diagnostic and rollback

Use the #125 wide control with streamed experts, graph, scalar indexing
and no speculation. Change only GDP K on prompt chunks with more than
16 live tokens. Verify the 16-row fallback and 17-row tail first.
Compare identical-operand FP64 dots on disputed outputs, convolution
history, recurrent state, residuals, routes, scores and decisions.
Stop on unexplained drift or changed route order under #105. Disable
the private probe, invalidate graphs, clear caches and rerun the ordered
request. The runtime default and publisher arithmetic remain unchanged.

The first integration attempt (12647 at `8a3e1e4`) passed five sealed
controls and the 16-row fallback with exact rollback. At 17 rows the
control failed the probe's dispatch-count assertion before any matrix
candidate ran. The standard profile workloads only use initial
optimised chunks with at least 33 rows. A 17-row **first** chunk
runs 32 recurrent prefill kernels and routes the eight attention
layers through the small-context fallback. The probe must verify
each attention call separately and require 32 total prefill dispatches
there. The 504- and 512-row first chunks still require 40.

## Model rejection at 17 tokens

Job 12651 on 28 December 2026 failed the declared decision check.
The rollback completed before the check. Use the same image as 12623,
wheel SHA-256
`ca10a72fc8fc8039d1ecfe464e01ee70b1c8811b47c58e9c170d430c71e031da`
and private integration `8a3e1e480752f0c1f49a260df29a3287a9c1c8ed`
of `e317681`, `a8fc98c` and `5125359`. One MI210, TP1, 4K graph,
512-token chunks, scalar indexing, `wide16_expert128`, depth zero.
Run the five eight-token controls and then the #125
`repeated_prompt` fixtures, eight forced-length greedy decisions each.
Invalidate the graph and clear state before each request.

The private probe computed both projections on the same input for
every target GDP `wk` call above 16 rows. Only the trial passed the
Triton output on to the model. Record both trajectories at the key
input, key output, convolution, memory, GDP output, residuals and router.
Independently verify top ten and gains on each arm. Remove the probe,
invalidate the graph, clear state and repeat the ordered request before
checking trial acceptance.

- Five controls passed. At 16 tokens neither arm used MFMA. Decisions,
  intermediate observations and scores matched. At 17 tokens each arm
  dispatched 32 GDP prefill calls and eight fallback attention calls.
  The trial dispatched 32 matrix projections. The driver reported a
  limit of eight resident workgroups per CU for the loaded 256-thread
  function. This is a ceiling. The instruction was
  `v_mfma_f32_32x32x8bf16_1k`, with 64 registers, zero spills and
  8,192 bytes of LDS.
- **Identical operands** produced 1,104 disputed BF16 words in 5,013,504
  dots (0.0220%). All disputed Triton FP32 sums passed the forward
  error screen. Recompute just these dots from both BF16 operands in
  FP64, then round through FP32 to BF16. The ordered result matched
  729, Triton matched 324, and 51 matched neither. At layer zero, row
  zero, column 4,256 the FP64 sum was 0.016784577281214297. The BF16
  neighbors were 0.0167236328125 and 0.016845703125. Their midpoint
  was 0.01678466796875. The ordered result rounded down and Triton up.
- **Propagated differences** first reached the GDP output and residual
  at layer zero, zero-based row 11. All 32 final memory tensors differed.
  At layer five, gains first changed at row 5 and IDs at row 13. Across
  476 routed rows, 359 changed ordered IDs, 196 changed membership,
  and 448 changed gains. Do not mix the 4,089,781 changed key outputs
  across trajectories with the identical-input count above.
- The first three choices agreed with maximum score difference
  0.0677301 nat. At decision four the top two exchanged places. The
  ordered margin was 0.021146 nat and the trial margin was 0.382909.
  On that **same history** the reference winner moved by 0.254768 nat
  and the other token by 0.149287 nat. Both exceed 0.10. The logged
  0.486271 maximum over all eight selected scores includes divergent
  histories and is unsuitable for a paired likelihood claim.

Both ordered rollbacks reproduced all eight IDs and scores exactly.
Reject the direct substitution. The changed expert order and free
completion stop the study before the longer cases, held-out tests and
model timing. No model switch was installed. Both original component
failures and the failed 12647 dispatch check remain above.

## Selective ordered recomputation

[Declared screen](https://github.com/n1024829/vllm-mi250/issues/110#issuecomment-8147928284)
on one MI210, job 12664 at `c4570682bee20ba746c0ac0eeb9a68af3b2e60ec`.
Same runtime as 12623, wheel
`98028085a5ab92928a3aeed9b8d61f1df007e0d60e83b7d8ee2a88aefdaa1ca7`.
Three focused runtime tests passed. No model was loaded.

1. For the matrix sum z also accumulate the absolute product sum M
   by BF16 MFMA with FP32 accumulators. Set r = max(M/2097152, |z|/32768).
   Select dots where z−r and z+r round to different BF16 bit patterns.
   Compact the indices with `nonzero`, recompute those sums in the
   original order and cast to BF16. **This empirical radius can miss
   disagreements.** It supplies no worst-case guarantee.
2. Repeat the integer and Gaussian inputs above. Then reset the seed to
   110 for a second Gaussian pair. Draw the next Gaussian pair and copy
   each left half over its right half, negating the copied weights only,
   to stress cancellation at 17 rows. Check both operand hashes, finite
   results, sorted unique indices, every BF16 word including signed zero
   and FP32 bits for the selected dots. Verify scalar and tiled FP32 agree.
3. At 17 rows deliberately restore one disputed Gaussian word. The
   comparator caught exactly one difference. Repeat the ordered control
   after every case and timing order. All rollbacks matched.

| Inputs | Rows | Disagreements before correction | Selected | Misses after correction |
| --- | ---: | ---: | ---: | ---: |
| Integer | 17 / 504 / 512 | 0 / 0 / 0 | 32,392 / 963,220 / 978,278 | 0 |
| Gaussian 91 | 17 / 504 / 512 | 47 / 1,385 / 1,408 | 5,270 / 155,058 / 157,550 | 0 |
| Gaussian 110 | 17 / 504 / 512 | 57 / 1,563 / 1,587 | 5,149 / 155,427 / 157,962 | 0 |
| Cancellation | 17 | 155,672 | 156,672 | 0 |

All 161,719 disagreements among 28,717,056 dots were selected. The
repair processed 2,766,978 dots, including every cancellation dot.
At 512 rows on Gaussian 91 the fraction was 3.34%. The screen emitted
`v_mfma_f32_32x32x8bf16_1k` with 85 registers and 8,192 B LDS.
Repair used 37 registers and 256 B LDS. Both reported zero spills.

### Diagnostic component time

Reset the seed to 91 and reproduce the Gaussian pair. Interleave A
(ordered tile 16 from #125) and B (screen plus repair) in the stated
order. Use three warmups and nine measured pairs per order. Synchronized
host clock includes allocation, selection, index compaction, repair,
launches and final BF16 casts. Compare bits after stopping the clock.
Times in ms show median (min–max). Memory is peak additional Torch
allocation in bytes from the start of each operation.

| Rows | Order | A | B | A/B | Bytes A / B |
| ---: | --- | --- | --- | ---: | --- |
| 17 | AB | 1.420 (1.384–1.468) | 0.437 (0.429–0.456) | 3.25 | 940032 / 982528 |
| 17 | BA | 1.411 (1.372–1.462) | 0.438 (0.432–0.441) | 3.22 | 940032 / 982528 |
| 504 | AB | 13.269 (12.409–13.671) | 2.422 (2.399–6.822) | 5.48 | 27869184 / 29515776 |
| 504 | BA | 14.069 (12.531–14.630) | 2.443 (2.404–2.496) | 5.76 | 27869184 / 29515776 |
| 512 | AB | 13.330 (11.227–14.233) | 2.453 (2.432–2.465) | 5.43 | 28311552 / 29884416 |
| 512 | BA | 13.101 (12.149–14.363) | 2.434 (2.414–2.485) | 5.38 | 28311552 / 29884416 |

Proceed only to instrumented model comparisons. The 512-row result
cost an extra 1,572,864 B of peak allocation. Selection rate depends
on the operands. Check real keys, state, sparse attention, expert order,
gains and decisions before timing. No end-to-end speed claim follows.

## Corrected model projections

MI210 job 12667 finished in 6m43s. Local integration
`5e60c04e08c3bf6cffe0905fb3ab41ae4b4c2cab` used `406af9b`,
#125 at `b8cc593` and #147 at `c457068`. Same runtime as 12623, wheel
`7ec536474b3a2eca3f8953c5af78ba50017a0551e94dd782febd41a110cf618c`.
Repeat the ordered TP1 model experiment above, including the five
short controls and graph invalidation before each request. On each
active key projection compute the ordered and matrix paths on the
same layer input, then use the corrected BF16 word for the trial.
Count misses before comparing to the independent ordered trajectory.

| Prompt rows | Key calls | BF16 words | Raw disagreements | Recomputed | Remaining |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0 | 0 | 0 | 0 | 0 |
| 17 | 32 | 5,013,504 | 1,128 | 121,060 | 0 |
| 504 | 32 | 148,635,648 | 30,401 | 3,453,433 | 0 |
| 512 | 32 | 150,994,944 | 30,877 | 3,507,922 | 0 |

All 62,406 disputed words were in the mask. Recomputing 7,082,415 of
304,644,096 dots (2.32%) sufficed on these inputs. At 17 rows, job
12651 compared local sums along a diverging trajectory. Job 12667
feeds corrections into each successive layer. Different inputs later
in the network make the two raw disagreement counts incomparable.

On each of the three active prompts, exact matches included the 32 key
inputs and outputs, final three convolution history rows, final recurrent
state and GDP output, eight sparse index arrays and attention outputs,
44 block outputs and 28 sets of ordered expert IDs, gains and boundary
margins. Independently reconstruct the bias-adjusted ranking with a
stable descending sort and check the gains from the selected sigmoid
scores. The 17-row case used the eight fallback attention calls and
32 GDP calls. Both larger cases recorded 40 prefill calls. The driver
reported a ceiling of five resident groups per CU for the loaded screen
function. It used the same BF16 MFMA instruction and compiler resources
as in 12664. The ordered repair had zero spills.

At all four sizes the trial and the restored control reproduced all
eight greedy IDs, selected scores, top-two records and stops. Preserve
the original 12651 failure. These finite checks permit the
[separate 4K diagnostic](https://github.com/n1024829/vllm-mi250/issues/110#issuecomment-8149361703)
only. A mask miss on another input remains possible. No runtime switch
or performance claim follows.

## Diagnostic 4K comparison

Job 12671 tested the private integration
`134f4c915a63a07362510c6c70264f06854f6f04` on one MI210. Reconstruct
with main `f85d589`, #125 at `b8cc593` and #147 at `34e2f1f`. The matrix
code is identical to `c457068`. Use the same image as 12623. Wheel SHA-256
`d16bee5b3d13f56aff15b4c57c5eafd7a4e43585042dcc75da2b262c1f029cba`.

Use the two `scripts.nano_prefill_compare` histories with 512-token
chunks, scalar indexing, graph decode and 4,096 context. Force the
stated lengths, with no prefix reuse, proposals or decode fusion.
A uses `wide16_expert128`. B intercepts only the 32 GDP key projections
above 16 rows and applies `screen`, `repair` and BF16 conversion. Leave
the weight bank intact. Each worker first reproduced five short controls.

In a separate scored worker, run A, then B, then restore A for each
history. Invalidate the graph before each request. Check B on its actual inputs against
the original linear operation before returning each projected tensor.
All 256 projections per input matched bitwise, including signed zeros.
Both B and rollback matched IDs, chosen scores, top two and stops on
all 136 decisions. The rollback ran without the projection hook.

Run fresh workers A B B A. For each history discard one cold request
and record the next three, with no score return or event instrumentation.
Require unchanged IDs, expected prefill counts and 7 or 127 warm graph
replays. Decode counts only intervals after the first token. Values
are median (min–max). Peak allocated memory was 57,899,312,640 bytes
in every warm trial.

| Input+output | Arm | TTFT s | Prompt tokens/s | Decode tokens/s | Elapsed s |
| --- | --- | --- | --- | --- | --- |
| 4088+8 | A1 | 25.833 (25.819–25.836) | 158.25 (158.23–158.34) | 11.201 (11.200–11.208) | 26.458 (26.443–26.461) |
| 4088+8 | B1 | 22.882 (22.881–22.883) | 178.66 (178.65–178.66) | 11.188 (11.185–11.189) | 23.507 (23.507–23.509) |
| 4088+8 | B2 | 22.896 (22.884–22.896) | 178.55 (178.55–178.64) | 11.163 (11.163–11.164) | 23.523 (23.511–23.523) |
| 4088+8 | A2 | 25.791 (25.789–25.793) | 158.50 (158.49–158.52) | 11.238 (11.235–11.240) | 26.414 (26.412–26.416) |
| 3968+128 | A1 | 25.116 (25.090–25.138) | 157.98 (157.85–158.15) | 11.150 (11.149–11.151) | 36.507 (36.479–36.528) |
| 3968+128 | B1 | 22.250 (22.248–22.253) | 178.34 (178.31–178.35) | 11.152 (11.143–11.157) | 33.641 (33.632–33.647) |
| 3968+128 | B2 | 22.267 (22.265–22.279) | 178.20 (178.11–178.21) | 11.130 (11.129–11.133) | 33.677 (33.675–33.690) |
| 3968+128 | A2 | 25.087 (25.065–25.096) | 158.17 (158.11–158.31) | 11.212 (11.212–11.216) | 36.414 (36.389–36.423) |

Slurm recorded completion in 34m47s. Median TTFT decreased by 11.42%
and 11.23% at 4,088 tokens, and by 11.41% and 11.24% at 3,968 tokens.
The TTFT ranges were disjoint in every pair. Median decode changes
ranged from −0.73% to +0.01%. All four pairs passed the diagnostic
criteria of at least 5% lower TTFT, at most 3% slower decode and at
most 32 MiB extra peak allocation. These are two fixed histories.
Independent quality evidence under #105 remains necessary. The
short-prompt target-only throughput milestones require separate runs.

## Failed exactness stress test

[Predeclared construction](https://github.com/n1024829/vllm-mi250/issues/110#issuecomment-8149622588).
Job 12673 on one MI210 at `a1151307c3673b3013e2b483c4b286f9dbb62b9f`,
same image as 12623, wheel SHA-256
`d5297acb61b31d4d89607ae02c0dbd3314319caa4ad4c8ef6a0a54bb3aa69d18`.
Three runtime tests passed. The stress check **failed** with exit 1
after 2m20s. It ran without a model or timing.

Set all 17 × 3,072 input entries to BF16 one. Initialize a weight
row with zeros. Write 1, −1, 2⁻⁴, 2⁻¹² and −2⁻¹⁷ at indices 0 to 4
and 2⁻²⁴ at every eighth index from 8 through 3,064. Test both signs
at scales 1/16, 1 and 16. For each of these six rows add a paired
control swapping indices 1 and 8. Repeat the 12 rows 768 times.
Check exact dyadic sums, scalar and tiled lane order, the actual
`v_mfma_f32_32x32x8bf16_1k` instruction and both BF16 bit patterns.

| Unit-scale positive row | Ordered FP32 | Exact sum | Matrix FP32 | Selected | Missed |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repeated ties | 0.06273651123046875 | 0.06275933980941772 | 0.06275933980941772 | 0 | 13,056 |
| Swapped control | 0.06275933980941772 | 0.06275933980941772 | 0.06275928020477295 | 0 | 0 |

In lane zero, 383 half-ULP additions round back to one before the
final reduction cancels the leading terms. The exact dot lies on the
other side of the BF16 midpoint. Even the exact sum with the chosen
radius rounds to 0.06298828125 at both endpoints. The ordered result
rounds to 0.0625. Swapping the two elements cancels the large terms
early in the same lane. Both methods then agree in BF16.

All six repeated-tie variants missed every disputed word, 78,336 in
total. No paired control disagreed. These repetitions check device
behavior across the tensor. They do not estimate the frequency of
such inputs in the model. Forcing all 156,672 positions through the
ordered repair reproduced every reference FP32 bit, with zero spills
and unchanged operands. The final zero-miss assertion correctly failed.

Reject universal equivalence. Keep the failed test, its original radius
and the 12651 failure. Any further study of this filter is restricted to
the opt-in arithmetic protocol under ADR 0002, subject to independent
#105 calibration and held-out gates. There is no runtime selector.

## Hardware occupancy on the 512-row projection

Job 12678 failed with signal 6 after the runtime tests, before a
counter measurement. LLVM reported duplicate option registration.
The image resolves the default profiler through the development SDK.
The core and development copies of the compiler library have distinct
inodes and the same build ID. For the retry select the profiler and SDK
from the core package using its ROCm root and SDK soname version 1.
Job 12687 passed compiler startup but stopped before measurements.
Its string check rejected the core package's symbolic link to the
development copy of the profiler SDK. For the retry require a single
mapped file for each of the compiler, profiler and tool. Verify file
identity through the links and check all three SHA-256 digests before
and after the study.

Job 12689 completed in 2m21s on one MI210 at `8a82a79ee95eff3e964baf03fd4230733893efc9` used
the same runtime as 12623 and wheel
`6225e5c696998a9eeb22df48c5c65c4557902e3af8c98a78edf9ad949f70b131`. Reuse the 512-row Gaussian
screen at seed 91. For each of eight repetitions request
`MeanOccupancyPerCU` via `rocprofv3`. Require the rocBLAS event
symbol from 12623 and the four Triton kernel names, one agent,
40 distinct dispatch IDs and eight finite positive counter values per
kernel. Report median (min–max). The rocBLAS register and LDS values
come from the earlier code object match. The others come from the
loaded functions, all with zero spills.

| Kernel | Mean waves/CU | VGPRs | LDS bytes |
| --- | --- | --- | --- |
| rocBLAS | 14.729 (14.618–14.895) | 120 | 13824 |
| Ordered 16-token tile | 10.245 (9.559–10.965) | 54 | 4096 |
| Triton matrix product | 21.823 (21.784–21.909) | 64 | 8192 |
| Screen | 15.283 (15.264–15.307) | 85 | 8192 |
| Ordered repair | 25.011 (23.397–26.933) | 37 | 256 |

The counter CSV also reports the following dispatch metadata. For
each kernel these fields were constant across all eight launches.

| Kernel | Grid | Group | LDS block B | Scratch B | VGPR | Accum VGPR | SGPR |
| --- | --- | --- | --- | --- | --- | --- | --- |
| rocBLAS | 589824 | 256 | 13824 | 0 | 120 | 8 | 80 |
| Ordered | 2359296 | 64 | 0 | 0 | 56 | 0 | 32 |
| Triton product | 294912 | 256 | 0 | 0 | 64 | 0 | 32 |
| Screen | 294912 | 256 | 0 | 0 | 88 | 0 | 64 |
| Repair | 1260416 | 64 | 0 | 0 | 40 | 0 | 32 |

Keep the two sources separate. For example, the screen reports 85
registers and 8,192 B shared memory in Triton, and 88 VGPRs and zero
LDS block bytes in the dispatch record. The latter field alone would
miss the compiler's shared-memory requirement. The library's dispatch
record gives 80 SGPRs against 64 in its code object. Use the measured
wave counts for occupancy. The 256-thread rocBLAS group contains four
waves, so the four-group LDS ceiling above allows 16 waves per CU.
The median of 14.729 is approximately 92% of that ceiling. The screen
recorded a median of 15.283 waves per CU against a driver ceiling of
20. Neither ratio measures the fraction of cycles spent on MFMA.

All eight repetitions reproduced 1,408 changed BF16 words for the
Triton matrix product, 1,412 for rocBLAS and 1,408 before repair in
the screen. Recomputing 157,550 selected dots restored the ordered
BF16 result on this input. The original operands and final ordered
FP32 rollback matched exactly. These are diagnostic counter runs.
The repeated-tie counterexample remains a failure.

## Calibration on independent histories

On 29 December 2026 Slurm job 12744 completed on one MI210 in
50 min 37 s. Another calibration occupied the second GPU on that
host. Use this run for numerical checks only. The
[registered draw](https://github.com/n1024829/vllm-mi250/issues/105#issuecomment-8153720167)
used the original filter at `c457068` in private integration
`2c81b88b1f96c75794b9c7a9291a9db53a161271`. Keep the same pinned
checkpoint, tokenizer and image `e8557794`. Job 12688 aborted at
LLVM startup. Job 12691 imported Torch first and checked 1,104
distinct histories across three draws before model evaluation.

The [reference check](https://github.com/n1024829/vllm-mi250/issues/110#issuecomment-8166928083)
kept both earlier failures. Job 12694 ended with signal 9 after
12 pairs. Job 12721 stopped on the input check after 16 pairs.
Job 12740 checked all seven input hashes, repeated the first prose
and retrieval pairs, and used the sealed receipts for the other
14 pairs. Five controls and ordered rollback passed. A deliberate
fault failed as required. The initial local reviewer confused a
Python tuple with its JSON array. Check the original tuple type,
registered digest and full JSON representation before admission.
The reference wheel SHA-256 was
`b52924afcd3b0b86524a8ea94d76d192ceae29daebac43edcf6dc5c2f45b314d`.

Use eager TP1 with 512-token chunks, ordered wide prefill and streamed
experts. Disable graph replay, prefix reuse and MTP. Alternate launch
order by prompt index within each workload. Compare the ordered
projection with the repaired matrix result on every eligible key.
Keep the original mask radius. Stop on any residual BF16 difference
and save the disputed dot and its FP64 calculation for diagnosis.
Check the full teacher logits for 32 positions per prompt and
independently run greedy generation. Require the registered
reference scores, output IDs, stops and grades. Compare both routing
histories including gains and mixed outputs. The 12744 wheel SHA-256
was `e2b27a2d66aa81129814d73efbdec43ad44e24a95c73c965c044a6b985470529`.

| Workload | Teacher positions | Maximum KL | Natural stops per arm | Correct per arm |
| --- | ---: | ---: | ---: | ---: |
| Prose | 128 | 0 | 4/4 | Ungraded |
| Code | 128 | 0 | 4/4 | 4/4 |
| Reasoning | 128 | 0 | 4/4 | 4/4 |
| Retrieval at 3,584 tokens | 128 | 0 | 4/4 | 4/4 |

The 2,560 matrix launches and matching repairs checked
8,826,716,160 dots. The mask selected 203,203,190 (2.30%) and
caught all 1,802,054 changed BF16 words in this sample. Teacher
logits agreed. Top ten overlap was ten at every position.
Target negative log probabilities, winner log probabilities,
greedy trajectories and routing agreed. Five short controls and
fresh ordered rollback passed. Both peaks were 58,152,810,496
allocated bytes. Calibration leaves the earlier 78,336 missed
stress cases intact. The separate held-out draw required the #105 positive control.
See the [final evaluation](#held-out-evaluation) below.

## Incremental value against the newer ordered keys

The 11% diagnostic TTFT reduction in 12671 used an older control.
[The ordered QKV measurements](https://github.com/n1024829/vllm-mi250/blob/bd35c90/docs/research/2026-12-28-nano-qkv-prefill.md#selected-projection-timings)
change the estimate. For 4,088 tokens, multiply seven 512-row key
medians and one 504-row median by 32 layers. This gives
1.117 and 1.116 s for ordered keys in AB and BA. Applying the same
calculation to the corrected Gaussian component in 12664 gives
0.627 and 0.623 s. At fixed costs elsewhere the difference would
be about 0.49 s, or 2.2% of the 22.114 and 22.101 s ordered QKV
TTFT medians. Even eliminating the entire estimated key cost
would save only about 5% of those medians.

These inputs and runs differ. Real activations can change the
number of repairs and synchronization costs. The calculation
motivates prioritizing other work while numerical checks run.
A deployment comparison would require fresh matched measurements
against the strongest retained configuration in both orders.

## Held-out evaluation

31 December 2026 UTC. The corrected key projection passed the
[registered performance-mode quality checks](https://github.com/n1024829/vllm-mi250/issues/105#issuecomment-8188944812)
on all four slices. Keep it diagnostic. The adversarial failure in
12673 rules out exact replacement, and the previous 4K screen used
an older baseline. No installed path or default changes.

Use the original filter at `c4570682bee20ba746c0ac0eeb9a68af3b2e60ec`
in private integration `2c81b88b1f96c75794b9c7a9291a9db53a161271`.
The 352 positive-control pairs and separate calibration in 12744
passed before admission. Freeze the [independent draw](https://github.com/n1024829/vllm-mi250/issues/105#issuecomment-8153720167)
and alternate reference-first and candidate-first within each slice.
Score once after verifying all 12 ranges. Prompt lengths were 49–50
tokens for prose, 55 for code, 53 for reasoning and 3,584 for retrieval.

| Workload | Paired prompts | Teacher rows | Perplexity on both arms | Free decisions | Stops | Caps | Covered | Shared misses | MFMA calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prose | 88 | 2,816 | 20.1730 | 28,694 | 88 | 0 | 88 | — | 5,632 |
| Code | 88 | 2,816 | 33.0058 | 10,509 | 88 | 0 | 88 | 0 | 5,632 |
| Reasoning | 88 | 2,816 | 39.9154 | 6,906 | 88 | 0 | 88 | 0 | 5,632 |
| Retrieval | 88 | 2,816 | 18.9047 | 12,021 | 88 | 0 | 84 | 4 | 39,424 |

All 11,264 teacher positions had identical logits, ten of ten shared
top tokens, zero KL divergence and zero chosen-token error. No high-margin
or near-tie flips occurred. Paired standard errors for mean KL, top-ten
overlap and log perplexity ratio were zero in each slice. Free tokens,
scores, stops, routes, gains and mixed outputs agreed. Both arms missed
the same four retrieval answers. Prose coverage counts natural stops
without a correctness grade. All slices exceeded the 55-answer minimum.
With no paired failures in 88 independent prompts, the per-slice upper
bound at family-wise 95% confidence is 4.86% using
`1 - (0.05 / 4) ** (1 / 88)`. This bound concerns disagreements, not
shared errors.

| Workload | Dots | Before repair | Flagged | Flagged share | Missed | Residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Prose | 2,559,246,336 | 554,390 | 61,088,626 | 2.3870% | 0 | 0 |
| Code | 2,854,748,160 | 610,586 | 67,587,588 | 2.3675% | 0 | 0 |
| Reasoning | 2,750,939,136 | 595,040 | 65,528,110 | 2.3820% | 0 | 0 |
| Retrieval | 186,025,771,008 | 37,828,732 | 4,277,338,428 | 2.2993% | 0 | 0 |
| Total | 194,190,704,640 | 39,588,748 | 4,471,542,752 | 2.3027% | 0 | 0 |

All 56,320 candidate MFMA calls executed repair. A fresh ordered
rollback passed in every range. Peak allocation was 58,152,810,496
bytes for both evaluation and rollback. Each step used one MI210 at
TP1. The first four allocations ran two independent steps apiece.
The final four ran one each. No timing was taken for a speed claim.

Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Held-out inventory `accedd2d8d3c6d915ddd8d701c6f731f7e1124e1a8fa4df29ca773a568abaab2`.
Aggregate quality and correction digest `1e460e4dadce1c9808b70e1feeb202a7de65919c937b0f8ef9f9d61edbe6e49d`.

| MI210 step | Pairs | Wheel SHA-256 |
| --- | ---: | --- |
| 12901.0 | 32 | `638c9d5d9819698ceba712dfd155a76e75e908a2f6d3a778aec19a78808134f9` |
| 12901.1 | 32 | `bac267046c0482683bec42c502f780d1d956098f56ebb3848cf42158c52e929d` |
| 12941.0 | 32 | `f4102ef1d240652a0314e8d290175756636060268962df9ca202515094046628` |
| 12941.1 | 32 | `f4102ef1d240652a0314e8d290175756636060268962df9ca202515094046628` |
| 13032.1 | 32 | `3c5e0de51481979b6bb5f750beeb22b8f2f9d6e52cd38467922e34dd6c20a25a` |
| 13032.0 | 32 | `3c5e0de51481979b6bb5f750beeb22b8f2f9d6e52cd38467922e34dd6c20a25a` |
| 13092.0 | 32 | `f91d43b3466d196add0fd0092c66a3cb941d300b94481f0ee8318d0c7015c842` |
| 13092.1 | 32 | `f91d43b3466d196add0fd0092c66a3cb941d300b94481f0ee8318d0c7015c842` |
| 13141.0 | 32 | `9c446291a20319e6a062b55a4eac6ae8c3dc5c0ce9e3810416f7eb969bd37e82` |
| 13161.0 | 32 | `27dc030c433239e324f1ad969a717ddf975340abd29055f3af1c599f808968b1` |
| 13185.0 | 16 | `e33ed547a6e1946a01a6b7f44c1ae1b5ef6fd95d481d31cdc8ffdddb0994a16d` |
| 13188.0 | 16 | `b7e1eecca35352f0e702e308c4d1fbda81331dc3d2c0370f351339b7d6d52661` |
