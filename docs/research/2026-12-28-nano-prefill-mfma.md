# Nano BF16 key projection on MI210 · 28 December 2026

**Diagnostic only.** Both matrix paths cleared the [#110 component screen](https://github.com/n1024829/vllm-mi250/issues/110).
Neither reproduced the ordered BF16 result on general inputs. The
fastest 504 and 512 row implementation was Triton. Direct substitution
failed at 17 tokens. A separate selective correction passed the
component and short model screens. Long prompt checks are pending.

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
this permits at most four resident groups per CU. Achieved occupancy
was not measured.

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

## Next diagnostic and rollback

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
