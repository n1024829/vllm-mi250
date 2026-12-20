# Nano CPU replay, rounding and residual fusion

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

**The ordered FP32 replay passed all 40 frozen decisions on CPU.** The subsequent [MI210 target experiment](2026-12-19-nano-ordered-mi210.md) passed the short autoregressive test twice. The CPU study below used local CPU, archived MI210 traces and an offline gfx90a compiler. No serving or release code uses these experiments.

## Reproducing the pinned CPU

[Ordered arithmetic](../../src/vllm_cdna2/models/mistral5_nano/ordered_fp32.py) specifies the reduction order observed with the pinned AVX2 PyTorch 2.13.0 ROCm OpenBLAS runtime. It groups RMS sums in eight lanes, rounds the square root before the reciprocal and computes each recurrent dot with successive FP32 multiply-adds. The three memory updates remain ordered. The writer uses precomputed CPU sigmoid and retention coefficients. Its two FP32 products must round separately before addition and the final BF16 cast. The implementation is a CPU specification for these shapes. Other CPU builds can differ, especially in multiply-add contraction.

The [replay](../../src/vllm_cdna2/models/mistral5_nano/ordered_replay.py) substituted those operations throughout the serial adapter. The existing projections, nonlinearities, router and experts stayed in place. There is no fitted coefficient or FP64 reduction in these substitutions. The pinned CPU trace is a stricter intermediate target than the final score tolerance.

| Check | Observed |
|---|---|
| Frozen inputs | Five teacher-forced histories, 65 rows |
| Block comparison | 44 blocks, 2,860 residual rows, no differences |
| Saved states and routes | All recorded convolution, memory, sparse KV and routing fields matched |
| Vocabulary inputs | All five final tensors matched byte for byte |
| Original reference | 40/40 greedy IDs and scores, matching stops, maximum gap 0.05748 nats |

For the separate vocabulary check we re-scored the byte-identical saved hidden rows with the full 262,144-entry head. The two highest IDs and scores matched the earlier CPU replay exactly. JSON decision 8 again selected 1338 over 1291. This is a frozen-history CPU check. The [subsequent autoregressive check](2026-12-19-nano-ordered-mi210.md) passed on MI210. Rollback validation remains open.

## Explaining the archived device differences

The [earlier CPU study](2026-12-19-nano-layer0.md) identified token 2061. The 11-row follow-up identified a possible one-FP32-step difference in the first residual write gain. The [diagnostic](../../src/vllm_cdna2/models/mistral5_nano/rounding_followup.py) keeps that perturbation uniform across all prompts. It changes the CPU writer gain only to study sensitivity. Do not install the offset, use it for scoring or assume it was measured on the GPU.

Starting from the widened recurrence with 61/65 layer-zero residual matches, the following changes reproduced the four outstanding rows under both archived projection methods. Positions include BOS and start at one. Channels start at zero.

| Input | Channel | Sensitive operation |
|---|---:|---|
| English 6 | 221 | The recurrent readout is near a BF16 midpoint. Summing opposite halves moves the readout across it. |
| English 8 | 726 | The widened readout lands at a midpoint. The ordinary CPU readout also matches this row. |
| French 3 | 631 | Combining adjacent pairs for the gated output RMS changes the normalised value without changing the BF16 readout. |
| Code 10 | 180 | The ordinary and widened recurrent paths round the readout differently. |

| Diagnostic recurrence and gate RMS | Residual matches per archive |
|---|---:|
| Ordinary CPU recurrence and ordinary RMS | 60/65 |
| Widened recurrence and ordinary RMS | 61/65 |
| Widened recurrence and adjacent pairs | 62/65 |
| FP32 sums of opposite halves and ordinary RMS | 63/65 |
| FP32 sums of opposite halves and adjacent pairs | 64/65 |

The final variant introduced a new difference on **English input 2, readout channel 867**. It matches all 11 JSON residuals. The same rule was used for every row. This was an exploratory screen against the same traces used for selection. The counts describe residual fingerprints, not exact recurrent memory or predictions. The archived layer-zero states cannot establish the actual instruction sequence.

An FP32 Newton correction with a compensated product reproduced the directly rounded reciprocal RMS factors on all 65 inputs and 65,536 seeded positive synthetic denominators in this runtime. The diagnostic checks each real factor against a double-precision oracle. The reference replay retains the split square root and reciprocal, which preserve the original CPU rounding. Neither result establishes a speedup.

## What can be fused now

[The isolated writer](../../src/vllm_cdna2/models/mistral5_nano/ordered_writer.py) computes all three residual streams in one launch. It accepts dense or shared embedding rows and BF16 or FP32 updates. The six coefficients per writer come from the CPU weights. Prepare them once and copy them alongside the model, without changing the stored checkpoint. There are 72 writer sites. Disable product contraction for this kernel, including near cancellation.

All four gfx90a variants compiled offline with Triton 3.9. Each used 17 VGPRs with zero reported spills or scratch. The interpreter check matched all 599,040 frozen BF16 values for each layout and 110,592 synthetic values across four layout and update combinations. It uses the project's BF16 interpreter rounding shim. The [later ROCm Triton 3.8 test](2026-12-19-mi210-records/README.md) matched all 16 device comparisons. Dense BF16 single-row median time fell from 166.74 to 105.19 µs.

Keep FP64 matrix operations available. In a separate gfx90a compile probe, a 16×128 by 128×16 FP64 product emitted `v_mfma_f64_16x16x4f64`. The four-column version emitted `v_fmac_f64_e32` vector operations. Both used one wave and neither spilled. This is a compiler observation for these shapes on the MI210/MI250 target. Evaluate FP64 matrix tiles for sufficiently wide independent work. Measure narrow decode separately. Scalar reciprocal square roots and a sequence of dependent updates cannot be assumed to receive the same matrix throughput.

**Device follow-up.** The first write coefficient differed by one FP32 step. The isolated timing used identical precomputed coefficients in both implementations. Keep the fused writer separate from the arithmetic repair until the intermediate boundaries agree.

## Reproduce

Use the [matched CPU runtime](2026-12-19-nano-implementation.md#replaying-the-original-cpu-arithmetic) and the private inputs. Choose new output paths. On a different mount omit `--ntfs` to rehash the checkpoint. The replay stops at the first failing block and requires a complete match through the hidden inputs. The follow-up reads only the layer-zero weights and selected embeddings after verification.

~~~bash
set -euo pipefail
runtime=$(cat runs/nano-cpu19/work.txt)
model=staging/mistral5/nano/cpu-734979ee
plan=runs/overnight1218/kit/nano-plan.json
control=runs/nano-cpu19/guest
bash nano/guest_cpu.sh runs/nano-cpu19 "$runtime" --ordered-replay \
  "$model" "$plan" "$control" runs/nano-next/new-replay --ntfs runs/nano-cpu19/verified.json
bash nano/guest_cpu.sh runs/nano-cpu19 "$runtime" --rounding-followup \
  "$model" "$plan" "$control" runs/recheck19nano/data/n-order/run/ordered \
  runs/recheck19/data/diag2/run/precise runs/nano-next/new-follow.json --ntfs runs/nano-cpu19/verified.json
~~~

For small tests with CPU PyTorch, NumPy, safetensors and pytest, run the first command. Use a separate offline environment with Triton 3.9 and NumPy for the other two. The interpreter also accepts `--fixture` with the private NPZ exported by the fixture builder.

~~~bash
export PYTHONPATH=.:nano:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ROCR_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES=''
python -B -m pytest -q nano/tests/test_ordered_fp32.py nano/tests/test_layer0.py
TRITON_INTERPRET=0 python -B nano/check_writer.py compile runs/nano-next/compile-new.json
TRITON_INTERPRET=1 python -B nano/check_writer.py interpret runs/nano-next/interpret-new.json
~~~

The private run record lists saved evidence and limitations.
