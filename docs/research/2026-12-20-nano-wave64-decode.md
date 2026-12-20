# M2.9 · Nano TP1 wave64 decode · 20 December 2026

**CPU experiment only.** The [corrected eager target](2026-12-20-nano-4k-mi210.md) decoded English at 2.812 and 2.514 tokens/s in two launches. That measurement does not isolate GDP. No device timing or new kernel specialization is claimed here.

## Dispatch and arithmetic

Set `VLLM_CDNA2_NANO_WAVE64_DECODE=1` before constructing the [ordered target](../../src/vllm_cdna2/models/mistral5_nano/candidate.py) with `VLLM_CDNA2_NANO_4K=1`. The switch defaults to 0. Read the change in `target.model.ordered.wave64_count` around the measured operation. Expect 32 successful layer windows per isolated single-token step, zero with the flag off. This counts one-row windows, including a one-row prompt or a row the scheduler has already split off. It cannot identify the scheduler phase. Exclude prefill from decode counts and keep graph replay and MTP off during measurement. Multi-row ordered windows and stream capture use the existing path. No launcher, profile or serving defaults change.

[prefill.py](../../src/vllm_cdna2/models/mistral5_nano/prefill.py) is the exact M2.5 GDP file from `396e2ab` (Git blob `d1720f70bd0cfaa765fb5ed4344f011bf9d0fae4`). This keeps the wheel self-contained on main. The prefill wrapper still accepts only 17–512 rows. No prefill dispatch or attention changes are included.

[Decode](../../src/vllm_cdna2/models/mistral5_nano/ordered_device.py) uses the same normalized Q and K, FP32 decay and beta, BF16 values and unfused update arithmetic. Each lane holds one row of 128 FP32 words. The three sequential updates and readout each use a left-to-right FMA chain. Readout divides by the FP32-rounded square root of 128 in FP64 and rounds through FP32 to BF16. Intermediate snapshots and reciprocal-multiply diagnostics retain the original kernel. A separate final tensor leaves input memory untouched until [GDP](../../src/vllm_cdna2/models/mistral5_nano/model.py) commits the selected slot. Convolution, gating and RMS are unchanged.

## Cost estimate

One layer has 24 × 64 × 128 FP32 state words (0.75 MiB). Count logical whole-state accesses from the source, excluding normalization traffic, other operands, layout copies and the common cache commit. Cache hits and compiler reuse can change physical traffic.

| Per generated token | Ordered | Wave64 |
|---|---:|---:|
| Launches per layer including two normalizations | 7 | 3 |
| Launches across 32 GDP layers | 224 | 96 |
| State transfers per layer | 2 decay + 3 × 3 update + 1 readout | 1 load + 1 store |
| Logical state traffic across 32 layers | 288 MiB | 48 MiB |

An ordered update reads state for its dot, rereads for the update and writes a new state. Both paths perform 786,432 dot FMAs per layer. The combined kernel launches only 24 waves compared with 96 per ordered product. Strided state accesses, dependent dots, register pressure and low parallelism could outweigh the avoided launches. Measure before considering a different tile or a dedicated decode kernel.

## Offline evidence

The pinned Triton 3.8.0 compiler emitted gfx90a code objects for [T = 1](../../tests/runtime_cpu/test_nano_wave64.py) with both unspecified and 16-byte pointer alignment. Both AMDGPU metadata records report 193 VGPRs, 100 SGPRs, 60 SGPR spills, zero VGPR spills and zero private and group segment bytes. The assembly contains 60 `v_writelane_b32` and 60 `v_readlane_b32` instructions. Scalar spills into vector lanes still cost instructions despite zero scratch. Device occupancy and latency remain unknown.

The [interpreter fixture](../../tests/helpers/nano_wave64.py) passed five steps on slots 1, 1, 2 (reset), 1 (reset), 2. Each step checked all 196,608 FP32 state words and 1,536 BF16 outputs against the original kernels, including one snapshot fallback. It also checked the full pool against the CPU oracle, including slot 0 and the inactive peer. The input stayed unchanged until commit. The interpreter truncates BF16 stores. Capturing the FP32 input to that cast and rounding to nearest-even with PyTorch matched the ordered CPU readout on every step.

These synthetic projected rows use zero vectors and signed units with exactly 64 nonzero coordinates, yielding exact products after normalization even if the interpreter separates multiply and add. They do not establish arbitrary-input FMA behavior, device rounding or full-model parity. [Dispatch tests](../../tests/draft_cpu/test_nano_wave64.py) isolate the switch, capture fallback, prefill and multi-row snapshots from the numeric fixture. No checkpoint was loaded.

## Proposed device gate

Estimate **90 GPU minutes** on a pre-staged MI210 with separate approval, allowing 20 for four starts and compilation, 40 for parity, 20 for timing and profiling and 10 for rollback. Use the same pinned image, wheel, locked checkpoint and eager 4K profile with AVX2, BF16, two slots, prefix caching disabled and no other experiments.

1. Compare fresh off → on and on → off launches. Require two clean passes per arm before timing. Check dispatch counts, all FP32 state and BF16 readout words, slot resets, alternating requests, cancellation and continuation. Require unchanged routes and cache traces, exact greedy IDs and stops, finite scores and at most 0.10 nat absolute error per decision against the unchanged 40- and 320-decision references.
2. After parity, collect at least three warmed untraced 64-token runs per prompt and launch with matched inputs. Report median and min–max per order for decode rate, time to first token and total time. Require better median decode rate in both orders with no memory failure. Profile occupancy, spills, launch gaps and state traffic separately.
3. On disagreement, missed dispatch, regression or memory failure, stop. Unset the switch or set it to 0, restart the eager target with clean caches and verify known IDs, scores and zero counter delta. Keep production unchanged.
