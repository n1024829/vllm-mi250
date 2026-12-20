# M2.10 · Ordered sparse softmax · 20 December 2026

**CPU experiment only.** The [qualified eager TP1 path](2026-12-20-nano-4k-mi210.md) remains the default for Nano 4K. Set `VLLM_CDNA2_NANO_ORDERED_SOFTMAX=1` alongside `VLLM_CDNA2_NANO_4K=1` to select the candidate. The process-local `ordered_sigmoid.softmax_dispatches` counter increments once per successful submission. Compare its delta around matched work. A launch error propagates.

The [dispatcher](../../src/vllm_cdna2/models/mistral5_nano/ordered_sigmoid.py) keeps the existing PyTorch implementation for CPU, graph capture and unsupported layouts. The fast path expects contiguous ROCm FP32 scores for 1–64 queries, 16 heads and a Boolean mask on the same device. Widths are powers of two from 16 to 2,048. Padding keeps the caller's one live zero row. The two-argument entry point also matches M2.5 prefill at `396e2ab`. This branch does not include or qualify that combination.

## Why fuse

The common attention kernels do not implement the pinned AVX2 exponential and reduction order. A generic parallel sum would change the FP32 additions. Before fusion, a CPU `TorchDispatchMode` trace of one all-live query with 16 heads counted non-mutating ATen calls without aliased returns. Estimated bytes sum the tensor arguments and results of those calls, each at its own size. These are logical operations and traffic estimates. Device launch counts for the control and physical memory traffic remain unmeasured.

| Keys | Eager calls | Eager bytes | Fused bytes |
|---:|---:|---:|---:|
| 16 | 86 | 206,274 | 5,632 |
| 256 | 116 | 3,249,954 | 90,112 |
| 2,048 | 340 | 25,976,098 | 720,896 |

The [kernel](../../src/vllm_cdna2/models/mistral5_nano/ordered_softmax.py) submits one grid per softmax with one wave per query and head. Budget 22 bytes per live position per head for two mask reads, two score reads, intermediate write and read, then final write. Reusing the output for weights bounds FP64 work to 64 positions at a time. The extra pass and serial dependency along each lane may limit performance.

The exponential imports the original SLEEF constants and retains the Boost notice. After subtracting the maximum, inputs are nonpositive. Below −104 the weight is zero. Within range, shifting into the unit-spaced FP32 interval rounds the base-two exponent to nearest even. The code retains the original FP64 intermediates, FP32 rounding points and split scale. Eight accumulators advance in key order. Below eight live keys the final sum is scalar. Otherwise it combines distances 4, 2 and 1. FP contraction and denormal flushing are disabled.

## Offline evidence

The disconnected [pinned image](../../src/vllm_cdna2/data/runtime.lock.json) used PyTorch 2.13.0+rocm10.1.0 with AVX2, Triton 3.8.0 and a two-CPU limit. The [offline compiler test](../../tests/runtime_cpu/test_nano_ordered_softmax.py) targets gfx90a wave64 with one stage and no pointer alignment assumptions. Every width produced HSACO with zero private scratch and zero group memory. Occupancy is the compiler's estimate.

| Width | VGPR | SGPR | Occupancy |
|---:|---:|---:|---:|
| 16 | 63 | 25 | 8 |
| 32 | 63 | 23 | 8 |
| 64 | 62 | 25 | 8 |
| 128 | 16 | 38 | 8 |
| 256 | 22 | 42 | 8 |
| 512 | 32 | 50 | 8 |
| 1,024 | 56 | 66 | 8 |
| 2,048 | 68 | 95 | 7 |

A second offline compile with 16-byte alignment on all three pointers also used zero scratch and group memory. It reported occupancy 8 throughout and 62 VGPRs and 98 SGPRs at width 2,048.

An isolated CPU interpreter check used the M2.5 `locations`, `attention_chunk` and mixed-attention fixture from `396e2ab` with forced dispatch. Both the 64-key mean and single-key peer matched exactly, with one dispatch. No other prefill paths were exercised in combination.

The [interpreter fixture](../../tests/helpers/nano_ordered_softmax.py) forced the candidate branch on CPU. All 263,424 FP32 probability words matched the unchanged path across widths 16 and 2,048. Cases included live counts 1, 7, 8, 9, 16, 255, 256, 257 and 2,048, ties, subnormals, subtraction overflow and NaN-filled masked scores. The real value mix matched a separate ordered calculation on head zero across the long batch, using signed unit or zero values and truncating BF16 like the interpreter. Full 16-head attention matched the control for a padded query beside a nine-key peer with a poisoned null page.

The [dispatch tests](../../tests/draft_cpu/test_nano_ordered_softmax.py) cover the two switches, geometry, capture and CPU fallback. Ruff 0.14.10 lint and format checks, the offline source and wheel build, wheel and bare import checks, 588 CPU tests, 425 draft CPU tests and 246 runtime CPU tests passed.

## Device gate and rollback

Allow **10 GPU minutes** for isolated parity and profiling and **about 90 more** for four fresh eager engines including restart and rollback. Each remote run needs separate approval. No GPU work was performed. The interpreter leaves device rounding, memory ordering, JIT specialisation, dispatch and latency unverified.

1. Use one MI210, the pinned image and the same wheel for both arms. Keep MTP, graph replay and other experiments off. Require positive counter deltas only when enabled. Compare all widths, mixed peers and padding. Reject any changed FP32 probability or BF16 output word, nonfinite result on finite inputs, or unexpected fallback.
2. Require two clean enabled passes against the original and extended references, exact token IDs and stops, the existing 0.10 nat bound, matching state, isolation and the 4,088 + 8 boundary. Stop on any mismatch.
3. Only after parity, compare off → on and on → off with matched inputs, warmup and at least three trials per arm. Report launch counts, median and range separately by order for softmax, first token and decode. Pursue further only if softmax median improves in both orders without an end-to-end regression.
4. Unset the switch or set it to `0`, restart with clean caches and check zero dispatches plus known eager outputs. Keep production unchanged.
