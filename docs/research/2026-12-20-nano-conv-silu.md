# M2.11 · Ordered Nano GDP fusion · 20 December 2026

CPU study only, based on `23d00c9`. No checkpoint, device or serving changes.
The [ordered 4K target](../../src/vllm_cdna2/models/mistral5_nano/candidate.py)
reads two independent switches at construction. Both default to zero and require
`VLLM_CDNA2_NANO_4K=1` to run. Use one at a time for attribution.

| Switch set to 1 | Per-target counter | Work in one Triton launch |
|---|---|---|
| `VLLM_CDNA2_NANO_CONV_SILU` | `conv_count` | Four oldest-first FP32 products, three left-associated additions and vector SiLU, then BF16 |
| `VLLM_CDNA2_NANO_GATED_RMS` | `rms_count` | BF16 word lookup into the FP32 gate table, readout product, ordered 64-wide RMS and weight, then BF16 |

Counters record successful Python dispatches. Graph replay would bypass those increments.
Keep replay disabled for measurement. History still comes from the raw projected rows,
including all verification prefixes. The [kernels](../../src/vllm_cdna2/models/mistral5_nano/ordered_fusion.py)
reuse the existing SLEEF coefficients and licence, the eight-lane reduction and
the no-contraction launch options. No recurrence or attention arithmetic changed.

## Why specialise

Using the pinned AVX2 CPU image, seed 211, draw standard normal FP32 history
(4 × 16,896) and taps (16,896 × 4), then cast each to BF16.
The Inkling static convolution's extra residual and inverse square-root scaling
changed 16,812 of 16,896 BF16 activations even with Nano's SiLU. Rounding the
sum to BF16 before SiLU changed 4,541. The common attention gate uses sigmoid
and an additional factor. With the next two BF16 normal draws (24 × 64 logits
and readout), rounding the SiLU table to BF16 changed all 1,536 FP32 products
and 447 BF16 normalised outputs with the next BF16 normal draw as weights.
Use the existing FP32 table directly. Preserve the square-root rounding before
the reciprocal and the two separate FP32 output multiplies.

A CPU TorchDispatchMode trace of the ordered vector path from unfold through
BF16 output counted 71 non-view tensor results, including two scalar tensors,
totalling 7,163,912 logical output bytes for decode. This suggests roughly 69
eager array operations. Gate indexing through RMS output takes about ten eager
operations including the scale kernel. Projections, history and weight concatenation,
and stacking are outside both comparisons. Actual device launch counts need profiling.

| Offline gfx90a, wave64, Triton 3.8.0 | VGPR | SGPR | Scratch / spills | Estimated bytes per token |
|---|---:|---:|---|---:|
| Convolution and SiLU | 22 | 22 | 0 / 0 | 304,128 |
| Gated RMS | 69 | 28 | 0 / 0 | 18,432 |

The estimates count four BF16 samples and weights plus one store per channel,
or three BF16 inputs, one FP32 lookup and one BF16 store per readout element.
They ignore caches, transaction granularity and reuse. Register counts come
from offline assembly metadata. The compiler lowered the widened division
followed by a cast to a corrected FP32 division sequence. Verify rounding on
device. Neither the CPU trace nor compilation predicts speed.

## Checks and integration

Ruff 0.14.10, formatting, offline wheel and sdist, bare imports and static
vLLM 0.35.0 source checks passed. The disconnected pinned image passed
588 CPU, 426 draft CPU and 240 runtime CPU tests. Wheel SHA-256
`401ac0a2a4a06247f7868540f20e1884d08f95918e177d8650301261f5ee0e30`.

The [interpreter fixture](../../tests/helpers/nano_fusion.py) compares FP32 words
and host-rounded BF16 results against ordered CPU arithmetic. Decode covers all
16,896 channels and 24 heads. A continuous 512 → 504 → 1 stream uses 128 channels
and one head, checking all three retained rows at every boundary. Cases include
cancellation, saturation, signed gate words and a zero readout. Interpreter BF16
stores can truncate, so the production wrappers also run on exactly representable
outputs. The direct dispatch check advances the two counters independently.
The [runtime tests](../../tests/runtime_cpu/test_nano_fusion.py) exercise all
24 heads for the fallback and compile both production BF16 signatures offline.

M2.5 at `396e2ab` edits the same end of `Tables.window`. On integration retain its
prefill callback and serial loop, then pass either output directly to `_readout`.
Only a list needs stacking. Return the history from `_mix` unchanged since it
already drops the oldest row. Both list and tensor forms are tested here.
The combined branch and full-width device prefill remain untested.

## Device decision and rollback

Allow an estimated 15 GPU minutes **per switch** for a separately approved
single-die gfx90a check with the pinned wheel and image. No GPU time used here.
First require two clean passes matching every BF16 activation, retained row,
normalised output and FP32 gate and recurrent state word for decode, 512 and
504 rows. Check exact greedy IDs, stops and the existing 0.10 nat bound on
the sealed 4K cases. Require the expected counter deltas and zero for the
disabled path. Stop on any mismatch. Inspect device BF16 rounding, division,
denormals, lookup locality and RMS occupancy before attributing changes.

Only after parity, compare fresh off → on and on → off launches with matched
inputs, warmup and at least five samples per setting. Report medians and ranges
per order and shape. Retain a candidate only for a repeatable improvement in
both orders without an end-to-end regression. To roll back, unset both switches,
restart with clean caches and confirm zero counters and baseline outputs.
Production and model registration stay unchanged.
