# ADR 0001 · Preserve publisher precision

**Accepted · 20 December 2026**

Applies to checkpoint weights across all model families.

## Decision

Use the publisher's weights, scales and specified rounding rules as the reference for each checkpoint. Preserve mixed precision when the publisher assigns different formats to different layers. Keep checkpoint loading, weight layout and kernel execution separate so future formats can reuse the same execution paths.

[ADR 0002](0002-numerical-qualification.md) separates checkpoint fidelity from the order in which a kernel sums products. Reference and opt-in performance experiments use the same publisher weights and scales. Both preserve specified rounding. A CPU library's incidental reduction order is a reference control unless the publisher requires it.

### Inkling 2 Mini vision weights

Apply the same checkpoint rules to the [vision encoder and merge adapter](../../src/vllm_cdna2/models/inkling2/backend/vision.py). When images are enabled, verify that the [loader](../../src/vllm_cdna2/models/inkling2/backend/model.py) consumes the locked visual tensors at their specified precision. Check fused query, key and value slices against the separate checkpoint tensors. Preserve the publisher’s pixel normalisation and cast order through projection into the text embedding space.

Keep the zero-image path free of encoder allocation. If vision attention needs a different implementation on CDNA2, qualify its arithmetic under [ADR 0002](0002-numerical-qualification.md#inkling-2-mini-image-input) with the same weights.

## Why

We need a stable reference to distinguish implementation errors from changes in model behaviour. The [Nano MI210 study](../research/2026-12-19-nano-ordered-mi210.md) matched all 40 greedy decisions, but the independent reference covered only eight decisions per prompt. A new weight representation that changes the values would need a separate assessment of model quality, in addition to the existing parity and performance checks.

### Nano tensor partitions

Apply these checks to each sharded replica used for [multi-GPU Nano](../../ROADMAP.md#mistral-5-nano-multi-gpu-performance). The partition sizes below describe candidate splits without requiring a particular TP width. Each TP1 replica retains the full publisher weights.

Prove that the rank loader reconstructs every publisher tensor, including packed weight codes, block scales and vocabulary offsets. Record which tensors are replicated. Verify lossless slices before profiling. At TP2, TP4 and TP8 each rank owns 12, 6 and 3 complete recurrent heads respectively when sharding GDP. Keep each head’s gates, decay, convolution history and recurrent snapshots together.

Preserve the specified casts and the order of activation, routing and gain application. Combine FP32 output partials before the required rounding. A changed reduction tree needs the Performance checks in [ADR 0002](0002-numerical-qualification.md). Reuse Flash implementations only after checking shapes, scale boundaries and routing semantics on Nano. Preserve a runnable unsharded control.

## What to optimise now

- Repack codes and scales losslessly for CDNA 2. Check that unpacking reproduces the original codes and scales.
- Apply conversions specified by the publisher, including during loading. Verify decoded values against an independent reference.
- Tune dequantisation, memory access and kernels within the existing [numerical checks](../guides/testing.md). Report weight storage, compute precision and cache precision separately.

Defer custom weight quantisation at load time or offline, calibration tooling, caches of requantised weights and selectable weight precision profiles. This decision leaves KV cache and activation experiments under their existing model-specific plans.

For example, measure how much of Nano's decode time the BF16 vocabulary projection takes. Converting that projection to INT8 changes the weights even if the MXFP4 experts stay untouched. Keep that conversion out of routine parity runs.

## Nano research exception

[ADR 0003](0003-nano-format-quality.md) scopes one derived INT8 weight experiment to Nano’s final target vocabulary projection. Preserve the original BF16 tensor, embeddings and checkpoint. Charge all copies to the candidate. The [measured head cost](../research/2026-12-30-nano-panel-residual-profile.md) and [cache storage comparison](../research/2026-12-31-nano-head-layout.md) motivate a fresh screen. They establish no INT8 gain.

Changing an activation cast, recurrent state or transfer format also requires its own declared comparison. None of these experiments expands Reference or Performance, permits general weight conversion or changes any model default.

## When to reconsider

Revisit this decision if a measured memory limit prevents a target workload from fitting, profiling identifies a material bottleneck, or a separately validated checkpoint offers a clear deployment benefit. Prefer an existing evaluated checkpoint where available.

For a proposed exception, identify the affected tensors, quantify the expected benefit against the publisher baseline and define how to check quality on representative tasks. Keep the experiment opt-in and retain the original path for rollback. Record any change to this decision in a linked follow-up ADR.
