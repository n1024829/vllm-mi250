# Mistral Large 4 on CDNA2

15 December 2026 · Inkling 2 Mini kernel reuse · vLLM 0.35.0 and ROCm 10.1

**Historical NVFP4 review.** The [current component implementation and CPU results](MISTRAL-LARGE-4.md) use AMD Quark MXFP4 by default and keep NVFP4 for comparison. The storage figures and recommendations below describe the earlier header-only investigation of Mistral’s NVFP4 checkpoint.

**Include Mistral Large 4 as a second model family for NVFP4 expert tests. Defer full serving.** Keep [Inkling 2 Small](SMALL-256K.md) first for combined NVFP4 and MXFP8 work. Small exercises both formats with Mini’s activation rules. Mistral tests whether the same low-level code works with ModelOpt scaling, different routing and wider matrices. That distinction matters for future models.

One MI210 has enough memory for a complete routed layer. The project can test most of the interesting arithmetic there before committing an eight-package MI250 host. The [default queue](tests/test_phase_a.py#L87) remains unchanged.

## What the checkpoint exercises

I checked the [pinned configuration](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4/blob/b8897f6fc5e86fadd6ebd0bddf08fe99591790db/params.json), [tensor index](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4/blob/b8897f6fc5e86fadd6ebd0bddf08fe99591790db/consolidated.safetensors.index.json) and all 32 safetensors headers. All 111,091 tensor names, shapes, dtypes and byte extents reconciled with the index and shard sizes. The headers totalled 11,793,904 bytes. No tensor payloads were downloaded or authenticated.

| Component | Evidence from the checkpoint | Reuse decision |
|---|---|---|
| Routed experts | Layer 0 is dense. Layers 1–71 each route to 4 of 128 experts. Each expert has separate gate, up and down matrices, each 6,144 × 6,144 before packing. | Reuse packed reads, E2M1 decoding, E4M3 scale decoding, 64-bit addressing and grouped matrix multiplication. A full fused gate/up weight bank alone spans 4.5 GiB before scales. |
| NVFP4 scales | All 27,264 matrices have U8 weights [6144, 3072], E4M3 block scales [6144, 384] and two FP32 scalars, `weight_scale_2` and `input_scale`. | Share the block of 16. Preserve the ModelOpt scale and rounding rules. Verify gate/up scale compatibility before merging them. Headers cannot establish equality. |
| Other quantised layers | All 404 `FP8_PB_WO` matrices use E4M3 weights and FP32 scales per 128 × 128 block. These include the shared experts. **Zero MXFP8 weight groups.** | Reuse E4M3 conversion where useful. The [Inkling MXFP8 path](cdna2/precision.py) uses E8M0 scales along groups of 32. Keep separate format checks and benchmarks. |
| Router and activation | [Mistral](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/mistral/amd/moe.py) uses softmax top-four plus one shared expert. [Mini](plugin/cdna2_inkling/moe.py) uses biased sigmoid selection, eight routes, interleaved gate/up rows, soft caps and a gain before W2. | Keep routing, gate/up order, activation quantisation, gain placement, shared output and reductions in the adapter. Mini’s Fusion A and eight-way sum need separate validation. |

Use the [shared decoder helpers](cdna2/packed_ops.py) below the [projection interface](cdna2/packed.py). The current NVFP4 projection expects Inkling’s FP16 operands and post-dot scaling. The [vLLM emulation kernel](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/fused_moe/experts/nvfp4_emulation_moe.py) in the BF16 case applies the global weight scale to the block scale before the BF16 dot and weights the routed result after W2. Preserve that sequence. The [ModelOpt loader](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/model_executor/layers/quantization/modelopt.py#L1137-L1150) warns if gate and up global scales differ and selects the first. Check actual scale values before adopting that policy.

## Offline experiment

I verified all 3,745 Python files against the [runtime lock](cdna2/data/runtime.lock.json). In an isolated copy of vLLM’s Triton NVFP4 emulation kernel, I changed only how the packed weights and block scales are read and decoded. The candidates use Mini’s nibble lookup, E4M3 conversion or [packed verifier](MINI-VERIFIER.md) arithmetic. Stock vLLM and the plugin are untouched.

The four projection shapes below use output × input dimensions. Full experts also represent expert-parallel shards. The smaller pair assumes a 16-way split of the intermediate dimension.

| Layout | Gate and up (W13) | Down (W2) |
|---|---:|---:|
| Full expert | 12,288 × 6,144 | 6,144 × 6,144 |
| Tensor-parallel slice | 768 × 6,144 | 6,144 × 384 |

**All six CPU variants matched the independent reference bit for bit.** Each saw the same 1,204,224 BF16 weight operands, 2,048 live output probes and 1,024 remote zero writes. The negative control moved the global scale after the dot and omitted the intermediate BF16 weight rounding. That changed **177 of 1,024 W2 outputs**. This rules out substituting the Inkling epilogue on the strength of a matching storage layout.

Triton 3.9.0 compiled all four shapes for gfx90a wave64 using a 16 × 32 × 128 tile, two warps, one stage, 16-byte alignment and FP fusion disabled. All 28 builds used matrix instructions with zero reported spills or scratch operations. The two stock scale pointer types produced identical executable code for each shape.

| Decoder | Vector registers | Static vector instructions W13 / W2 |
|---|---:|---:|
| Stock emulation, E4M3 or byte pointer | 116 | 780 / 781 |
| Change only the scale decoder | 115 | 757 / 758 |
| Grouped direct arithmetic | 117 | 870 / 871 |
| Nibble lookup with direct scale conversion | 76 | 706 / 707 |
| Nibble lookup with FP16 exponent adjustment | 76 | 688 / 689 |
| Packed pair with FP16 exponent adjustment | 108 | 532 / 533 |

**Benchmark lookup and packed separately.** Lookup minimises register use here. The packed version has the fewest static vector instructions. Confirm FP16 subnormal behaviour on device and retain direct conversion as a control. Neither count predicts latency.

The CPU interpreter ran the first 32 outputs for two synthetic local experts per shape, with full input widths, different non-unit global scales, signed one-hot activations, padding and a remote block. It emulated BF16 rounding and the dot. It did not test checkpoint values, the activation quantiser, dense accumulation, complete routing, attention, collectives, live dispatch or GPU speed. Local scripts and reports are in `runs/ml4-review-1215/` under `headers.py`, `audit.py`, `probe.py`, `audit.json`, `compile.json` and `replay.json`. These remain outside Git.

## Why full serving should wait

**Capacity depends on resident experts.** Mistral’s [model card](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4) counts 49B active parameters per token, or 52B with embeddings and output. Other tokens can select different experts. Keeping the published weights resident requires the whole bank.

| Storage or placement | GiB | Implication |
|---|---:|---|
| One routed layer including scales | 7.59 | Fits a component test on one 64 GiB MI210. |
| All routed experts including scales | 539.16 | 94.90% of stored tensor bytes. This share says nothing about time spent in these kernels. |
| Text target excluding vision and DSpark | 561.05 | Eight 64 GiB dies provide 512 GiB. Even the routed banks alone exceed this. |
| All tensor payloads | 568.14 | The 32 files total 610,042,251,312 bytes including headers. |
| Ideal split across 16 dies | 35.51 per die | Eight physical MI250 packages could host one candidate replica by capacity. Replication, temporary copies, cache, communication and workspace costs come on top. |

For the [Small long-context workload](SMALL-256K.md), a hypothetical BF16 latent cache with 63 KV owners and 44 FP8 index caches costs `63 × 576 × 2 + 44 × 132 = 78,384` bytes per token per die if replicated. One 270,336-token sequence then needs **19.73 GiB per die**. Ideal text-only sharding plus this cache leaves just **4.08 GiB** within Small’s 92% budget before any other costs. This is a sizing example using the [latent layout](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/mistral/amd/attention.py) and [indexer layout](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/mistral/amd/indexer.py). BF16 sparse attention on CDNA2 remains unverified.

**The recommended serving path has a hardware blocker.** Mistral’s [vLLM recipe](https://huggingface.co/mistralai/Mistral-Large-4-1T-A52B-NVFP4#serve-the-model) requests `fp8_ds_mla`. The pinned [ROCm sparse MLA backend](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/v1/attention/backends/mla/rocm_aiter_mla_sparse.py#L1095-L1105) explicitly requires gfx950 for that path. The optional [specialised decode](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/mistral/mistral_large4/amd/specialized_decode/runtime/guards.py) also requires CDNA4. The [AMD model](https://github.com/vllm-project/vllm/blob/4cc0dd4cb95e7cbe783e2532778520cfda95b914/vllm/models/mistral/mistral_large4/amd/model.py#L166-L172) disables pipeline parallelism. A CDNA2 serving effort would need independent evidence for the sparse indexer, MLA, dense block FP8 and multi-die execution.

## Recommended order

1. **Mini and Small first.** Keep both NVFP4 and MXFP8 in the shared regression suite. Select launches by layout, scale type, arithmetic, alignment, local shape and live routed rows. Retain a tested fallback. Keep model-specific policy outside the decoder.
2. **Add a bounded ModelOpt test next.** Check a small pinned sample of gate, up and down rows with their actual scales, then a full synthetic layer on one MI210. Compare stock emulation, lookup and packed at identical settings, then tune each independently. Test first and last experts, skew, empty ranks, decode, four-row verification and prefill. Measure both projections with activation preparation and routing included. Require matching operands and outputs, a repeatable device gain and no regressions on Mini or Small before widening dispatch.
3. **Revisit full Mistral only after a short-context attention test passes on gfx90a.** Prove the indexer, KV sharing and shared-expert path, then check fabric, real rank peaks and independent 4K token accuracy on 16 dies. Leave DSpark, vision and long context for later. For broader MXFP8 coverage, choose a separate checkpoint with verified E8M0 scale groups.
