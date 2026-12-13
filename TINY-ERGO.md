# Tiny Ergo CPU reference and MI210 replay

Use [tiny-random/ergo-mxfp4 at 66d2756](https://huggingface.co/tiny-random/ergo-mxfp4/tree/66d2756330d93370a971e0f26370904409d3d61d) to check loading, layer arithmetic and cache behaviour before renting hardware. The [file lock](cdna2/data/tiny-ergo.lock.json) covers the weights, configuration, licence and tokenizer. This random four-layer fixture runs with local CPU PyTorch and Transformers. It has no vLLM serving profile.

## Results on 13 December 2026

| Check | Windows CPU result |
|---|---|
| State conversion | All 75 tensors consumed. All 25,165,824 routed weights agreed with the scalar decoder |
| Direct equations vs eager Transformers | Exact agreement at every observed stage for the 16-token and 514-token inputs, including all four block outputs and the retained full-vocabulary logits |
| Mixed batch | Lengths 7 and 16 with left padding matched separate uncached sequences at prefill and after one greedy step |
| KV eviction | Lengths 510 through 514 matched all five greedy IDs. Maximum absolute logit difference 3.58 × 10⁻⁷ |
| Nonuniform control | Modified bias, distinct per-expert scales and a separate shared scale passed. The original tensors remained unchanged |
| CPU replay | Three MoE layers at both lengths plus the modified control matched exactly |
| Separate [official sample pack](READINESS.md#small-and-ergo-before-rental) | 16 up rows and 32 down rows matched the locked probes and scalar decoder, covering 262,144 values |

Two fresh processes produced identical manifests and the same 129-tensor reference file. Its SHA-256 was `dfa4b10b987c2613016d0a66d09db0b8ed3a7c6587d35cd6a815e83010afd95a`. This fingerprint records the tested CPU environment. Reduction order and rounding can vary across machines. Local results are under `runs/tiny-ergo/verified` and `runs/tiny-ergo/verified-repeat`. The weights and generated results stay outside Git.

## Reproduce

Use the project's `test` and `draft` extras. The recorded run used CPU PyTorch 2.15.0, Transformers 5.25.1, tokenizers 0.23.3, safetensors 0.8.0 and four PyTorch threads. On this PC the interpreter is `staging/dflash-cpu/Scripts/python.exe`. If the snapshot is absent, this one-time Hugging Face CLI command downloads about 256 MB.

~~~sh
hf download tiny-random/ergo-mxfp4 config.json model.safetensors LICENSE.md tokenizer.json tokenizer.model tokenizer_config.json generation_config.json chat_template.jinja --revision 66d2756330d93370a971e0f26370904409d3d61d --local-dir staging/tiny-ergo-66d2756
~~~

All subsequent commands are offline. Run from the repository root and choose fresh output paths. Omit `--samples staging/official-prefixes` if the separate official pack is absent. The manifest then records that check as unavailable.

~~~sh
python -m pytest --tier draft_cpu tests/tiers/draft_cpu/test_tiny_ergo.py -q
python -m cdna2.tiny_ergo_checks staging/tiny-ergo-66d2756 runs/tiny-ergo/new --samples staging/official-prefixes
python -m cdna2.tiny_ergo_replay staging/tiny-ergo-66d2756 runs/tiny-ergo/new runs/tiny-ergo/new-replay.json
~~~

The [loader](cdna2/tiny_ergo.py) verifies file sizes and SHA-256 before reading safetensors. Transformers 5.25.1 derives a head dimension of 16 from the hidden width. The loader rebuilds the attention projections and Q/K norms for the checkpoint's explicit head dimension of 64. It preserves FP32 embeddings and normalisation, BF16 activations and FP32 logits. Only the routed matrices use packed MXFP4. Each byte holds two values, low nibble first, with one scale per 32 inputs.

The [independent forward pass](cdna2/tiny_ergo_reference.py) starts from the release tensors, decodes expert banks with the scalar implementation and uses explicit causal masks, rotary embeddings, squared ReLU, normalisation and residual gates. Both paths use PyTorch arithmetic. The [comparison](cdna2/tiny_ergo_checks.py) requires exact integer and BF16 agreement, at most 2 × 10⁻⁶ absolute FP32 error and identical greedy IDs. The local layers retain at most 511 prior KV rows for the next query. Layer four retains the full history.

The saved file contains input IDs, attention and feed-forward stages, hidden states, and all vocabulary logits for the final short position and the last five long positions. Expert slots are sorted by ID. `reduction_order` maps them back to the eager sum order. The shared projection matrices are stored input-first and evaluated with output-major linear weights to preserve CPU rounding. The `control` group changes only the first MoE layer's bias and normalisation scales on a copy.

## Offline compilation and later hardware check

In Linux or WSL with Triton 3.9.0 cached, run the following from the repository root.

~~~sh
PYTHONPATH=. uv run --offline --no-project --with triton==3.9.0 python scripts/ergo-compile.py runs/tiny-ergo/new-gfx90a
~~~

The [compiler](scripts/ergo-compile.py) produced 12 gfx90a ELF objects in `runs/tiny-ergo/gfx90a`. Each of the 128/128 and 8192/4096 geometries covers packed up and down, grouped up and down, fused up with squared ReLU, and RMS merge. The full routed bank needs 64-bit offsets because one projection occupies 4 GiB. The manifest records source and object hashes. The objects are compilation evidence only.

For a later MI210 comparison, use a Linux checkout with ROCm PyTorch, Triton and safetensors, the same pinned snapshot and the verified CPU output directory. Select an authorised gfx90a device. The [replay](cdna2/tiny_ergo_replay.py) defaults to CPU and only launches kernels with the explicit device option.

~~~sh
ROCR_VISIBLE_DEVICES=0 python -m cdna2.tiny_ergo_replay staging/tiny-ergo-66d2756 runs/tiny-ergo/verified runs/tiny-ergo/mi210.json --device gfx90a
~~~

Replay checks routing, both packed projections, fused activation, shared projection and merge. It records per-stage maximum differences and exits unsuccessfully on any mismatch. Investigate the first difference before timing. Keep the [existing full-shape and official checks](TESTING.md#grouped-expert-diagnostics).

## MI210 replay on 13 December 2026

The seven device cases matched routing IDs, gains and fused activation. Two cases matched all checked stages. In the first short case the down projection differed by at most 4.66 × 10⁻¹⁰ and the shared projection by 7.63 × 10⁻⁶. Its final MLP matched. All three 514-token layer outputs had differences. The largest was 0.03125 in layer three.

Run [the fixed-input check](scripts/mi210/ergo_drift.py) with the snapshot directory, reference directory and a fresh JSON path. Compare its report with the original replay using `validate(report, replay)`. The nine stages per case include the two shared projections, the second shared projection with CPU input, and four combinations of inputs to the merge. The higher-precision dot checks cover only coordinates where the two BF16 results differ.

| Inputs to the device merge | Differing final values across seven cases |
|---|---:|
| Both device branches | 120 |
| CPU routed branch | 118 |
| CPU shared branch | 3 |
| Both CPU branches | 1 |

Replacing the shared branch removed all 116 differences in layer three. One difference remained in layer one with both branches fixed. Check the RMS reduction and gain accumulation there. The original exactness criterion remains unmet. The separate synthetic full-width screen passed 65 stage checks. Real-model accuracy and serving remain open.
