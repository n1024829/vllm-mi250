# Ergo DSpark on CPU

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

**The new compensated CPU attention calculation agrees with an independent FP64 reference at the FP32 output boundary** on both tested inputs. The original FP32 implementations still disagree, including nine different proposal IDs on a second fixture. See [the numerical investigation](2026-12-15-ergo-dspark.md#numerical-investigation) for the limits of this result.

On 14 December 2026, two independent processes consumed all **62 BF16 draft tensors** in the [pinned 6,476,228,114-byte checkpoint](../../src/vllm_cdna2/data/ergo-dspark.lock.json). The output reports matched byte for byte. The test used CPU PyTorch 2.15.0 with four threads. **Serving remains disabled.** The pinned vLLM 0.35.0 registry has no Ergo target implementation.

## What ran

The draft depends on the target's hidden states, embedding table and language model head. The [CPU reference](../../src/vllm_cdna2/models/ergo/ergo_dspark_cpu.py) supplies deterministic synthetic inputs for those three dependencies. It uses five context positions, five 8,192-wide taps per position, two distinct embedding rows and an untied rank-32 readout covering the 262,144-token vocabulary. The synthetic fixture can produce large residuals, reaching 3.34 billion here. It cannot estimate acceptance, answer quality or throughput.

Both checkpoint files pass size and SHA-256 checks before local safetensors loading. The reference validates every name, dtype and shape, maps weights on CPU, and converts 256 output rows at a time for FP32 linear algebra. Each projection rounds to BF16. One context projection feeds all five GQA layers. The query block has one anchor token and seven mask tokens. **All eight positions predict the next token.** Each layer uses causal sliding attention over up to 32,768 keys including the current position, with split-half rotary embeddings. The [source check](../../src/vllm_cdna2/models/ergo/ergo_dspark_cpu_pin.py) verifies the pinned 3,745-file vLLM tree and executes its isolated configuration methods. They resolve target IDs 1, 16, 31, 46 and 61 to captures 2, 17, 32, 47 and 62.

At each of the eight greedy steps, the previous token selects a 256-wide Markov embedding. Its vocabulary projection adds a BF16 bias to the synthetic base logits. The FP32 confidence head reads the current hidden state and the same previous-token embedding. A second chain starts at the last vocabulary ID while keeping the backbone fixed. It is a head-only control. The probe compares both chains against isolated vLLM Markov, confidence and sampling functions with CPU replacements for runtime layers. Confidence is recorded for diagnostics regardless of adaptive scheduling.

## Findings

| CPU comparison | Result |
|---|---|
| Greedy IDs versus pinned sequential functions with identical hidden states | 16/16 matched on each attention path |
| Largest confidence gap versus those functions | 8.94 × 10⁻⁸, within 2 × 10⁻⁶ |
| Explicit causal mask versus independently cropped per-query attention, FP64 | Largest absolute gap 9.99 × 10⁻¹¹ or less |
| Same comparison in FP32 at absolute and relative tolerance 5 × 10⁻⁵ | **Failed** at 484 of 327,680 values using the explicit path's inputs and 560 using the cropped path's inputs |
| Final outputs between the two complete draft passes | 47,206 of 65,536 BF16 hidden entries differed, maximum gap 0.8125. Confidence changed by at most 0.002618. All 16 greedy choices were unchanged. |

The first FP32 difference outside tolerance occurred at layer 0, head 1, query 2, channel 74, all zero-based. The two implementations pass the same masks and layout check in FP64. The report retains the failed FP32 comparison separately from the token results. The next useful input is a verified capture of target features, embedding rows and genuine base logits for identical prefixes. Real target data would allow checking the affected coordinates under representative activation scales.

The offline Triton probe interpreted the pinned anchor-first input kernel in 18 mixed cases, covering all rejection lengths 0 through 8 with 16- and 64-token pages. It checked discarded context slots, sample indices, predicted positions, request reordering and padding. Both greedy kernels also chose the expected IDs for four full-vocabulary FP32 fixtures including ties and NaNs. Offline gfx90a compilation with BF16 greedy input produced three ELF objects. Input preparation, partial reduction and final selection used 20, 36 and 5 vector registers respectively, with zero reported register spills. These are static compiler observations.

## Numerical investigation

The [CPU experiment](../../src/vllm_cdna2/models/ergo/ergo_dspark_numerics.py) repeats the original two passes, then runs two more full draft passes from the same synthetic input. One uses masked attention with compensated FP32 arithmetic. The other crops each query's valid keys and values independently and calls FP64 scaled dot-product attention. Both preserve the FP32 attention output followed by a BF16 store. The projections and Markov chain use the original precision. The comparison also checks an explicit FP64 mask against FP64 cropped attention with absolute and relative tolerance 10⁻¹⁰.

| Synthetic target input | Original FP32 errors on explicit / cropped inputs | Original differences in final hidden values | Original proposal differences | Compensated vs reference |
|---|---:|---:|---:|---|
| Seed 1406, 5 context positions | 484 / 560 | 47,206 / 65,536 | 0 / 16 | 0 hidden, confidence or ID differences |
| Seed 24039, 11 context positions | 561 / 577 | 57,585 / 65,536 | 9 / 16 | 0 hidden, confidence or ID differences |

Each error count uses the unchanged absolute and relative tolerance 5 × 10⁻⁵ over 327,680 attention outputs. On the second fixture the original explicit and cropped passes differed from the corrected reference on six and three proposals respectively. Each fixture has one eight-token block and one eight-token control using the same hidden rows and a different previous token. The two passes that use corrected arithmetic produced identical results on both chains. The separate comparison against isolated pinned sampling functions still requires exact IDs and confidence error at most 2 × 10⁻⁶.

**How the errors arise.** Hold Q, K and V fixed on the original explicit trajectory. Computing only the scaled QK scores in FP32 and the rest in FP64 put 431 outputs outside tolerance on seed 1406 and 482 on seed 24039. Rounding the scores and evaluating softmax in FP32 after high-precision QK put 127 and 139 outside. Rounding the probabilities and performing the weighted sum in FP32 gave 7 and 12. These counts overlap. Small changes in attention can cross a BF16 rounding boundary and propagate through subsequent draft layers.

**What changed.** The candidate represents intermediate sums and products with two FP32 terms, retaining the residual of each addition and multiplication. It subtracts the largest unscaled score before scaling and uses a range-reduced exponential and compensated weighted sum. Centering first eliminated one remaining near-midpoint FP32 difference on fixed layer-2 inputs. The method matches every rounded FP64 attention result on the tested operands, including operands from the original failing trajectories. The candidate is a short CPU diagnostic for BF16 inputs at the observed scales. It drops exponential terms below a shifted score of −87. Its extra arithmetic has no device performance evidence.

**Why the residuals stay large.** The last layer's pre-MLP normalised RMS was 0.586 and 0.580 on the two runs. After the gated product, RMS reached 80,071 and 76,013. The largest MLP outputs were 3.39 and 3.02 billion, both at channel 2094. Recalculating the largest MLP output in each layer from the actual BF16 operands using an FP64 dot reproduced all ten peaks after BF16 rounding. Final normalisation brought RMS back to 2.70 and 2.82. The test preserves the checkpoint scales. Real target activations are still needed to establish the typical range and acceptance.

## Reproduce

Use the repository root, the draft and test dependencies, and the pinned vLLM source in `staging/vllm-0.35.0`. The first command downloads the two pinned files if absent. Omit `--download` to require an offline snapshot. Choose fresh report paths.

```sh
python -m cdna2.cpu_drafts ergo staging/ergo-dspark-dd6ea89 --download
python -m pytest --tier draft_cpu tests/tiers/draft_cpu/test_ergo_dspark_cpu.py tests/tiers/draft_cpu/test_ergo_dspark_numerics.py -q
python -m cdna2.ergo_dspark_cpu staging/ergo-dspark-dd6ea89 runs/ergo-dspark-new/report.json
python -m cdna2.ergo_dspark_numerics staging/ergo-dspark-dd6ea89 runs/ergo-dspark-new/corrected.json
```

Use Linux or WSL with cached Triton 3.9.0 and NumPy for the compiler and interpreter.

```sh
export PYTHONPATH=.
uv run --offline --no-project --with triton==3.9.0 --with numpy python scripts/ergo_dspark_triton.py compile runs/ergo-dspark-new/gfx90a
TRITON_INTERPRET=1 uv run --offline --no-project --with triton==3.9.0 --with numpy python scripts/ergo_dspark_triton.py interpret runs/ergo-dspark-new/interpret
```

Local reports under `runs/ergo-dspark-cpu-20261214` are `verified.json`, `verified-repeat.json`, `gfx90a/report.json` and `interpret/report.json`. The two PyTorch reports have SHA-256 `cf92c8521ac4dc88fae7c0ed94a649a702b4cc3267ce2ac2f6239278420d4c56`. That fingerprint is specific to this CPU setup.

The three-thread numerical comparison produced `corrected.json` and `corrected-repeat.json` under `runs/ergo-dspark-numerics-20261214`. The two independent processes wrote byte-identical reports with SHA-256 `7b520335a68cdc89e2a0f51065b6d6ca5a1116cc66899c404e4413ccfc70e55f`. Both reports retain the original failures alongside the corrected comparisons. All 15 Ergo DSpark CPU tests passed.
