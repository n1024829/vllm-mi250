# M2.17 · Petit GEMM shapes for Mistral 5 Nano · 21 December 2026

**Test a lossless weight layout in Nano's ordered expert kernel first.** Both routed matrices fit Petit's dense MXFP4 shapes. Single-token decode gives each selected expert just one row. Petit's smallest dense tile has 16 rows, its repacker loses the sign of zero and its [fused MoE build](https://github.com/causalflow-ai/petit-kernel/blob/d6f5289987ac01234830682840b65bad8256f1b0/lib/moe/rocm/CMakeLists.txt) excludes gfx90a. Keep the dense kernel as a separate numerical experiment for busy experts during prefill.

This is a CPU study of TP1 at `23d00c9` with [Petit pinned at d6f5289](../../src/vllm_cdna2/data/runtime.lock.json). No GPU timing, runtime dependency or profile change. The [AMD article](https://rocm.blogs.amd.com/artificial-intelligence/fp4-mixed-precision/README.html) benchmarks dense Llama 70B shapes at M = 16 and 256. Those speedups do not predict Nano latency.

## Work per token

Use A[M,K] × W[N,K]ᵀ → Y[M,N]. For the routed rows, M is the number of assignments **to one expert in one layer**. The [schema](../../src/vllm_cdna2/models/mistral5_nano/layout.py) and [forward pass](../../src/vllm_cdna2/models/mistral5_nano/model.py) give 28 routed layers, each selecting ten of 512 experts. W1 shares a prepared latent row across ten IDs. W2 consumes a different activated row for every slot.

| TP1 operation | N × K | Weight format in memory | Calls or matrices per decoded token |
|---|---|---|---|
| Routed W1 | 4096 × 768 | MXFP4 | 28 × 10 matrices |
| Routed W2 | 768 × 4096 | MXFP4 | 28 × 10 matrices |
| Latent down and up | 768 × 3072, 3072 × 768 | BF16 | 28 pairs |
| Router | 512 × 3072 | BF16 storage | 28 |
| Shared W1 and W2 | 4096 × 3072, 3072 × 4096 | MXFP8 | 28 pairs |
| Dense FFN | 12288 × 3072, 3072 × 12288 | MXFP8 | 4 pairs |
| GDP Q, K, V | 3072, 9216, 4608 outputs each from K = 3072 | BF16 | 32 triples |
| GDP beta, decay, gate and output | 72, 24, 1536 outputs from K = 3072, then 3072 × 1536 | BF16 | 32 sets |
| Sparse Q, K, V, index query and output | 4096, 256, 256, 512 outputs from K = 3072, then 3072 × 4096 | MXFP8 | 8 sets |
| Sparse index key and weights | 128 × 3072, 4 × 3072 | BF16 | 8 pairs |
| Vocabulary | 262144 × 3072 | BF16 storage, FP32 projection | 64 tiles of 4096 outputs |

Only the first two rows match the packed weight format. Each matrix uses 1.59375 MiB including E8M0 scales. That gives 31.875 MiB per routed layer or 892.5 MiB per token. Across all 512 experts the 28 banks occupy 44.625 GiB. Repack incrementally during loading and release the original device tiles. A second full bank is impractical on a 64 GiB die.

For perspective, counting each selected projection weight and scale once, routed experts account for 11.5% of 7,745.44 MiB and 29.6% of 5.95 billion multiply-adds per token. This counts all linear weights in the schema including sparse projections, GDP gates and the full head. It excludes embeddings, convolutions, state traffic, temporary casts and cache effects. Profile GDP projections (3,762 MiB) and the head (1,536 MiB) alongside experts before estimating any serving gain.

## Which M matters?

- **Decode.** The [ordered path](../../src/vllm_cdna2/models/mistral5_nano/ordered_mx.py) launches one grid per projection across ten slots. Ten independent M = 1 problems give 56 projection launches across the model. A loop over dense Petit calls would require 560. A single M = 10 GEMM would apply the wrong weights.
- **Prefill.** With T input rows, the counts sum to 10T. The mean over all 512 experts is 0.33 at T = 17, 1.23 at 63, 9.84 at 504 and 10 at 512. The active-expert distribution depends on routing. The [4K candidate](../../src/vllm_cdna2/models/mistral5_nano/weights.py) serialises short calls through 16 rows and the ordered kernel still assigns one slot per program on longer calls. A 4K context does not imply M = 4096.
- **Short trace check.** I verified the layer hashes from the [pinned CPU replay](../../src/vllm_cdna2/models/mistral5_nano/guest_cpu.py) and counted the ten distinct IDs per row. The five teacher-forced histories (65 rows including continuations) made 18,200 assignments. Grouping within each history and layer yielded 8,234 nonempty groups, including 4,632 singletons and 1,552 pairs. The largest group had 14 rows. These are hypothetical groups across time. The histories contain only 11–14 rows each and cannot establish long-prefill reuse.

For these hypothetical groups, useful rows divided by `sum(ceil(M / tile) × tile)` gives 75.6% for tile 2, 48.3% for 4, 26.8% for 8 and 13.8% for 16. At decode M = 1, only 6.25% of a 16-row tile is useful. These ratios describe row capacity, not elapsed time. Capture real per-layer histograms at 17, 62/63, 504 and 512 rows. Report both the fraction of assignments in groups of at least 16 and the cost of sorting and restoring slots. Compare stable pairing from M2.12 before building a grouped MFMA path.

## What Petit would dispatch

The [bindings](https://github.com/causalflow-ai/petit-kernel/blob/d6f5289987ac01234830682840b65bad8256f1b0/lib/pybind/fp4.cc) and [repack layouts](https://github.com/causalflow-ai/petit-kernel/blob/d6f5289987ac01234830682840b65bad8256f1b0/lib/gemm/rocm/quantization/fp4/quantization_utils.cuh) fit both shapes with K divisible by 256, N by 32 and one scale per 32 values. For each precision mode, multiply the first three [generator fields](https://github.com/causalflow-ai/petit-kernel/blob/d6f5289987ac01234830682840b65bad8256f1b0/lib/gemm/rocm/quantization/fp4/gen_solution_list.cc) by 16 to obtain tile M × N × K. Filter on exact N and K divisibility per the [chooser](https://github.com/causalflow-ai/petit-kernel/blob/d6f5289987ac01234830682840b65bad8256f1b0/lib/gemm/rocm/quantization/fp4/algo_chooser.cc). With BF16 input and output, the following are source predictions, pending compilation and device checks.

| Projection | Eligible configurations | M = 1 default tile | N blocks per expert | K steps |
|---|---:|---|---:|---:|
| W1 | 28 | 16 × 32 × 256 | 128 | 3 |
| W2 | 39 | 16 × 32 × 512 | 24 | 8 |

Both defaults partition K across four waves. W1 cannot use a 512-wide K tile because 768 leaves a tail. W2 admits that tile but offers much less parallelism along N. Also screen 16 × 64 × 128 and 16 × 128 × 64 for both. Keep the gfx90a high-precision setting explicit when forcing a solution ID. The [grid](https://github.com/causalflow-ai/petit-kernel/blob/d6f5289987ac01234830682840b65bad8256f1b0/lib/gemm/rocm/quantization/fp4/gemm_fp4_fp16_grid.cuh) allows a partial M tile. Its MFMA and block reduction have no guarantee of reproducing Nano's four ordered FP32 sums.

## Checkpoint and proposed layout

All four target shards matched the [locked transfer plan](../../src/vllm_cdna2/models/mistral5_nano/nano_transfer.py) for `734979ee6f2e51b194a223139ce58b00f7a6dde2`. I counted code 8 in both nibbles of each `layers.*.experts.*` weight byte and took the extrema of the matching scale bytes. Every one of the 14,336 matrices in **each** projection contained negative zero.

| Matrix | E8M0 codes | Negative-zero nibbles | Share |
|---|---:|---:|---:|
| W1 | 61–124 | 2,108,721,216 | 4.68% |
| W2 | 90–125 | 2,706,247,798 | 6.00% |

[PetitFormat](https://github.com/causalflow-ai/petit-kernel/blob/d6f5289987ac01234830682840b65bad8256f1b0/lib/gemm/rocm/quantization/fp4/quantization_utils.cuh) clears the sign for zero magnitude. That violates decoded bit equality with the [common packed reader](../../src/vllm_cdna2/kernels/common/nvfp4/packed_ops.py). It does not establish a change in logits. The observed scales alone cannot certify MFMA intermediates against the [MI200 denormal limitation](https://github.com/causalflow-ai/petit-kernel/blob/d6f5289987ac01234830682840b65bad8256f1b0/README.md#known-limitations).

Borrow Petit's idea of placing adjacent wave loads together. Keep the original nibbles and a separate scale array. For B outputs per wave, reshape each matrix as follows and apply the same permutation to scales with the last dimension omitted.

~~~python
# Each 32-value group occupies 16 bytes. No arithmetic or nibble changes.
tiles = packed.reshape(N // B, B, K // 32, 16).transpose(1, 2).contiguous()
~~~

At B = 16 each K step addresses 256 contiguous weight bytes and 16 scale bytes. The current row strides are 384 bytes for W1 and 2,048 for W2. A CPU byte permutation and inverse recovered all four buffers exactly for layer 5, expert 0 at B = 8, 16 and 32. This checks indexing only. Start with B = 16, reuse the [common decoder](../../src/vllm_cdna2/kernels/common/mxfp4/weights.py) and retain the ordered K loop. Measure narrower and wider tiles independently for W1 and W2. Check generated loads, registers and spills.

## Proposed gate

1. Keep the experiment off by default. On CPU check the inverse, both zero signs, all E2M1 codes, scale boundaries, changing routes and the original slots. Preserve [MXFP8 activation preparation, clamped squared ReLU and FP32 gain combination](../../src/vllm_cdna2/models/mistral5/mistral5_launch.py). TP2 has local W1 and W2 shapes of 2048 × 768 and 768 × 2048. Keep it separate because W2 partials must remain FP32 until reduction across ranks.
2. Estimate 30 minutes on one pre-staged gfx90a die for an isolated component screen after implementation and separate approval. Require two clean passes with exact decoded words, four partials, BF16 outputs and combined rows before timing. Compare the original and permuted layouts in both launch orders with rotating weights. Report median and min–max over at least five warmed trials per order for W1, W2 and the whole block including grouping. Advance only if the whole-block median improves in both orders.
3. A separate approved model run must confirm dispatch, unchanged routes, greedy IDs and stops, the existing 0.10 nat bound, 4K behaviour, memory and end-to-end gains. Roll back by disabling the experiment, discarding repacked buffers and captured graphs, restarting from the locked checkpoint and verifying the original dispatch and outputs.
