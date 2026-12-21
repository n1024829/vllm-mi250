# M2.22 · Lossless Nano expert layout · 21 December 2026

**CPU and offline gfx90a checks passed. Both projections default to the original layout.** This implements the M2.17 proposal on main `23d00c9`. It uses Petit's idea of arranging weights for adjacent loads. It requires no Petit library, format conversion or change to the checkpoint.

## Opt-in and rollback

For the ordered TP1 Nano 4K target, set either or both flags in the worker environment **before model construction**. A value selects the layout and the number of outputs per wave for all rows of that projection, including prefill.

| Setting | Default | Other values | Shape N × K |
|---|---|---|---|
| `VLLM_CDNA2_NANO_PETIT_W1` | 0 | 8, 16, 32 | 4096 × 768 |
| `VLLM_CDNA2_NANO_PETIT_W2` | 0 | 8, 16, 32 | 768 × 4096 |

Zero keeps row-major storage and the 16-output control. A value of 16 isolates the layout change at the same wave width. An enabled target requires `VLLM_CDNA2_NANO_4K=1`. The [binding](../../src/vllm_cdna2/models/mistral5_nano/integration.py) reads the settings once. Draft banks remain row-major and TP2 cannot enable this experiment. Invalid values fail before loading. No profile or launcher enables either flag.

When either flag is enabled, read `target.model.ordered.petit_dispatch` before and after a call. The keys are pairs such as `("w1", 8)` and `("w2", 0)`. Expect 28 launches of each projection for one full single-token target pass. Counters track Python calls, including capture. Replaying a graph bypasses Python. With both switches off the counter stays empty.

To roll back, clear both flags, discard the engine and its graphs and reload the locked weights. Verify `target.model.tiles == (0, 0)`, three-dimensional expert banks, no dispatch counter increments and known outputs. Never change the reader on an already loaded bank.

## Layout and arithmetic

For B outputs per wave, the [streaming loader](../../src/vllm_cdna2/models/mistral5_nano/weights.py) places a single matrix into its final allocation at a time. For each expert, reshape the bytes to `[N/B, B, K/32, 16]`, swap axes 1 and 2 and copy into contiguous storage. Apply the same permutation to E8M0 scales without the last dimension. Swap back and reshape to recover the original bytes. No padding or second resident bank is required. Temporary transfer buffers, load latency and peak device memory remain unmeasured.

Each [ordered wave](../../src/vllm_cdna2/models/mistral5_nano/ordered_mx.py) uses the [common MXFP4 reader](../../src/vllm_cdna2/kernels/common/mxfp4/weights.py) with a physical row of 32 values. It advances by B groups per K step, reading 16B consecutive weight bytes and B scale bytes. The grid still spans all ten slots and all output tiles. W1 shares each input across ten routes. W2 reads the activated input for its own slot. Four sequential FP32 partial sums, their final order, BF16 stores, activation preparation and the ordered gain reduction stay unchanged.

## Evidence

With the [pinned runtime](../../src/vllm_cdna2/data/runtime.lock.json), no GPU devices and networking disabled, the installed wheel passed 589 CPU, 432 draft CPU and 250 runtime CPU tests. Ruff, formatting, source and wheel builds, wheel contents, bare imports and local vLLM 0.35.0 API checks passed. The local source fingerprint covered 3,745 Python files. Raw evidence stays outside Git.

- [Loader tests](../../tests/draft_cpu/test_nano_petit_layout.py) invert both full-size projections and scales for two synthetic experts, including independent widths, reversed load order, signed zeros and reserved-scale rejection. A separate CPU check sampled expert 0 of every routed layer of Nano `734979ee6f2e51b194a223139ce58b00f7a6dde2`. For all 28 layers and all three widths, both matrices and scales round-tripped byte for byte. Decoding the permuted groups and restoring row order matched the original BF16 words exactly.
- The [interpreter](../../tests/helpers/nano_petit.py) checked all packed byte values at scale codes 0, 1, 127 and 254. Code 254 with large magnitudes deliberately exercises overflow and emits a warning. The independent CPU decoder agrees on the resulting words. The projection checks use full K, two output tiles and two slots per width. They match independent FP32 partials bitwise and the untiled kernel's BF16 outputs. The pinned interpreter truncates BF16 stores. Hardware round-to-nearest-even parity remains open.
- A reduced 512-expert block exercised W1, W2, both preparations and combine with changed routes, expert 511 and a zero gain. One-row cases covered all widths. A 17-row comparison used W1 = 8 and W2 = 32. The 504- and 512-row checks validate shapes and grid dispatch with meta tensors only.

## Offline wave64 compilation

The [runtime tests](../../tests/runtime_cpu/test_nano_petit.py) compile both actual N × K shapes with one wave, one stage and FP fusion disabled. All 16 code objects reported zero private scratch, LDS and scalar/vector spills. Each register cell gives VGPR / SGPR counts per compiler metadata. Aligned builds specify 16-byte pointer divisibility.

| Layout | W1 generic | W2 generic | W1 aligned | W2 aligned | W1 + W2 waves per token per layer |
|---|---:|---:|---:|---:|---:|
| Original 16 | 62 / 29 | 52 / 28 | 44 / 23 | 44 / 22 | 3,040 |
| Tiled 8 | 32 / 22 | 32 / 22 | 32 / 22 | 32 / 22 | 6,080 |
| Tiled 16 | 42 / 28 | 42 / 27 | 44 / 23 | 44 / 22 | 3,040 |
| Tiled 32 | 57 / 38 | 57 / 36 | 60 / 23 | 60 / 22 | 1,520 |

With both flags off, instruction and operand sequences matched the separately compiled main kernel for both shapes and both alignments after excluding labels, comments and directives. Aligned tiled 32 emits 64-bit global loads and uses more registers. Tiled 8 uses fewer registers but doubles the number of waves. These observations do not establish a speed ranking.

## Proposed device check

Allow an estimated 30 GPU minutes on one pre-staged gfx90a die for an isolated component comparison, subject to separate approval. No device run was performed. Start with 16 against the original layout, then vary W1 and W2 independently. Use the pinned image and verified wheel. Require two clean passes with exact decoded words, partials, BF16 slots and combined outputs, changed routes and successful rollback before timing. Stop on a mismatch, missed dispatch or memory failure.

Rotate matched weights and record W1, W2 and full-block medians and min–max over at least five warmed trials in each launch order. Include 1, 17, 504 and 512 rows. Require lower full-block medians in both orders for the intended workload. Before promotion, separately qualify the model with unchanged routes, greedy IDs and stops, the existing 0.10 nat limit, 4K boundaries, memory and end-to-end latency. Keep both switches off pending those results.
