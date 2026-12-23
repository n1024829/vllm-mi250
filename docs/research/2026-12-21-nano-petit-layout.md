# M2.22 · Lossless Nano expert layout · 21 December 2026

**CPU and offline gfx90a checks passed. Both projections default to the original layout.** This implements the M2.17 proposal and is integrated with current `main` at `880f8dd` (merge `7a1605f`). It uses Petit's idea of arranging weights for adjacent loads. It requires no Petit library, format conversion or change to the checkpoint.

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

After integration with current `main` at `880f8dd`, the [pinned runtime](../../src/vllm_cdna2/data/runtime.lock.json) passed 761 CPU, 472 draft CPU and 282 runtime CPU tests with CPU device selection and no GPU access. The existing kernel-search compiler contract now passes `TILED=False` to the extended expert kernel. Ruff, formatting, hygiene, whitespace, the wheel build, bare imports and pinned vLLM 0.35.0 API checks passed, and all five GitHub CI jobs passed. Raw evidence stays outside Git.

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

## Device component screen · 22 December 2026

One gfx90a GCD on an AMD Instinct MI250X / MI250 node (`electra018`), Slurm job 11808, 104 CUs, 68.7 GB visible memory, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, Triton 3.8.0. The SIF was built from the pre-rewrite branch commit `5d4f628`, no longer present in the rewritten repository history (wheel `vllm_cdna2-0.2.0-py3-none-any.whl` SHA-256 `b153e783fab690d41f30788054f9a51525eedd60c0cbbb091310f30bb3a2b024`); the report and raw timing samples are outside Git at `runs/pr36/petit-11808.json`. This is a component screen on one MI250 GCD, not the MI210 or full-model 4K qualification.

The added [`scripts/mi210_nano_petit.py`](../../scripts/mi210_nano_petit.py) runner checked the opt-in parsing for every W1/W2 combination, then ran 30 parity passes: all 15 non-control tile combinations times two matched synthetic weight sets, over 1, 17, 504 and 512 rows with both original and reversed routes. Each pass compared the prepared activation, both projection outputs, the intermediate activation and the combined BF16 output byte-for-byte against the untiled control, required exact dispatch counters for `("w1", w1)` and `("w2", w2)`, and repeated the control after each candidate as a rollback check. All 30 passes matched exactly; the peak allocated device memory was 7,412,785,152 bytes.

Timing rotated matched weight sets between the two launch orders: order AB used seed 2231 for control then candidate; order BA used seed 2232 for candidate then control. Each layout got two warm-ups and five measured trials at every row count. Values below are median (minimum–maximum) milliseconds; AB and BA are reported separately.

| Rows | W1/W2 tiles | AB full block ms | BA full block ms | AB W1 ms | AB W2 ms | BA W1 ms | BA W2 ms |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | 0/0 | 0.27 (0.27–0.28) | 0.27 (0.26–0.28) | 0.11 (0.11–0.12) | 0.16 (0.16–0.16) | 0.11 (0.11–0.12) | 0.15 (0.15–0.16) |
| 1 | 8/0 | 0.28 (0.28–0.29) | 0.28 (0.27–0.30) | 0.12 (0.12–0.12) | 0.16 (0.16–0.16) | 0.12 (0.12–0.13) | 0.16 (0.16–0.16) |
| 1 | 16/0 | 0.27 (0.27–0.28) | 0.28 (0.27–0.28) | 0.12 (0.12–0.13) | 0.16 (0.16–0.17) | 0.11 (0.11–0.12) | 0.16 (0.16–0.16) |
| 1 | 32/0 | 0.28 (0.27–0.29) | 0.27 (0.27–0.28) | 0.12 (0.11–0.12) | 0.16 (0.16–0.17) | 0.11 (0.11–0.12) | 0.16 (0.15–0.16) |
| 1 | 0/8 | 0.26 (0.26–0.27) | 0.27 (0.26–0.27) | 0.11 (0.11–0.11) | 0.15 (0.15–0.15) | 0.11 (0.11–0.12) | 0.15 (0.15–0.15) |
| 1 | 0/16 | 0.28 (0.28–0.29) | 0.28 (0.27–0.29) | 0.11 (0.11–0.11) | 0.16 (0.16–0.16) | 0.11 (0.11–0.13) | 0.17 (0.16–0.17) |
| 1 | 0/32 | 0.31 (0.29–0.32) | 0.31 (0.29–0.32) | 0.11 (0.11–0.12) | 0.18 (0.17–0.18) | 0.11 (0.11–0.12) | 0.17 (0.17–0.18) |
| 1 | 8/8 | 0.27 (0.27–0.28) | 0.27 (0.27–0.28) | 0.12 (0.12–0.13) | 0.15 (0.15–0.16) | 0.12 (0.12–0.13) | 0.15 (0.15–0.15) |
| 1 | 16/16 | 0.28 (0.28–0.30) | 0.28 (0.28–0.29) | 0.11 (0.11–0.12) | 0.16 (0.16–0.16) | 0.11 (0.11–0.13) | 0.16 (0.16–0.16) |
| 1 | 32/32 | 0.32 (0.32–0.33) | 0.32 (0.32–0.33) | 0.11 (0.11–0.12) | 0.17 (0.17–0.18) | 0.11 (0.11–0.12) | 0.17 (0.17–0.18) |
| 1 | 8/32 | 0.32 (0.30–0.33) | 0.32 (0.31–0.32) | 0.12 (0.12–0.13) | 0.20 (0.17–0.20) | 0.12 (0.12–0.13) | 0.20 (0.20–0.20) |
| 1 | 32/8 | 0.27 (0.27–0.28) | 0.27 (0.26–0.29) | 0.11 (0.11–0.12) | 0.15 (0.15–0.16) | 0.12 (0.11–0.12) | 0.15 (0.15–0.16) |
| 17 | 0/0 | 2.32 (2.30–2.33) | 2.30 (2.29–2.31) | 0.84 (0.83–0.85) | 1.53 (1.51–1.54) | 0.84 (0.84–0.84) | 1.50 (1.48–1.51) |
| 17 | 8/0 | 2.58 (2.56–2.61) | 2.57 (2.54–2.58) | 1.09 (1.08–1.09) | 1.53 (1.52–1.54) | 1.10 (1.09–1.11) | 1.49 (1.49–1.51) |
| 17 | 16/0 | 2.18 (2.17–2.19) | 2.14 (2.14–2.16) | 0.70 (0.70–0.71) | 1.53 (1.52–1.54) | 0.70 (0.70–0.71) | 1.50 (1.49–1.51) |
| 17 | 32/0 | 2.07 (2.06–2.08) | 2.05 (2.01–2.05) | 0.60 (0.59–0.60) | 1.53 (1.50–1.54) | 0.60 (0.59–0.60) | 1.50 (1.49–1.51) |
| 17 | 0/8 | 1.90 (1.89–1.94) | 1.91 (1.90–1.92) | 0.84 (0.83–0.84) | 1.07 (1.04–1.07) | 0.84 (0.84–3.98) | 1.05 (1.04–1.06) |
| 17 | 0/16 | 1.55 (1.54–1.55) | 1.55 (1.55–1.56) | 0.84 (0.83–0.84) | 0.72 (0.72–0.72) | 0.84 (0.84–0.85) | 0.72 (0.72–0.72) |
| 17 | 0/32 | 1.45 (1.44–1.45) | 1.46 (1.45–1.46) | 0.84 (0.84–0.85) | 0.63 (0.63–0.64) | 0.85 (0.85–0.86) | 0.63 (0.63–0.64) |
| 17 | 8/8 | 2.12 (2.12–2.13) | 2.13 (2.12–2.14) | 1.10 (1.10–1.11) | 1.07 (1.06–1.08) | 1.12 (1.11–1.13) | 1.06 (1.05–1.08) |
| 17 | 16/16 | 1.40 (1.40–1.41) | 1.40 (1.40–1.41) | 0.70 (0.70–0.70) | 0.72 (0.72–0.72) | 0.71 (0.70–0.71) | 0.72 (0.72–0.72) |
| 17 | 32/32 | 1.21 (1.20–1.21) | 1.21 (1.21–1.21) | 0.59 (0.59–0.60) | 0.63 (0.63–0.63) | 0.60 (0.59–0.60) | 0.63 (0.63–0.63) |
| 17 | 8/32 | 1.69 (1.68–1.69) | 1.71 (1.71–1.72) | 1.11 (1.10–1.11) | 0.63 (0.63–0.63) | 1.12 (1.12–1.14) | 0.63 (0.63–0.64) |
| 17 | 32/8 | 1.63 (1.62–1.64) | 1.62 (1.61–1.63) | 0.59 (0.59–0.60) | 1.08 (1.07–1.08) | 0.60 (0.59–0.60) | 1.06 (1.06–1.07) |
| 504 | 0/0 | 75.73 (75.69–75.74) | 75.70 (75.67–75.79) | 22.18 (22.14–22.18) | 53.41 (53.36–53.48) | 22.16 (22.15–22.18) | 53.41 (53.38–53.43) |
| 504 | 8/0 | 83.21 (83.19–83.23) | 83.13 (83.12–83.19) | 29.68 (29.66–29.70) | 53.41 (53.38–53.45) | 29.63 (29.62–29.65) | 53.41 (53.34–53.42) |
| 504 | 16/0 | 72.18 (72.12–72.21) | 72.14 (72.11–72.23) | 18.61 (18.61–18.62) | 53.42 (53.39–53.46) | 18.61 (18.61–18.64) | 53.40 (53.37–53.44) |
| 504 | 32/0 | 68.70 (68.68–68.76) | 68.70 (68.62–68.72) | 15.19 (15.19–15.20) | 53.39 (53.39–53.41) | 15.19 (15.19–15.22) | 53.39 (53.35–53.43) |
| 504 | 0/8 | 62.01 (61.95–62.06) | 62.05 (62.03–62.14) | 22.15 (22.12–22.21) | 39.64 (39.59–39.69) | 22.15 (22.10–22.21) | 39.68 (39.66–39.72) |
| 504 | 0/16 | 44.45 (44.38–44.48) | 44.43 (44.40–44.44) | 22.16 (22.12–22.20) | 22.12 (22.10–22.12) | 22.13 (22.09–22.18) | 22.12 (22.07–22.13) |
| 504 | 0/32 | 38.67 (38.61–38.70) | 38.64 (38.61–38.66) | 22.61 (22.60–22.62) | 15.91 (15.84–15.92) | 22.59 (22.57–22.65) | 15.88 (15.86–15.90) |
| 504 | 8/8 | 70.90 (70.90–70.97) | 70.92 (70.87–70.98) | 30.39 (30.37–30.40) | 40.37 (40.33–40.37) | 30.36 (30.33–30.40) | 40.41 (40.38–40.46) |
| 504 | 16/16 | 41.27 (41.26–41.30) | 41.30 (41.28–41.32) | 18.62 (18.62–18.63) | 22.52 (22.50–22.53) | 18.62 (18.61–18.66) | 22.51 (22.49–22.55) |
| 504 | 32/32 | 31.24 (31.22–31.25) | 31.25 (31.19–31.27) | 15.19 (15.18–15.19) | 15.87 (15.85–15.89) | 15.19 (15.18–15.23) | 15.88 (15.87–15.91) |
| 504 | 8/32 | 46.44 (46.40–46.47) | 46.36 (46.34–46.41) | 30.42 (30.39–30.43) | 15.88 (15.87–15.92) | 30.34 (30.33–30.41) | 15.88 (15.83–15.91) |
| 504 | 32/8 | 55.70 (55.62–55.71) | 55.76 (55.73–55.83) | 15.19 (15.18–15.19) | 40.32 (40.29–40.35) | 15.19 (15.18–15.23) | 40.41 (40.33–40.42) |
| 512 | 0/0 | 76.69 (76.63–76.69) | 76.79 (76.75–76.88) | 22.42 (22.40–22.42) | 54.15 (54.14–54.16) | 22.46 (22.41–22.49) | 54.17 (54.16–54.18) |
| 512 | 8/0 | 84.28 (84.26–84.33) | 84.43 (84.38–84.44) | 30.04 (30.04–30.05) | 54.21 (54.12–54.26) | 30.06 (30.04–30.11) | 54.16 (54.14–54.16) |
| 512 | 16/0 | 73.21 (73.17–73.25) | 73.29 (73.23–73.31) | 18.91 (18.90–18.91) | 54.22 (54.18–54.26) | 18.90 (18.90–18.95) | 54.16 (54.13–54.18) |
| 512 | 32/0 | 69.69 (69.67–69.75) | 69.72 (69.72–69.79) | 15.43 (15.43–15.43) | 54.13 (54.07–54.14) | 15.43 (15.43–15.45) | 54.14 (54.12–54.17) |
| 512 | 0/8 | 62.89 (62.81–62.91) | 62.96 (62.87–62.99) | 22.40 (22.39–22.43) | 40.26 (40.19–40.29) | 22.45 (22.44–22.47) | 40.29 (40.24–40.32) |
| 512 | 0/16 | 44.97 (44.95–44.99) | 45.91 (45.87–45.98) | 22.39 (22.39–22.41) | 22.43 (22.43–22.44) | 22.96 (22.89–23.02) | 22.83 (22.80–22.84) |
| 512 | 0/32 | 39.15 (39.10–39.21) | 39.22 (39.20–39.23) | 22.87 (22.86–22.88) | 16.13 (16.11–16.14) | 22.94 (22.89–22.97) | 16.14 (16.10–16.16) |
| 512 | 8/8 | 71.94 (71.91–72.03) | 71.99 (71.96–72.02) | 30.81 (30.78–30.81) | 41.00 (40.98–41.03) | 30.79 (30.78–30.84) | 41.01 (41.00–41.04) |
| 512 | 16/16 | 41.90 (41.87–41.95) | 41.92 (41.88–41.95) | 18.90 (18.90–18.91) | 22.82 (22.78–22.83) | 18.90 (18.90–18.96) | 22.83 (22.82–22.84) |
| 512 | 32/32 | 31.69 (31.64–31.71) | 31.71 (31.66–31.75) | 15.42 (15.42–15.44) | 16.12 (16.10–16.15) | 15.42 (15.42–15.46) | 16.12 (16.06–16.16) |
| 512 | 8/32 | 47.07 (47.05–47.10) | 47.05 (47.00–47.06) | 30.78 (30.77–30.80) | 16.14 (16.10–16.16) | 30.78 (30.77–33.34) | 16.13 (16.11–16.14) |
| 512 | 32/8 | 56.63 (56.54–56.66) | 56.61 (56.59–56.65) | 15.42 (15.42–15.43) | 41.00 (40.97–41.03) | 15.42 (15.42–15.47) | 41.02 (40.94–41.05) |

At the 512-row full-block workload, the 32/32 layout reduced the median from 76.69 ms (control, AB) and 76.81 ms (control, BA) to 31.69 ms and 31.71 ms, about 2.42x in both orders. 16/16 gave 41.90–41.92 ms (about 1.83x) and 0/32 gave 39.15–39.22 ms (about 1.96x). The 8/0 setting regressed (about 0.91x full block and 0.75x W1 at 512 rows), and 8/8 only partly offset that with its W2 gain (about 1.07x full block), so width 8 is not a standalone W1 speed win on this die. At one row the 32/32 layout was slower than control (about 0.84x) while 0/8 was neutral to slightly faster (0.98–1.02x); short-row latency therefore trades against full-block throughput. These are batching-component rates, not generated tokens per second, and do not establish a default: the full 4K model gates, peak memory with multiple layers, sustained load and rollback remain open. Keep both flags at zero pending model-level qualification.

## Paired M2.25 qualification · 23 December 2026

Slurm job `11900` completed all 20 stages of [M2.25 #11](https://github.com/n1024829/vllm-mi250/pull/11) on one gfx90a GCD of `electra018` (AMD Instinct MI250X / MI250, 104 CUs) in 1h43m46s with exit 0, `status: complete`, `rollback: passed` and `http: passed`. The qualification tested this branch at `83e5db97d0331c3ec211d9659305c30dbe423d77`, wheel SHA-256 `df849e545c992b34fc74b17ee1fa5422b98443cc7fe82aba332bc1c0872e73d4` and manifest `0cbc23a9606c76edc8a62c01f7df26b16bcf1b8ecd9c51b6cf96fee1de90b04f`, using SIF `6ea02b47…` and bundle `b7e27e62…`. Raw evidence remains outside Git under `runs/pr11/scratch/layout-11900/`; the [complete tables](https://github.com/n1024829/vllm-mi250/pull/11) include both wheels and both launch orders.

On this wheel, row-major and fixed 32/32 ran with identical graph and prefill flags. All full-block parity and control-rollback checks passed for both seeds, changed routes and both orders. Median (minimum–maximum) block time in milliseconds across both seeds:

| Rows | Layout | Forward order | Reverse order |
|---:|---|---:|---:|
| 1 | row | 0.2593 (0.2515–0.2969) | 0.2531 (0.2503–0.2667) |
| 1 | fixed 32/32 | 0.3082 (0.2867–0.3147) | 0.2934 (0.2775–0.3136) |
| 17 | row | 2.3242 (2.2856–2.3582) | 2.3169 (2.2955–2.3465) |
| 17 | fixed 32/32 | 1.2020 (1.1980–1.2074) | 1.1984 (1.1961–1.2035) |
| 504 | row | 77.9105 (77.8267–78.0588) | 77.9529 (77.8342–78.0096) |
| 504 | fixed 32/32 | 31.0521 (31.0019–31.0975) | 31.0485 (30.9936–31.1007) |
| 512 | row | 79.0426 (78.9173–79.2157) | 79.0677 (78.9566–79.1975) |
| 512 | fixed 32/32 | 31.5430 (31.4659–31.5922) | 31.5298 (31.4833–31.5826) |

Fixed 32/32 was about 1.93x faster at 17 rows and 2.51x at 504/512 rows, while one row was about 0.84x of row-major, in both orders. Both combined arms passed the original two clean 320-decision passes with shared digest `064e92b8…`, maximum score error 0.000284 nats, shared route digest `8b2e2481…`, exact dispatch and HTTP checks, and mixed-length overlap. Warm 4K boundary medians (min–max over forward/reverse launches): TTFT improved from 47.532 s (47.499–47.565) to 38.773 s (38.700–38.845), prompt rate from 86.01 to 105.44 tok/s, and elapsed time from 48.162 s to 39.411 s; decode rate moved from 11.109 to 10.971 tok/s. Peak allocated memory was 58,238,894,592 bytes for both combined arms (58,154,992,128 bytes for the eager reference), with no memory pressure. The reverse reload removed the single-row override and then both tile flags on fresh engines and verified restored dispatch and answers.

This isolates the fixed-layout effect from the adaptive change in #6 and qualifies the opt-in fixed layout on the full 4K workload. Both tile flags remain at their default zero; no serving profile is enabled.
