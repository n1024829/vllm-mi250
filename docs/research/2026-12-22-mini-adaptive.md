# M1.4 · Mini grouped projections on a shared tiled bank

The experimental grouped reader consumes the [audited layout](2026-12-17-expert-feedback.md) with 32 columns per tile. NVFP4 uses K steps of 128 and MXFP8 uses 64. Codes precede scales in each tile. A 16-column program reads either half. LOADER=3 is reserved for the explicit probe. The existing model loader, DSpark and serving profile remain unchanged. Eight-column execution is excluded until a suitable MFMA mapping is demonstrated.

## CPU evidence on 22 December 2026

Python 3.12, CPU PyTorch 2.16.0 and Triton 3.8.0. Ruff, wheel build, 739 cpu and 465 draft_cpu tests passed. The [fixture](../../tests/draft_cpu/test_mini_adaptive.py) checks every column of both 2304-output matrices, exact byte recovery, size and execution width changes. The threshold helper takes logical token positions before top-eight routing. Its 16-position example is a test input only.

~~~sh
TRITON_INTERPRET=1 python -m tests.helpers.mini_adaptive
~~~

The [interpreter check](../../tests/helpers/mini_adaptive.py) uses full K, two adjacent tiles, a nonzero expert, reversed slots, padding, a guard row and independent impulse outputs. Both formats matched at widths 32, 16 and 32 on the same allocation. Triton 3.8's CPU dot multiplies raw BF16 words as integers. The helper locally expands those operands to FP32 for NumPy dot. The probe exercises indexing and decoding, without validating device MFMA rounding.

R1.8 compiled 48 gfx90a variants with MFMA. All 24 aligned variants and 18 generic variants were spill-free. With generic pointers and three waves per EU, NVFP4 W13 spilled scalar registers and W2 spilled vector registers at both widths and in the control. Inspect actual specializations before drawing performance conclusions.

## Device work remaining

Budget 20 minutes for a first R1.8 component screen on one allocated die. Compare W13 and W2 independently with two seeded parity passes and control restoration before timing. Check 8 and 16 DSpark target positions, small tails and prefill including 768. Require finite bitwise matches and lower medians in both orders before advancing. Stop the probe and discard tiled buffers to roll back. No worker retains them.

Before serving, integrate a streaming loader and per-request selection only after the component result warrants it. Retest fused activation, verifier histories, graph capture, sustained independent conversations, time to first token and memory against the tuned and untuned paths. No pinned runtime or GPU qualification yet.

## Device component screen · 22 December 2026

One gfx90a GCD on AMD Instinct MI250X / MI250 (`electra018`), Slurm job `11857`, 104 CUs, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, Triton 3.8.0. The SIF was built from commit `ff86773` (`vllm-cdna2-0.2.0.sif` SHA-256 `604b37c7cb0fd44d16f95473039ce7e5ad1b893af4dd8cd036637619d2876e0b`; installed wheel SHA-256 `3d636a8db0f1e87dd47c4865a51187e8de4e11340c63f700e4f8a863bd61c627`). The published R1.8 driver from `0479c50` was exported unmodified into a clean `ff86773` checkout (`scripts/expert_screen.py` SHA-256 `d4fb27de005160c5a075d96d278c06c432c3136e89a24546a84c17a2c5e4f52a`). Compile and bench evidence remains outside Git under `runs/pr39/` (`compile.jsonl`, `bench-11857.jsonl`).

Offline compilation emitted all 48 gfx90a code objects: 42 were spill-free and six generic (unaligned) NVFP4 variants (both parts, both widths and both controls) spilled, matching the branch's CPU report. All 24 aligned variants were spill-free.

The full matrix (`python -m scripts.expert_screen mini --mode bench`) ran both seeded weight/route fixtures, parity and control rollback before and after every measurement, five interleaved trials per launch order AB/BA, all 14 row counts (1 through 4096, including the 8/16 DSpark widths and 768 prefill), and widths 16 and 32 for both formats and W13/W2. All 112 comparisons matched BF16 words exactly and restored the control; no mismatch, incomplete write or rollback failure occurred. Speedups below are control / candidate medians (values above 1 mean the candidate is faster); raw medians and ranges are in `runs/pr39/bench-11857.jsonl`.

**mxfp8 w13**

| Rows | Width 16 AB / BA speedup | Width 32 AB / BA speedup |
|---:|---:|---:|
| 1 | 0.65x / 0.66x | 1.01x / 1.03x |
| 8 | 0.59x / 0.58x | 1.05x / 1.06x |
| 16 | 0.57x / 0.57x | 1.05x / 1.06x |
| 17 | 0.57x / 0.57x | 1.06x / 1.06x |
| 512 | 0.53x / 0.52x | 1.01x / 1.01x |
| 768 | 0.52x / 0.52x | 1.01x / 1.01x |
| 4096 | 0.64x / 0.63x | 1.27x / 1.26x |

**mxfp8 w2**

| Rows | Width 16 AB / BA speedup | Width 32 AB / BA speedup |
|---:|---:|---:|
| 1 | 0.73x / 0.71x | 1.01x / 1.02x |
| 8 | 0.60x / 0.60x | 1.02x / 1.02x |
| 16 | 0.57x / 0.57x | 1.01x / 1.02x |
| 17 | 0.57x / 0.57x | 1.03x / 1.03x |
| 512 | 0.56x / 0.56x | 1.07x / 1.07x |
| 768 | 0.55x / 0.55x | 1.08x / 1.08x |
| 4096 | 0.57x / 0.57x | 1.11x / 1.11x |

**nvfp4 w13**

| Rows | Width 16 AB / BA speedup | Width 32 AB / BA speedup |
|---:|---:|---:|
| 1 | 0.64x / 0.65x | 1.01x / 1.01x |
| 8 | 0.55x / 0.56x | 1.02x / 1.01x |
| 16 | 0.54x / 0.54x | 1.01x / 1.02x |
| 17 | 0.54x / 0.54x | 1.01x / 1.01x |
| 512 | 0.51x / 0.52x | 1.00x / 1.00x |
| 768 | 0.51x / 0.51x | 1.00x / 1.01x |
| 4096 | 0.50x / 0.51x | 1.01x / 1.00x |

**nvfp4 w2**

| Rows | Width 16 AB / BA speedup | Width 32 AB / BA speedup |
|---:|---:|---:|
| 1 | 0.75x / 0.74x | 1.01x / 1.00x |
| 8 | 0.57x / 0.58x | 1.01x / 1.01x |
| 16 | 0.56x / 0.56x | 1.01x / 1.01x |
| 17 | 0.56x / 0.56x | 1.00x / 1.00x |
| 512 | 0.53x / 0.53x | 1.00x / 1.01x |
| 768 | 0.52x / 0.52x | 1.00x / 1.01x |
| 4096 | 0.51x / 0.52x | 1.00x / 1.01x |

Width 16 was slower than the row-major control in both orders on every row and format (0.50–0.75x), including 8/16 rows and every prefill row. Width 32 matched parity and was neutral to modestly faster: W13 MXFP8 improved from about 1.01x at 1 row to 1.26x at 4096 rows, and the other cases stayed near 1.00–1.05x (small one-order ties occurred at a few rows). The intended M1.4 probe therefore does not show a robust short-row win: keep the Mini serving loader and DSpark paths unchanged and do not integrate a tiled Mini reader on this evidence.
