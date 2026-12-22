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
