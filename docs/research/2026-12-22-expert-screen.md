# R1.8 · Matched expert projection measurements

The [runner](../../scripts/expert_screen.py) compares each projection separately. It measures prepared inputs, excluding packing, routing, activation, combination and scheduling. Time a full block and the model separately before selecting any serving policy.

## Reproduce

Run from the repository root. The plan needs only Python. For compile and bench, combine this tooling with the corresponding M2.24 (Nano, based on M2.22) or M1.4 (Mini) branch and build the matching wheel. The runner imports test helpers from the checkout. Use a fresh process for each model.

~~~sh
python -m scripts.expert_screen nano
python -m scripts.expert_screen mini
python -m scripts.expert_screen nano --mode compile
python -m scripts.expert_screen mini --mode compile
~~~

Compilation targets HIP gfx90a wave64. Width zero means the row-major control. Each other width reads the same 32-column bank. Compare generic pointers against 16-byte alignment and inspect both spill counts. Mini also checks for MFMA instructions and compares the one-position launch setting with the standard setting.

## CPU evidence on 22 December 2026

Python 3.12, CPU PyTorch 2.16.0 and Triton 3.8.0, outside the pinned runtime. The standalone branch passed 743 cpu and 462 draft_cpu tests, Ruff checks and wheel build. Paired with the respective model changes, all 16 Nano and 48 Mini variants emitted code objects. All Nano and 42 Mini builds had zero spills. Six generic NVFP4 builds with three waves per EU spilled, including both controls. All aligned builds were clean. Check actual pointer alignment and the compiled specialization on device. Reduced CPU interpreter smoke runs compared 14 candidate launches with their controls. These comparisons test the harness. Use the independent model tests for numerical evidence.

## Device work remaining

Allow an initial 20 minutes per model on one allocated gfx90a die with the pinned image and matching wheel. Record commit, image, wheel hash, device and runtime alongside JSON lines outside Git. Start with these commands inside the allocation, then omit --rows for the full matrix.

~~~sh
python -m scripts.expert_screen nano --mode bench --rows 1 17 512
python -m scripts.expert_screen mini --mode bench --rows 1 8 16 64
~~~

Two seeded weight and route sets must match finite BF16 words and restore the control before timing each workload. The harness intentionally keeps separate control and test allocations for comparison. Only the second fixture is timed. Each order gets five paired samples after parity warm-up, with median and range in milliseconds. Reject a candidate on mismatch, incomplete writes, failed rollback or a regression in either median for its intended shape. Stop the probe to release all buffers. No serving settings change.

Uniform synthetic routing and one timed seed cannot establish sustained speed, memory fit or the best crossover. Repeat finalists on recorded route distributions, graph replay and the full model. The device path has not run in this study.


## Device component screen · 22 December 2026

Two runs on one gfx90a GCD of `electra018` (AMD Instinct MI250X / MI250, 104 CUs, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385, Triton 3.8.0) used the published driver from `0479c50` exported unmodified into clean model checkouts. Raw compile and timing logs remain outside Git under `runs/pr39/` and `runs/pr40/`.

- **Mini pairing (`#39`, commit `ff86773`, Slurm job `11857`, 4m13s).** SIF `604b37c7…`, installed wheel `3d636a8d…`; 48 gfx90a objects compiled with 24/24 aligned variants spill-free and six generic NVFP4 variants spilling. All 112 bench comparisons (14 rows through 4096, including 8/16 DSpark rows and 768 prefill; widths 16 and 32; both formats and W13/W2) passed exact BF16 parity and control rollback over both seeded fixtures and five trials per AB/BA order. Width 16 regressed in both orders on every row (0.50–0.75x). Width 32 was neutral to modestly faster (about 1.01–1.06x; MXFP8 W13 reached 1.26x at 4096 rows), with a few one-order ties. This does not support integrating the tiled Mini reader.
- **Nano pairing (`#40`, commit `5c71099`, Slurm job `11858`, 3m54s).** SIF `6ea02b47…`, installed wheel `a2b5356f…`; all 16 gfx90a objects were spill-free. All 72 bench comparisons (12 rows through 512/504; widths 8, 16 and 32; W1 and W2) passed exact BF16 parity and control rollback over both fixtures and both orders. At one row the intended 32/8 single-row pair improved both orders (W1 width 32: 0.096 ms vs 0.101/0.100 ms control, 1.05x; W2 width 8: 0.142/0.140 ms vs 0.145/0.144 ms, 1.02x). W2 width 32 regressed at one row (0.91–0.93x), and W1 width 8 regressed from 8 rows upward (0.67–0.81x); prefill 504/512 at 32/32 remained faster than the row-major control (W1 1.49x, W2 3.51x at 512 rows).

Both pairings pass the R1.8 compile, parity, rollback and matched-order timing checks. Keep the serving defaults and loaders unchanged pending the separate full-model workload gates.
