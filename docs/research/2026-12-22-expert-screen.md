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
