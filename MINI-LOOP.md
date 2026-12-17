# Mini loop controller down projection on MI210

16 December 2026 · CPU study against `3b3cbe8` · gfx90a, BF16, TP1

**Device follow-up on 16–17 December.** The [16-case study](MI210-RESULTS-1216.md#component-results-and-regressions) confirmed exact BF16, changed and restored graphs, guards and dispatch. `ahead128` reached 2.436× against deployed control and 1.826× against the tuned reference. Application decode improved 3.40% at C1 and 2.88% at C2. The interaction with packed experts remains open. Serving defaults remain unchanged.

## Why this projection

On passes two and three through the 12 core layers, [Mini](plugin/cdna2_inkling/loop.py) blends three attention streams together and the MLP stream separately. Each blend normalises a destination and a message, joins them as BF16, projects 4,608 inputs down to 64, then projects back up to 4,608 gain and forget values. That makes **24 three-stream and 24 one-stream down launches per target step**.

The [historical trace reconstruction](runs/hip-review-1216/REPORT.md) attributed 2.018 ms/token on C and 2.019 on E to the down direction. E spent only 0.218 ms/token on the reverse direction. Shapes were inferred from the checked call order. The down share was 6.83% of E's summed kernel time. Halving it would imply about **3.5% more ordinary decode tokens/s** if all other costs stayed fixed. This estimate cannot predict DSpark or application performance.

The [staged launch plan](scripts/mini-mi210-linear.json) already uses one wave and 16 columns at one row. This leaves just four or twelve workgroups for an entire projection. Each processes 72 consecutive 64-wide input fragments. At 2, 8 and 16 rows the deployed control uses four waves and 32 columns. A second control applies the earlier 16-column, one-wave [shortlist](CPU-AUDIT.md#most-bf16-projection-choices-survived-weight-rotation) to those widths. Two rows are an additional ordinary decode control.

## Candidates and checks

The [new kernels](scripts/loop_down_ops.py) use one 16×16 output tile per wave, fixed widths and 32-bit indexing. Short widths copy valid inputs into unused matrix rows and suppress the extra stores. Input columns advance in order through one FP32 accumulator with a final BF16 cast. The weight layout, normalisation and gain/forget projection are unchanged.

| Arm | How it reads the inputs | K iterations | VGPRs at 1 / 2 / 8 / 16 rows | Shared bytes |
|---|---|---:|---|---:|
| Deployed control | Generic [grouped linear](plugin/cdna2_inkling/ops/loop.py) | 72 | 46 / 52 / 52 / 52 | 2,048 / 4,096 / 4,096 / 4,096 |
| `tuned` | Generic kernel, one wave at every width | 72 | 46 / 46 / 46 / 46 | 2,048 |
| `ahead128` | Start loading the next 128 inputs before consuming the current fragment | 36 | 106 / 106 / 122 / 146 | 4,096 |
| `lanes256` | Four adjacent BF16 values per lane, then restore logical row and K axes | 18 | 46 / 34 / 34 / 34 | 0 |
| `pipe128` | Four-value lane mapping with one-fragment lookahead | 36 | 84 / 84 / 84 / 84 | 0 |

The [offline screen](runs/loop-down-1216/c2/summary.json) compiled 80 configurations, yielding 76 distinct executable sections. All used wave64, `v_mfma_f32_16x16x16bf16_1k` and operand K width four. None reported spills or scratch. The two lane variants have no LDS reads or writes in their assembly. They use narrower loads and can fetch duplicate input data for short widths. Timing must settle that trade-off. The 512-wide lookahead arm reached 354 VGPRs at 16 rows. It stays out of the device screen.

The [interpreter replay](runs/loop-down-1216/i1/summary.json) checked every down weight in layers 6–17, all 64 outputs, both stream counts and 1/2/8/16 rows. Each width used the prefix of the same seeded, normalised 16-row fixture. A full checkpoint hash check preceded the reads. All **411,648 BF16 word comparisons** passed, including controls and 82,944 per candidate. Output guards and another 256 cancellation comparisons passed. The CPU interpreter uses serial FP32 accumulation and round-to-nearest-even BF16. It does not simulate the hardware matrix reduction.

**Exclude independent split-K partial sums.** The [negative control](runs/loop-down-1216/order/summary.json) split each 4,608-element dot into two, four or eight equal runs. Against the single accumulator, 17, 19 and 21 of 49,152 BF16 results changed respectively. Eight splits changed one first-row result. These are synthetic inputs with real weights. They show sensitivity to reordering without establishing a model accuracy effect.

## Queued device comparison

**Run once at job 27.** Use the [sealed grouped decode archive and commands](prompts/mi210-prefetch.md#sealed-package). The [seven-hour plan](runs/mi210-seven-1216/final/seven.json) checks for a prepared repair here before optional diagnostics. The [original standalone archive](runs/loop-down-1216/loop-down.tar.gz) and [earlier rehearsal](runs/loop-down-1216/verify2/rehearsal.json) are historical evidence. Do not launch them in addition to the queued test.

Allow **five minutes** for this job, with 2–8 minutes modelled and a ten-minute timeout. Reserve the full timeout and 90-second margin before starting. The [session estimate](MI210-PLAN-1216.md#timing-and-alternatives) includes staging, fresh admission and export. One isolated process handles all widths and both weight conditions without starting a model server. The supervisor hashes the full snapshot at admission. The [packaged reader](scripts/loop_down_cpu.py) checks metadata and verifies all 28,311,552 consumed bytes against the digest from the full-hash CPU study. The [offline check](runs/mi210-loop-1216/weight-check.json) verified the same bank and rejected a wrong digest.

The [driver](scripts/loop_down_device.py) writes `$run/decode/loop-down/device/controller/summary.json` privately. Require `complete=true` and 16 cases. Each graph makes 12 calls using one reused weight or all 12 successive layers. This measures a real layer cycle, with no assumption of cold caches. Before timing each case, require matching eager bits, agreement with the 16-row control, guard integrity, distinct compiled kernels and correct replay after changing inputs, changing weights and restoring both. The driver records 20 alternating samples per arm on one stream, then waits once per case. This reduces timing waits from 1,520 to 16. The [receipt check](scripts/mi210/decode_jobs.py) recomputes ratios and medians from the raw events before export. Read `measurements.loop-down.comparisons` in the queue report. Times are microseconds per launch. A ratio above one favours the compared arm over the named control.

Review medians and both launch orders separately by width and stream count. Compare with the stronger control under both weight conditions. To rank complete target steps, sum the one- and three-stream median times and multiply by 24. Any contender still needs an isolated build, proof of actual graph dispatch, unmodified fallback for other shapes, eager and graph correctness, and untraced paired applications before adoption.

## Repeat on CPU

Use the project root, an offline build environment, the locked Mini snapshot and fresh destinations. The first two commands use the controller and NumPy environments respectively. The compiler and interpreter commands use the cached Linux Triton 3.9.0 and NumPy 2.4.6 environment.

```bash
set -euo pipefail
export PYTHONPATH=.:scripts UV_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
r=runs/loop-repeat
python -B -m cdna2.stage --offline --profile mini-parity --output "$r/control"
py=(uv run --offline --no-project --python 3.11 --with triton==3.9.0 --with numpy==2.4.6 python -B)
export TRITON_CACHE_DIR="$PWD/$r/cache" TRITON_HOME="$PWD/$r/home"
"${py[@]}" -m scripts.loop_down_cpu staging/mini-fcd43a4 "$r/order"
TRITON_INTERPRET=0 "${py[@]}" scripts/loop_down_compile.py "$r/control/site" "$r/compiled"
TRITON_INTERPRET=1 "${py[@]}" scripts/loop_down_interpret.py "$r/control/site" "$r/replay" staging/mini-fcd43a4
```

The original offline builds read the locked grouped kernel from the prior Mini decode study. Its source matched the freshly staged parity kernel byte for byte. The [CPU tier](runs/loop-down-1216/cpu1.log) passed 1,258 tests and three subtests. The [draft CPU tier](runs/loop-down-1216/draft1.log) passed 265 tests with the existing PyTorch read-only buffer warning. Ruff passed on the new files. Two builds of the [local package](runs/loop-down-1216/package.py) produced the same archive hash. Links under `runs/` point to local evidence excluded from Git.
