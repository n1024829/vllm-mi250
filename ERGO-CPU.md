# Ergo CPU arithmetic and fusion study

The [16 December trained-layer study](ERGO-LAYER.md) extends these checks to two full-width inputs, eight real MXFP4 experts and the complete shared branch of Ergo's first MoE.

## Exact CPU replay on 14 December

The [new Tiny Ergo replay](cdna2/tiny_ergo_exact.py) matches the original eager CPU results at every checked stage. All three MoE layers ran from actual hidden states and checkpoint weights, with no reference intermediates provided to their forward pass. Two fresh runs gave byte-identical reports and row archives. The original MI210 discrepancy remains an open hardware check. See the [separate exact-order Triton diagnostics](ERGO-EXACT.md).

| CPU evaluation | Layer cases | Exact stage comparisons | MLP differences using the earlier arithmetic model | MLP differences with the new arithmetic |
|---|---:|---:|---:|---:|
| Original short, 514-token and nonuniform scale/bias control | 7 | 91/91 | 120 | 0 |
| Held-out 1, 17, 257 and 513-token inputs | 12 | 156/156 | 59 | 0 |

Every case checked 13 arrays, including input, router scores, expert IDs and weights, both routed projections, activation, normalisation, routed sum, shared projections, shared normalisation and final merge. The 247 comparisons covered 20,389,920 values. A second forward through the same model with just the three MoE modules replaced reproduced all 5,767,168 retained logits and all 22 greedy IDs across the six inputs. The standalone nonuniform control has no logits. The original 2 × 10⁻⁶ FP32 logit tolerance remains in place. Maximum observed logit error was zero.

The [order probe](scripts/ergo_order_probe.py) uses 16,002 synthetic arrangements per operation and no model inputs. For each projection it places +2²⁶, −2²⁶ and 1 at different offsets. FP32 rounding retains the unit if the large terms cancel first. For the positive sum of squares it places two ones and 4,096 before squaring. With this CPU's AVX2 PyTorch 2.15.0 dispatch, only one of the three candidate summation orders per operation matched every arrangement.

- The shared projection adds FP32 products at distances 64, 32, 16 and 8, then sums the eight remaining lanes in sequence.
- Routed projections add 32 groups into four independent FP32 accumulators, then sum those accumulators in sequence.
- RMS reshapes the 128 squared values to 4 × 4 × 8, sums each axis serially in that order and divides by 128. A separately rounded FP32 square root and reciprocal preserve the observed rounding. The weighted routed sum uses the gate's slot order. Each projection and normalised branch retains its original BF16 boundary.

The four held-out inputs were generated with CPU seed 934771 after selecting the reduction orders. Their results compare to fresh eager observations. The 59 differences in the third column are predictions under the old fixed-input arithmetic. No GPU ran those inputs. This model is specific to Tiny Ergo and the tested CPU dispatch. Other CPU libraries, full release shapes and device arithmetic require separate checks.

### Reproduce the exact comparison

Use the [Tiny Ergo snapshot and verified CPU reference](TINY-ERGO.md#reproduce), the draft CPU environment and fresh output paths.

```bash
export PYTHONPATH=. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
r=runs/tiny-ergo-recheck
python -m pytest --tier draft_cpu -q tests/tiers/draft_cpu/test_tiny_ergo_exact.py tests/tiers/draft_cpu/test_ergo_parity.py tests/tiers/draft_cpu/test_tiny_ergo.py
python scripts/ergo_order_probe.py "$r/order.json"
python -m cdna2.tiny_ergo_exact staging/tiny-ergo-66d2756 runs/tiny-ergo/verified "$r/verified"
```

Local evidence is under `runs/tiny-ergo-numerics-20261214/`. The `verified/` and `verified-repeat/` directories each contain `report.json` and `rows.npz`. Each archive includes 55 historical and 84 held-out rows, covering row zero of each case and every row with a difference at any of the nine earlier diagnostic stages. These files contain weight slices and remain local.

## Historical discrepancy model

The [earlier diagnostic](cdna2/ergo_parity.py) reproduced **all 63 recorded stage summaries** from the [Tiny Ergo MI210 replay](TINY-ERGO.md#mi210-replay-on-13-december-2026). Across seven cases, 26 stages contained differing values and 120 final MLP values differed from the eager CPU reference. The historical export contains counts and maximum errors, plus comparisons against FP64 dots for differing projection values. It has no GPU coordinates or complete device outputs. A matching summary alone cannot establish the precise arithmetic used on the MI210.

All seven unchanged CPU replays first passed exactly. Each subsequent experiment used the saved input to each routed projection and a separate shared branch. The experiment varied two aspects of FP32 summation before BF16 rounding.

| Routed dot and RMS reduction | Shared dot groups of four | Matched summaries | Differing MLP values |
|---|---|---:|---:|
| Halve the whole row recursively | Serial | 48/63 | 122 |
| Halve the whole row recursively | Adjacent pairs | 50/63 | 122 |
| Reduce each 16-lane row first | Serial | 61/63 | 120 |
| Reduce each 16-lane row first | Adjacent pairs | 63/63 | 120 |

The 128-wide baseline assembly from offline Triton 3.9.0 uses DPP shifts of 8, 4, 2 and 1, then broadcasts at 15 and 31. The CPU calculation follows this order within 64 lanes, then sums the two active waves. The shared calculation adds `(p + q) + (r + s)` to its accumulator for each four products in order. The grouping was chosen after examining the saved differences. Treat it as a hypothesis to test on unseen rows.

- With routed outputs held fixed, changing only the shared up projection reproduced 116 differing values in the third MoE layer of the 514-token input. The model predicts zero-based token indices 347 and 450. The largest final MLP difference was 0.03125.
- Holding both projections fixed and changing only routed RMS reduction produced one final difference at layer 1, token 294, channel 118. Expert 71's sum of squares moved from 0.0140060931444 to 0.0140060940757. The FP64 sum was 0.0140060941249. The final absolute difference was 0.001953125. Serialising just the route gain accumulation changed zero final values.
- The short, long and nonuniform control cases cover both shared and routed contributions. These tests use random Tiny Ergo weights. They cannot establish full-model accuracy.

## Fused candidates

[Experimental kernels](cdna2/ergo_fusion.py) stay outside all serving and model registration paths. The MXFP4 kernel loads both nibbles per byte, reuses an input tile across eight output rows and rounds to BF16 before squaring the positive up projection. The shared BF16 kernel uses the adjacent pairs above, with a separate switch for the fused activation. Both merge variants iterate through eight slots, apply individual RMS scales, round the routed sum to BF16 and add the independently normalised shared branch. One imposes the explicit 128-lane tree and the other allows Triton to reduce directly.

The [CPU interpreter](scripts/ergo_fusion_interpret.py) ran the sequential kernels on 13 Tiny Ergo rows from all seven cases, covering every predicted final mismatch and one control row per case. All **46,592** comparisons against the reduction model agreed, retaining the 120 differences from the original reference. The two merge variants agreed in the interpreter. Its BF16 widening and round-to-nearest-even casts use the existing [interpreter adapter](scripts/fusion_interpret.py).

The synthetic 8,192/4,096 case passed **33,408** comparisons against independent NumPy calculations. It uses eight compact experts, eight output columns per routed projection, 128 shared columns and all 8,192 output columns in both merge variants. Reversing route gains changed 16,308 outputs. Dense dyadic dots permit an exact comparison at the chosen sizes. General full-width reduction accuracy and routing across all 256 experts remain open.

The [offline compiler](scripts/ergo_fusion_compile.py) generated 22 gfx90a wave64 objects across both geometries. Selected 8,192-wide compiler statistics follow. The target was never launched.

| Operation | VGPR count | AGPR count | SGPR count | Executable bytes |
|---|---:|---:|---:|---:|
| Existing static merge | 275 | 19 | 62 | 31,296 |
| Rolled merge with explicit order | 280 | 24 | 88 | 12,736 |
| Rolled merge with native reduction | 168 | 0 | 89 | 10,304 |
| Existing MXFP4 up and squared ReLU | 26 | 0 | 35 | 2,304 |
| Eight-row MXFP4 up and squared ReLU | 92 | 0 | 34 | 3,648 |

No object reported SGPR or VGPR spills. The eight-row projection increases register and shared-memory demand. The native rolled merge is the stronger first hardware comparison on static resource use. A future device check should capture the first divergent coordinates at each branch, compare both merge variants on identical saved operands and exercise fresh inputs before collecting timings. Keep the exactness gate unchanged.

## Reproduction

Run from the checkout root with the project draft CPU dependencies and the [verified Tiny Ergo files](TINY-ERGO.md#reproduce). Use fresh output paths. The optional `--drift` file is pinned to the original local evidence. Omit the flag and path on a fresh checkout without that receipt. The report then leaves historical matches unavailable.

```bash
export PYTHONPATH=. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
r=runs/ergo-recheck
python -m pytest --tier draft_cpu -q tests/tiers/draft_cpu/test_ergo_parity.py tests/tiers/draft_cpu/test_tiny_ergo.py
python -m cdna2.ergo_parity staging/tiny-ergo-66d2756 runs/tiny-ergo/verified "$r/parity" \
  --drift runs/wiline-mi210-20261213T1415Z-dev/last/drift-verified.json
```

Use Linux or WSL with cached Triton 3.9.0 and NumPy for the remaining commands, preserving the same checkout, output root and environment.

```bash
export TRITON_CACHE_DIR="$PWD/$r/triton-cache"
uv run --offline --no-project --with triton==3.9.0 --with numpy python scripts/ergo_fusion_compile.py "$r/gfx90a"
TRITON_INTERPRET=1 uv run --offline --no-project --with triton==3.9.0 --with numpy python scripts/ergo_fusion_interpret.py "$r/parity" "$r/interpreter.json"
```

Local evidence is under `runs/ergo-cpu-20261214/`. Two fresh CPU processes produced byte-identical copies of `verified/report.json` and `verified/rows.npz` in `verified-repeat/`. Keep the row archives containing weight slices local. The interpreter receipt is `interpreter.json`. A fresh compiler cache reproduced the same manifest and all 22 executable hashes in `gfx90a/manifest.json` and `build2/manifest.json`.
