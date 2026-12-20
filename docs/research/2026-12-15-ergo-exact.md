# Tiny Ergo Triton replay with explicit FP32 arithmetic

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

## Scope

The [new kernels](cdna2/ergo_exact_ops.py) reproduce the arithmetic of the pinned eager CPU environment at Tiny Ergo width 128. They are independent of the earlier [GPU arithmetic hypothesis](ERGO-CPU.md) and leave serving code untouched. The reference is the original eager output, including the nonuniform control. The 13 December MI210 run remains a failed hardware result.

The [CPU study](cdna2/tiny_ergo_exact.py) exports each case's row zero and every row where the prior arithmetic model disagreed with eager at any of nine stages. The [interpreter](scripts/ergo_exact_interpret.py) loads hidden states, routes, gains, scales and real packed weight slices from that export. It calculates both branches, then merges them. The new candidate receives no reference activations beyond the original input. It uses fixed eager activation only for the prior candidate's down projection, following the historical isolation test.

The ten comparisons per exported row cover routed up, fused up and squared ReLU, down, expert normalisation, weighted routed sum, shared up, fused shared up and squared ReLU, shared down, shared normalisation and the final MLP. The shared activation check uses the positive part of the recorded BF16 shared projection squared and rounded to BF16. The interpreter uses the existing [BF16 conversion adapter](scripts/fusion_interpret.py) for widening and round-to-nearest-even casts.

## Results on 14 December 2026

| Scope | Cases | Exported rows | Prior final MLP differences | New BF16 words compared | New differing words |
|---|---:|---:|---:|---:|---:|
| Original short, window and control | 7 | 55 | 120 | 267,520 | 0 |
| Held-out inputs of lengths 1, 17, 257 and 513 | 12 | 84 | 59 | 408,576 | 0 |

The same interpreter ran both candidates on the same exported rows. Reversing the gain slots in the new merge changed **16,460** final outputs. All old differences in this table are differences produced on CPU by the previous arithmetic model. Historical device exports contain aggregate comparisons only. The holdouts have never run on the device.

## Arithmetic

- For each 128-term routed projection, accumulate four interleaved FP32 lanes in index order. Then sum lanes 0–3 in order. Retain the BF16 boundary before squared ReLU.
- For the shared projections, add halves at distances 64, 32, 16 and 8, then accumulate the remaining eight lanes in order.
- For each RMS operation, reshape the 128 squares to 4 × 4 × 8. Sum each axis in order with serial additions. Normalise each branch before applying gains. The caller supplies the eager route order.
- Compute the square root in FP64, round to FP32, take the reciprocal in FP64 and round again to FP32. The [root test](scripts/ergo_exact_roots.py) checked all 14,454 saved mean-square inputs plus 128,000 seeded positive values. The Triton interpreter matched all 142,454 FP32 results from `torch.rsqrt`. Using one final FP32 rounding after a double-precision reciprocal square root changed 3,795 saved and 34,467 seeded results.

## Offline compiler

The [compiler](scripts/ergo_exact_compile.py) produced 16 gfx90a wave64 code objects using Triton 3.9.0. It disables FP contraction, checks the BF16 boundary and checks the root and division operations in the generated IR and assembly. A second compile with a fresh cache produced a byte-identical manifest and all 16 matching ELF files. The interpreter used 64 routed output rows per tile and 32 shared rows. The routed footprints below include up, fused up and down.

| Routed rows per tile | Shared memory | VGPRs | SGPR spills |
|---|---:|---:|---:|
| 16 | 8 KiB | 66 | 0 |
| 32 | 16 KiB | 67 | 0 |
| 64 | 32 KiB | 68 | 0 |
| 128 | 64 KiB | 111 | 98–99 |

The 128-row variant is excluded from the final interpreter replay. Hardware must still check native instruction rounding, each intermediate tensor and the final result before any performance comparison. This experiment makes no accuracy or performance claim about full-size Ergo. Its reduction orders depend on the CPU implementation and matrix geometry.

## Reproduction

From the checkout root, use the project's draft CPU dependencies for the first two commands. The saved Tiny Ergo reference comes from [TINY-ERGO.md](TINY-ERGO.md#reproduce). Linux or WSL needs cached Triton 3.9.0 and NumPy for the last two commands. Keep all weight extracts and generated artifacts local and use fresh output paths.

```bash
export PYTHONPATH=. HF_HUB_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
r=runs/ergo-exact-recheck
python -m cdna2.tiny_ergo_exact staging/tiny-ergo-66d2756 runs/tiny-ergo/verified "$r/cpu"
python scripts/ergo_exact_roots.py runs/tiny-ergo/verified "$r/roots"
export TRITON_CACHE_DIR="$PWD/$r/triton-cache"
TRITON_INTERPRET=0 uv run --offline --no-project --with triton==3.9.0 --with numpy python scripts/ergo_exact_compile.py "$r/gfx90a"
TRITON_INTERPRET=1 uv run --offline --no-project --with triton==3.9.0 --with numpy python scripts/ergo_exact_interpret.py "$r/cpu" "$r/roots" "$r/interpreter.json"
```

The local runs used `runs/tiny-ergo-numerics-20261214/verified` for the input directory. Under `runs/ergo-exact-20261214`, see `roots/roots.json`, `gfx90a/manifest.json` and `interpreter.json`.
