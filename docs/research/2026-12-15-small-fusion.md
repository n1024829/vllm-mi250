# Inkling 2 Small TP8 expert fusion

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

This CPU experiment generates a standalone [candidate module](cdna2/small_fusion.py). The serving plugin and stock launch commands stay unchanged. The candidate covers both native expert formats, 4,608 hidden channels, 2,304 intermediate channels and eight ranks owning 48 experts each.

## What changes

- `small_down` takes stock W13 output, global expert IDs, route gains and the matching local aligner result. Each rank skips remote and padded rows before reading the interleaved gate/up pairs. The two 65,536-entry FP32 tables occupy 512 KiB together. Build them once on the same device as the unfused control.
- The activation applies sigmoid to the original gate, caps the gate and up factors, applies the routing weight and rounds to BF16. The kernel then executes the locked stock W2 quantisation body. NVFP4 keeps the FP64 reciprocal chain, adjacent-pair error reduction and row maximum. MXFP8 uses groups of 32. The stock grouped W2 projection still consumes the original slot numbers. Initialising remote operands and outputs to zero costs memory traffic.
- `small_combine` is a separate candidate. It adds the eight local contributions in four FP32 pairs, rounds once to BF16 and zeros padded tokens. The caller retains the TP all-reduce. The summation order comes from the Mini experiment. Confirm the actual Small reduction order on hardware before relying on it.

## Offline findings on 14 December 2026

The [CPU fixture generator](scripts/small_fusion_cpu.py) compared stable top-eight selection and gains against scalar routing, checked all possible BF16 table inputs and compared the PyTorch quantiser against NumPy and sampled scalar calculations. The 65-token case covered all 384 experts. Other cases exercised empty ranks, ties, reversed visits to the same experts, uneven traffic and poisoned padding.

The [Triton interpreter](scripts/small_fusion_triton.py) matched all 96 combinations of six token counts (1, 8, 15, 16, 17, 65), two formats and eight simulated ranks. It compared the prepared operands, NVFP4 maxima, signed one-hot projections and per-rank BF16 outputs exactly. Remote W13 slots contained NaNs to expose accidental reads. The eight-token case also ran the actual stock packed W2 kernel for the first 32 output channels with full local-bank strides. Changing the gain order or shard start caused a detectable mismatch for both formats.

The CPU interpreter uses explicit BF16 round-to-nearest-even conversions and a signed unit dot-product adapter. The tests use synthetic W13 output and a synthetic local alignment. They cannot determine native matrix-instruction accumulation behaviour, launch latency, collective correctness or model accuracy. No checkpoint or device is needed for this experiment.

### Offline gfx90a compilation

Triton 3.9.0 produced 18 wave64 ELF objects including the unfused quantisers, grouped projections, activation, local sum and 12 fused preparation variants. These are compiler statistics for the fused preparation only. Each triplet is in **2 / 4 / 8 warp** order.

| Format | Pointer alignment hints | VGPR count | VGPR spill count |
|---|---|---:|---:|
| NVFP4 | None | 512 / 512 / 227 | 291 / 22 / 0 |
| NVFP4 | 16 bytes | 82 / 56 / 42 | 0 / 0 / 0 |
| MXFP8 | None | 103 / 61 / 41 | 0 / 0 / 0 |
| MXFP8 | 16 bytes | 77 / 51 / 32 | 0 / 0 / 0 |

The isolated wrapper uses eight warps for NVFP4 to avoid spills in both compilation cases and four for MXFP8. Runtime specialisation and actual timing remain open. Compare against the stock projection on identical inputs, verify every rank before and after the real collective, and benchmark the local sum separately.

## Reproduce

Use a fresh output directory in the repository root. The first two commands need the draft CPU extras. The compiler and interpreter need cached Linux Triton 3.9.0 and NumPy. For Windows plus WSL use a shared checkout. The local run used `staging/dflash-cpu/Scripts/python.exe` for CPU PyTorch 2.15.0 and Ubuntu WSL for Triton.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
r=runs/small-fusion-cpu-recheck
python -m pytest --tier draft_cpu -q tests/tiers/draft_cpu/test_small_fusion.py
python scripts/small_fusion_cpu.py "$r/reference"
export TRITON_CACHE_DIR="$PWD/$r/triton-cache"
TRITON_INTERPRET=0 uv run --offline --no-project --with triton==3.9.0 --with numpy python scripts/small_fusion_triton.py compile "$r/reference" "$r/gfx90a"
TRITON_INTERPRET=1 uv run --offline --no-project --with triton==3.9.0 --with numpy python scripts/small_fusion_triton.py interpret "$r/reference" "$r/interpret"
```

The local evidence under `runs/small-fusion-cpu-20261214` is `reference/oracle.json`, `gfx90a/summary.json` and `interpret/summary.json`. The generated Python source, fixtures, compiler intermediates and reports stay outside Git.
