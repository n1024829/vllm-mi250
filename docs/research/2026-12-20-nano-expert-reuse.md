# M2.12 · Nano ordered experts · 20 December 2026

CPU study from `23d00c9`. The [ordered TP1 candidate](../../src/vllm_cdna2/models/mistral5_nano/candidate.py) reads these independent switches once at construction. Both experiments default off. No production profile changes.

- `VLLM_CDNA2_NANO_EXPERT_TILE=8` or `32` selects outputs per wave for a single row. Default 16. This includes rows already serialised by the caller. Incomplete 32-wide tiles fall back to 16. The existing multiple-of-16 contract remains.
- `VLLM_CDNA2_NANO_EXPERT_REUSE=1` enables one stable device sort of the flattened top ten for 17–512 rows. Both W1 and W2 use the same int32 owners and int64 original slots. Default 0. Smaller calls skip sorting. No host readback, data-dependent allocation size or retained route map.
- Inspect `bank.ordered.expert_dispatch` after eager work or capture. Keys `tile8`, `tile16`, `tile32` and `pairs` count Python projection launches. `sort` counts grouping calls. One enabled prefill block gave one sort and two paired launches in the interpreter. Graph replay bypasses Python counters.

## Arithmetic and alternatives

On a 16 × 768 BF16 input, 16 outputs and one expert, the [common GEMV](../../src/vllm_cdna2/models/mistral5/mistral5_ops.py) with BK 32 differed from the ordered kernel on 35/256 interpreter stores (seed 12). A row of unit weights for the first eight columns and zero elsewhere, with inputs `[2**25, 1, -2**25, 0, 1, 0, 0, 0]`, gave 1 against ordered 0. Common grouped prefill uses a dot product with no four-sum contract. The pinned interpreter also produced implausible BF16 dot results, so it cannot quantify the device gap.

Reuse the [common packed reader](../../src/vllm_cdna2/kernels/common/mxfp4/weights.py) and the [ordered arithmetic](../../src/vllm_cdna2/models/mistral5_nano/ordered_mx.py). For each group of 32 columns, add eight consecutive four-element vectors in FP32. Finish left to right and cast once. Each even/odd pair of sorted slots checks for equal owners. If equal, one wave reads and decodes the weights once for two independent accumulators and the other wave exits. Otherwise both waves compute their own result. Fixed pairs can miss a match across a pair boundary. Stores go directly to the original slots before activation and before the ten gains are applied in order. W1 divides the slot index by ten, W2 uses it directly.

The [interpreter fixtures](../../tests/helpers/nano_experts.py) check raw decoded BF16 words, FP32 partials, repeated, skewed, disjoint and duplicate IDs, zero gains, original positions, fallback tiles and a whole two-projection block. The [routing tests](../../tests/draft_cpu/test_nano_experts.py) cover updated IDs and 504/512 rows. Full-size prefills here exercise grouping only. The pinned interpreter truncates BF16 stores. It also promotes the subnormal magnitudes 0.25, 0.5 and 0.75 times the smallest normal to 0, 0 and 0.5 times that normal. Model this only in the interpreter check. Device acceptance requires the original CPU oracle including subnormals and round-to-nearest-even stores.

## Work per routed layer

[Reproduce the table](2026-12-20-nano-expert-traffic.py) in the pinned image with the wheel installed. Synthetic routes only. Each of W1 and W2 reads 4096 × 768 weights at 17 bytes per 32 columns, or 3.1875 MiB together per slot. Each match saves one such read. CPU sort times include dispatch, allocation and counter update, seven batches of 100 calls with two CPU threads. Timings vary with host load.

| Routes | Rows | Pairs | Baseline MiB | Paired MiB | CPU sort µs median (range) |
|---|---:|---:|---:|---:|---:|
| Same ten | 512 | 2,560 | 16,320 | 8,160 | 55.05 (54.15–58.54) |
| Same ten | 17 | 80 | 541.88 | 286.88 | 9.20 (8.81–11.15) |
| Disjoint | 17 | 0 | 541.88 | 541.88 | 8.81 (8.02–10.79) |
| One common expert | 17 | 8 | 541.88 | 516.38 | 8.58 (8.57–8.96) |
| Shuffled | 512 | 2,307 | 16,320 | 8,966.44 | 163.76 (159.64–175.10) |
| Shuffled tail | 504 | 2,279 | 16,065 | 8,800.69 | 172.83 (166.05–212.33) |

For 512 rows, sorting reads 20 KiB of IDs and produces 60 KiB of owners and indices, excluding internal workspace. Each 16-output wave reads two owners, and each live slot incurs one index read per tile. Across both grids that is 4,864 logical metadata bytes per slot versus 1,216 for direct IDs. Grouping leaves activation reads and output writes unchanged. There are still two projection launches, two preparations and one combine, plus one framework sort with unknown device kernel count. No scatter launch.

## Offline gfx90a compilation

[Compile checks](../../tests/runtime_cpu/test_nano_experts.py) use one wave64, one stage and FP fusion disabled. Assembly metadata for the unhinted pointer signatures reported zero private scratch and zero LDS in all eight builds. Each grid launches ten slots per row times the number of output tiles, including early exits. Decode reads 31.875 MiB of logical weights plus scales at every tile width.

| Outputs per wave | W1 VGPR / SGPR | W2 VGPR / SGPR | W1 + W2 programs per row | BF16 input reads per slot |
|---|---:|---:|---:|---:|
| 8 | 36 / 22 | 36 / 22 | 6,080 | 1,536 KiB |
| 16 control | 62 / 29 | 52 / 28 | 3,040 | 768 KiB |
| 32 | 72 / 26 | 71 / 38 | 1,520 | 384 KiB |
| 16 paired prefill | 65 / 51 | 83 / 35 | 3,040 | 768 KiB |

For the 16-output fallback, the offline instruction and operand sequences matched the separately compiled `23d00c9` kernel exactly after excluding assembler directives, labels and comments (302 instructions W1, 301 W2). Logical bytes exclude caches, transaction granularity and compiler replication. Register pressure, locality after sorting, graph capture and actual traffic remain unmeasured on hardware. No throughput conclusion.

The pinned offline image passed 588 CPU, 431 draft CPU and 246 runtime CPU tests, including wheel checks and bare imports before pytest. Ruff 0.14.10, formatting, source distribution, wheel build and local vLLM 0.35.0 source and API checks passed. Live registry and metadata checks remain for CI.

## Decision and rollback

Keep both switches off. Estimate 12 GPU minutes for the two decode widths and 15 for prefill on one gfx90a die. The [GPU access policy](../../CONTRIBUTING.md#gpu-access) allows project GPU jobs on the AMD Slurm cluster without per-run approval; other clusters still need approval. First require two clean passes with exact routes, gains, partials, BF16 slots, combined output and greedy IDs, including changed IDs on graph replay, plus the existing 0.10 nat score bound. Reject any mismatch. Only then time matched inputs with fresh off → on and on → off launches. Record each order's median and range separately, including sort cost, disjoint routes and 504-row tails. Require a lower median in both orders for the intended workload and check end-to-end regressions before considering promotion. Unset both switches, restart with clean caches and graphs, verify tile16-only dispatch and replay known outputs to roll back.

## Rebase onto merged Nano layouts · 23 December 2026

The branch was ported from `23d00c9` across merged M2.22/Petit storage, M2.24 adaptive widths and later main changes (`a6161d9`). All behavior remains opt-in and defaults are unchanged.

- The sorted-owner reuse path now reads both the original row-major bank and the Petit tiled bank. `_expert_pairs` accepts the same tile width and `TILED`/`STORAGE` storage controls as `_expert_four`; row-major prefill uses width 16, while tiled pairing uses the W1/W2 storage width. Pair output remains in the original route slots, with the same four ordered FP32 partial sums and BF16 cast.
- `VLLM_CDNA2_NANO_EXPERT_REUSE=1` works with row-major or Petit storage. `VLLM_CDNA2_NANO_EXPERT_TILE` still selects the single-row width on the row-major bank; it fails closed when combined with non-default Petit or single-row widths, which have their own M2.22/M2.24 switches.
- `Ordered.expert_dispatch` records `tile8`/`tile16`/`tile32`/`pairs` and `sort`. Petit layout dispatch remains in `Ordered.petit_dispatch` as `("w1"/"w2", width)`. Default dispatch and tensor layout are unchanged when both M2.12 switches are unset.

### Local CPU and compilation evidence

Local environment: Python 3.14.4, CPU PyTorch 2.16.0+cpu, Triton 3.9.0, NumPy 2.5.5, Transformers 5.25.1. vLLM is not installed in this checkout, so the pinned `runtime_cpu` environment is still required for the complete tier; the focused interpreter/compiler tests ran with `--noconftest`.

| Check | Result |
|---|---|
| `pytest --tier cpu` | 800 passed |
| `pytest --tier draft_cpu` | 493 passed (existing read-only-buffer warning) |
| Focused `runtime_cpu` | 34 passed across `test_nano_experts.py` (16) and `test_nano_petit.py` (18) with `--noconftest` |
| Interpreter clean-run checks | Row-major and Petit pairs, all 16 E2M1 codes, both zero signs, repeated/skewed/disjoint routes, zero gains and changed/restored routes passed; tiled pair block matched row-major bit for bit (`sort` 1, `pairs` 2) |
| Offline gfx90a compilation | 28 wave64 code objects (two shapes × seven four/pair width/layout cases × generic/aligned pointers) all `hsaco`, zero vector/scalar spills, zero private scratch and zero LDS; VGPR 36–83, SGPR 22–56 |
| Wheel, Ruff, hygiene, whitespace | Wheel built; `ruff check` and format passed; repository hygiene and whitespace checks passed |

The pinned interpreter truncates BF16 stores and promotes the three synthetic subnormal magnitudes described above; those adaptations are limited to interpreter checks. Device acceptance still requires the original CPU oracle and round-to-nearest-even stores.

### Ready for GPU validation · not yet run

The branch is ready for a component parity and timing screen after a pinned-runtime CPU repeat. **Estimated budget: 30 GPU minutes on one gfx90a GCD** (about 12 minutes for the two decode widths, 15 for prefill and 3 minutes margin), with two fresh passes and both launch orders. Raw logs belong outside Git.

- **Uncertainties:** hardware BF16 rounding, actual sort and index-read cost, locality across sorted weights, register pressure after sorting, graph capture/replay, and sustained memory or throughput remain unmeasured. No default or production profile changes.
- **Success criteria:** two clean passes with exact route/slot preservation, gains, four-way FP32 partials, BF16 outputs and combined block, changed and restored routes, and the CPU oracle including subnormals. Confirm dispatch counters and tile fallback, then measure matched inputs in both launch orders with medians and ranges, including sort cost, disjoint routes and 504-row tails. Require a lower median in both orders for the intended workload and check end-to-end latency/quality before promotion; keep any conflicting or invalid switch combination fail-closed.
- **Rollback:** unset `VLLM_CDNA2_NANO_EXPERT_TILE` and `VLLM_CDNA2_NANO_EXPERT_REUSE`, restore any previous Petit/single settings, restart the engine with clean caches/graphs, reload locked weights if storage changed and verify restored row-major tile16 dispatch and known outputs.
