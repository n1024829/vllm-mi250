# M2.12 · Nano ordered experts · 20 December 2026

**MI210 component screen complete; defaults remain tile16 and reuse off.** [Runner](../../scripts/nano_expert_qualification.py) · [Slurm job](../../scripts/nano-experts-slurm.sh) · [CPU contracts](../../tests/runtime_cpu/test_nano_experts.py)

CPU study from `23d00c9`; the study figures below are historical pre-rebase measurements except where marked as current port checks. The [ordered TP1 candidate](../../src/vllm_cdna2/models/mistral5_nano/candidate.py) reads these independent switches once at construction. Both experiments default off. No production profile changes.

- `VLLM_CDNA2_NANO_EXPERT_TILE=8` or `32` selects outputs per wave for a single row. Default 16. This includes rows already serialised by the caller. Incomplete 32-wide tiles fall back to 16. The existing multiple-of-16 contract remains.
- `VLLM_CDNA2_NANO_EXPERT_REUSE=1` enables one stable device sort of the flattened top ten for 17–512 rows. Both W1 and W2 use the same int32 owners and int64 original slots. Default 0. Smaller calls skip sorting. No host readback, data-dependent allocation size or retained route map.
- Inspect `bank.ordered.expert_dispatch` after eager work or capture. Keys `tile8`, `tile16`, `tile32` and `pairs` count Python projection launches. `sort` counts grouping calls. One enabled prefill block gave one sort and two paired launches in the interpreter. Graph replay bypasses Python counters.

## Historical pre-rebase MI210 screen

The earlier standalone MI210 screen at `aa19d09` is recorded in [MI210 follow-up results](2026-12-21-mi210-followup-results.md). All five parity and rollback checks and 20 timing records passed, but it did not qualify M2.12: decode tile 8 changed direction across launch orders (off/on ratios 0.964× and 1.020×), and decode tile 32 lost in both orders (0.920× and 0.985×). Paired reuse also lost in both orders on repeated (0.883×/0.888×), skewed (0.963×/0.955×) and disjoint (0.944×/0.941×) routes. That screen retained the tile-16 control. The branch was later rebased across merged M2.22 Petit storage, M2.24 adaptive widths and main (`a6161d9`); the rebased kernels and paths require a fresh GPU run. The `aa19d09` result, the work-per-layer CPU study and the pre-rebase pinned-image figures below are historical only and do not claim a current pass; the compile and pinned-runtime checks were refreshed for the rebased branch as noted below.

## Arithmetic and alternatives

On a 16 × 768 BF16 input, 16 outputs and one expert, the [common GEMV](../../src/vllm_cdna2/models/mistral5/mistral5_ops.py) with BK 32 differed from the ordered kernel on 35/256 interpreter stores (seed 12). A row of unit weights for the first eight columns and zero elsewhere, with inputs `[2**25, 1, -2**25, 0, 1, 0, 0, 0]`, gave 1 against ordered 0. Common grouped prefill uses a dot product with no four-sum contract. The pinned interpreter also produced implausible BF16 dot results, so it cannot quantify the device gap.

Reuse the [common packed reader](../../src/vllm_cdna2/kernels/common/mxfp4/weights.py) and the [ordered arithmetic](../../src/vllm_cdna2/models/mistral5_nano/ordered_mx.py). For each group of 32 columns, add eight consecutive four-element vectors in FP32. Finish left to right and cast once. Each even/odd pair of sorted slots checks for equal owners. If equal, one wave reads and decodes the weights once for two independent accumulators and the other wave exits. Otherwise both waves compute their own result. Fixed pairs can miss a match across a pair boundary. Stores go directly to the original slots before activation and before the ten gains are applied in order. W1 divides the slot index by ten, W2 uses it directly.

The [interpreter fixtures](../../tests/helpers/nano_experts.py) check raw decoded BF16 words, FP32 partials, repeated, skewed, disjoint and duplicate IDs, zero gains, original positions, changed/restored routes, fallback tiles, asymmetric Petit storage and a whole two-projection block. The [routing tests](../../tests/draft_cpu/test_nano_experts.py) cover updated IDs and 504/512 rows. Full-size prefills here exercise grouping only. The pinned interpreter truncates BF16 stores. It also promotes the subnormal magnitudes 0.25, 0.5 and 0.75 times the smallest normal to 0, 0 and 0.5 times that normal. Model this only in the interpreter check. Device acceptance requires the original CPU oracle including subnormals and round-to-nearest-even stores.

## Work per routed layer

[Reproduce the table](2026-12-20-nano-expert-traffic.py) in the pinned image with the wheel installed. Synthetic routes only. Each of W1 and W2 reads 4096 × 768 weights at 17 bytes per 32 columns, or 3.1875 MiB together per slot. Each match saves one such read. CPU sort times include dispatch, allocation and counter update, seven batches of 100 calls with two CPU threads. Timings vary with host load. These CPU-study rows use the 512-expert shuffle fixture; the qualification runner's 504-row tail uses `randperm(170)` per row and has 2,437 matching pairs.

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

[Compile checks](../../tests/runtime_cpu/test_nano_experts.py) use one wave64, one stage and FP fusion disabled. Assembly metadata for the generic and aligned pointer signatures reported zero private scratch, zero LDS and zero vector or scalar spills in all 28 builds: seven projection cases (row-major tiles 8/16/32, paired row-major width 16 and paired tiled widths 8/16/32 with reachable `TILED=True, STORAGE=0`) × both K/N shapes × generic/aligned pointers. Each grid launches ten slots per row times the number of output tiles, including early exits. Decode reads 31.875 MiB of logical weights plus scales at every tile width. The table lists generic-pointer register counts for the seven cases; aligned pointers remain within VGPR 32–76 and SGPR 22–43.

| Outputs per wave / case | W1 VGPR / SGPR | W2 VGPR / SGPR | W1 + W2 programs per row | BF16 input reads per slot |
|---|---:|---:|---:|---:|
| 8 row-major | 36 / 22 | 36 / 22 | 6,080 | 1,536 KiB |
| 16 control | 62 / 29 | 52 / 28 | 3,040 | 768 KiB |
| 32 row-major | 72 / 26 | 71 / 38 | 1,520 | 384 KiB |
| 16 paired prefill | 65 / 51 | 83 / 35 | 3,040 | 768 KiB |
| 8 paired tiled | 42 / 40 | 42 / 31 | 6,080 | 1,536 KiB |
| 16 paired tiled | 50 / 46 | 50 / 38 | 3,040 | 768 KiB |
| 32 paired tiled | 67 / 57 | 67 / 49 | 1,520 | 384 KiB |

For the 16-output fallback on the pre-rebase build, the offline instruction and operand sequences matched the separately compiled `23d00c9` kernel exactly after excluding assembler directives, labels and comments (302 instructions W1, 301 W2). Logical bytes exclude caches, transaction granularity and compiler replication. Register pressure, locality after sorting, graph capture and actual traffic remain unmeasured on hardware. No throughput conclusion.

The pre-rebase pinned offline image (historical) passed 588 CPU, 431 draft CPU and 246 runtime CPU tests, including wheel checks and bare imports before pytest. Ruff 0.14.10, formatting, source distribution, wheel build and local vLLM 0.35.0 source and API checks passed then. Live registry and metadata checks remain for CI.

## Decision and rollback

Keep both switches off. Estimate 12 GPU minutes for the two decode widths and 15 for prefill on one gfx90a die. The [GPU access policy](../../CONTRIBUTING.md#gpu-access) allows project GPU jobs on the AMD Slurm cluster without per-run approval; other clusters still need approval. First require two clean passes with exact routes, gains, partials, BF16 slots, combined output and greedy IDs, including changed IDs on graph replay, plus the existing 0.10 nat score bound. Reject any mismatch. Only then time matched inputs with fresh off → on and on → off launches. Record each order's median and range separately, including sort cost, disjoint routes and 504-row tails. Require a lower median in both orders for the intended workload and check end-to-end regressions before considering promotion. Unset both switches, restart with clean caches and graphs, verify tile16-only dispatch and replay known outputs to roll back.

## Rebase onto merged Nano layouts · 23 December 2026

The branch was ported from `23d00c9` across merged M2.22/Petit storage, M2.24 adaptive widths and later main changes (`a6161d9`). All behavior remains opt-in. Numeric defaults, tensor layout, existing Petit/layout dispatch, kernel selection and profiles are unchanged; the new `expert_dispatch` counter records default tile16 launches as well.

- The sorted-owner reuse path now reads both the original row-major bank and the Petit tiled bank. `_expert_pairs` accepts the same tile width and `TILED`/`STORAGE` storage controls as `_expert_four`; row-major prefill uses width 16, while tiled pairing uses the W1/W2 storage width with `STORAGE=0`. Pair output remains in the original route slots, with the same four ordered FP32 partial sums and BF16 cast.
- `VLLM_CDNA2_NANO_EXPERT_REUSE=1` works with row-major or Petit storage. `VLLM_CDNA2_NANO_EXPERT_TILE` still selects the single-row width on the row-major bank; it fails closed when combined with non-default Petit or single-row widths, which have their own M2.22/M2.24 switches. These M2.12 environment/layout conflicts are validated during `Nano` construction before `Bank.load`/weight streaming; `projector` retains its own fail-closed checks.
- `Ordered.expert_dispatch` is a new counter that records `tile16` in default runs, as well as `tile8`/`tile32`/`pairs` and `sort` for the M2.12 switches. Petit layout dispatch remains in `Ordered.petit_dispatch` as `("w1"/"w2", width)`. When both M2.12 switches are unset, `expert_dispatch` records tile16 while existing `petit_dispatch`, tensor layout, kernel selection and profiles are unchanged.
- Sorted-route validation in `projector` is metadata-only: int32 owners and int64 slots, shapes, device and contiguity, with no host readback or hot-path sync. Sorted-owner, permutation and bounds invariants come from `Ordered.expert_routes` via `torch.sort` by construction.

### Local CPU and compilation evidence

Current checks ran in the pinned Apptainer runtime `vllm-cdna2-0.2.0.sif` on CPU with `VLLM_TARGET_DEVICE=cpu`, `VLLM_CDNA2_ENABLE=0`, `PYTHONPATH=/work/src:/work`, `OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `ATEN_CPU_CAPABILITY=avx2` and `PYTHONDONTWRITEBYTECODE=1`; Ruff 0.14.10 ran on the host.

| Check | Result |
|---|---|
| `pytest --tier cpu` | 800 passed |
| `pytest --tier draft_cpu` | 495 passed (existing read-only-buffer warning) |
| `pytest --tier draft_cpu tests/draft_cpu/test_nano_experts.py` | 10 passed |
| `pytest --tier runtime_cpu tests/runtime_cpu/test_nano_experts.py tests/runtime_cpu/test_nano_petit.py` | 46 passed across `test_nano_experts.py` (28) and `test_nano_petit.py` (18) |
| Interpreter clean-run checks | Row-major and Petit pairs, all 16 E2M1 codes, both zero signs, repeated/skewed/disjoint routes, zero gains, changed/restored routes and asymmetric Petit storage `(8, 32)` passed with exact `petit_dispatch`; tiled pair blocks matched row-major bit for bit (`sort` 1, `pairs` 2) |
| Offline gfx90a compilation | 28 wave64 code objects (two shapes × seven four/pair width/layout cases × generic/aligned pointers) all `hsaco`, zero vector/scalar spills, zero private scratch and zero LDS; VGPR 32–83, SGPR 22–57 |
| Ruff, formatting, shell syntax | `ruff check` and `ruff format --check` passed; `bash -n scripts/nano-experts-slurm.sh` passed |

The pinned interpreter truncates BF16 stores and promotes the three synthetic subnormal magnitudes described above; those adaptations are limited to interpreter checks. Device acceptance still requires the original CPU oracle and round-to-nearest-even stores.

### MI210 qualification · 24 December 2026

Slurm job `12028` ran on `electra019` in 2m31s, exit `0:0`, at commit `a1d2e2ca734b4c03f82e928bf24dc134af628e82` on one AMD Instinct MI210 gfx90a device (68,702,699,520 bytes). SIF SHA-256 was `657ae24098e54b3e0b0c617774c9e43e99427c47a5f9a19d2dce305c767e7301`; wheel SHA-256 was `42097668c9623deb909116a2c227e1c691343ccdae23165d5b0c7e05bf299d2d`; site SHA-256 was `0cc7265f6d5dc465b68b36cb536593e9dded94c552857d882d0a9f37bf491e91`. The 49-record event file was complete: the non-vacuous tiled/subnormal check passed (183 W1 and 386 W2 decoded subnormal words; `(32, 32)` and asymmetric `(8, 32)` blocks matched row-major bit for bit; direct nonzero W1/W2 projections matched the CPU oracle), all seven parity records and seven rollback records passed, changed/restored route checks passed in both passes, dispatch counters matched, and both timing orders completed with final `status="complete"`.

| Case | Rows | Order | Tile16/control ms, median (min–max) | Opt-in ms, median (min–max) | Opt-in / control |
|---|---:|---|---:|---:|---:|
| decode8 | 1 | 01 | 0.252 (0.246–0.258) | 0.240 (0.237–0.263) | 0.955× |
| decode8 | 1 | 10 | 0.249 (0.246–0.276) | 0.244 (0.238–0.260) | 0.982× |
| decode32 | 1 | 01 | 0.251 (0.246–0.273) | 0.261 (0.258–0.272) | 1.039× |
| decode32 | 1 | 10 | 0.249 (0.247–0.269) | 0.261 (0.259–0.271) | 1.049× |
| repeat17 | 17 | 01 | 1.618 (1.614–1.627) | 1.763 (1.747–1.781) | 1.090× |
| repeat17 | 17 | 10 | 1.619 (1.610–1.631) | 1.757 (1.751–1.802) | 1.086× |
| skew32 | 32 | 01 | 3.222 (3.191–3.230) | 3.260 (3.236–3.293) | 1.012× |
| skew32 | 32 | 10 | 3.189 (3.166–3.226) | 3.237 (3.219–3.282) | 1.015× |
| disjoint17 | 17 | 01 | 2.411 (2.389–2.424) | 2.487 (2.481–2.504) | 1.032× |
| disjoint17 | 17 | 10 | 2.403 (2.396–2.414) | 2.487 (2.484–2.504) | 1.035× |
| repeat512 | 512 | 01 | 44.858 (44.704–45.000) | 40.050 (40.045–40.077) | 0.893× |
| repeat512 | 512 | 10 | 44.779 (44.686–44.985) | 40.045 (40.036–40.067) | 0.894× |
| tail504 | 504 | 01 | 68.409 (68.375–68.503) | 71.722 (71.598–71.854) | 1.048× |
| tail504 | 504 | 10 | 68.408 (68.394–68.460) | 71.563 (71.413–71.695) | 1.046× |

Decode tile 8 and 512-row dense reuse were faster in both orders (median ratios 0.955–0.982× and 0.893–0.894×); decode tile 32, repeated 17-row, skewed 32-row, disjoint 17-row and 504-row tail reuse were slower in both orders (1.012–1.090×), and several small-route ranges overlap. This confirms the component arithmetic and support boundaries on one MI210 die but does not promote any opt-in switch globally; defaults remain tile 16 with reuse off, and end-to-end latency/quality plus MI250 repetition remain follow-up work.

### Runbook · pinned MI210 or MI250 job

Build the pinned Apptainer image from a clean checkout at the recorded PR head and retain the build log with its wheel SHA-256. Set `HEAD_SHA` to that head, `SIF` to the image path, `SIF_SHA256` to its trusted file digest and `SCRATCH` to a new private directory outside Git. No model snapshot or rendered applications are needed; the runner uses synthetic banks and routes. From the clean checkout root with those variables exported, submit with Apptainer on `PATH`:

```bash
umask 077
export HEAD_SHA=$(git rev-parse HEAD)
export SIF=/absolute/path/to/vllm-cdna2-0.2.0.sif
export SIF_SHA256=$(sha256sum "$SIF" | awk '{print $1}')
export SCRATCH=/absolute/private/scratch
mkdir -m 700 "$SCRATCH"
sbatch --partition=MI210 --nodes=1 --ntasks=1 --gres=gpu:1 --cpus-per-task=4 \
  --time=02:00:00 --no-requeue --output="$SCRATCH/experts-%j.log" \
  --export=PATH,HOME,HEAD_SHA,SIF,SIF_SHA256,SCRATCH scripts/nano-experts-slurm.sh
```

The wrapper requires the clean checkpoint at `HEAD_SHA`, the matching `SIF_SHA256`, and a private scratch directory; it preflights one supported MI210/MI250 gfx90a device and the pinned vLLM ROCm build. The runner checks the pinned build, runs a non-vacuous CPU-oracle row-major/Petit block with round-to-nearest-even BF16 stores and bit-identical paired reuse for `(32, 32)` and asymmetric `(8, 32)` storage, plus direct nonzero W1/W2 projections over all-zero-scale subnormal weights against the CPU oracle. It then runs two clean parity/rollback passes over decode tiles 8/32 vs 16 and prefill reuse on repeated, skewed, disjoint, 512-row and 504-row-tail routes, with changed/restored route checks in both passes, dispatch counters, and both launch orders with medians and ranges. It writes JSON lines to stdout and `/scratch/evidence/events.jsonl`: start inventory, tiled/subnormal check, seven parity records, four changed-route records, 28 timing records (seven cases × two orders × two arms), seven rollback records and the final complete record. Confirm exit `0:0`, matching SIF/commit/site hashes, every record present and final `status="complete"`. Missing or ambiguous results cannot qualify the screen. Keep raw evidence outside Git.

- **Uncertainties:** hardware BF16 rounding, actual sort and index-read cost, locality across sorted weights, register pressure after sorting, graph capture/replay, and sustained memory or throughput remain unmeasured. No default or production profile changes.
- **Success criteria:** two clean passes with exact route/slot preservation, gains, four-way FP32 partials, BF16 outputs and combined block, changed and restored routes, and the CPU oracle including subnormals. Confirm dispatch counters and tile fallback, then measure matched inputs in both launch orders with medians and ranges, including sort cost, disjoint routes and 504-row tails. Require a lower median in both orders for the intended workload and check end-to-end latency/quality before promotion; keep any conflicting or invalid switch combination fail-closed.
- **Rollback:** unset `VLLM_CDNA2_NANO_EXPERT_TILE` and `VLLM_CDNA2_NANO_EXPERT_REUSE`, restore any previous Petit/single settings, restart the engine with clean caches/graphs, reload locked weights if storage changed and verify restored row-major tile16 dispatch and known outputs.
