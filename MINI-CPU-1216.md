# Inkling 2 Mini CPU report · 16 December 2026

**Keep the seven-proposal serving control.** Selective AVX2 helps long prompts on this desktop. Generation was inconclusive. The new routes track all six observed loads. No kernel or launch table was promoted. The twelve locked workloads, held-out split, [accuracy rules](TESTING.md), ordinary defaults and sealed packages are unchanged. No hardware execution or independent accuracy approval.

## Starting point and recovery

Started on main at `a4c412691c8f4a35eb11708e08eb2cdd2b1bd488` with 191 files staged and the prompt untracked. Used the dedicated branch in `staging/cpu16`. The concurrent integration included the prompt and first appeared as `cf6f3ad`. Its tree matched the subsequent remote integration `3b3cbe885099fab8e69064136237622af2baf69c`, the branch base. Both environments used the new checkout, with the original weights and evidence supplied explicitly. New evidence stays in the original checkout's ignored `runs/cpu16`.

The [isolated study](runs/mini-decode-cpu-1215/REPORT.md) still verifies 446 hashes, eight sites and three plans. Reviewed its patch, source and [combined handoff](runs/strata-ready/START.md). Preserved newer DSpark proof, capture and staging work.

| Missing paths from the audit | Disposition |
|---|---|
| `dspark_efficiency.py`, `test_dspark_efficiency.py` | Restored with the missing prefix bounds and renewal helpers in `dspark_cost.py`. Four successful 14 December archives reproduced 6,032 rounds, 17,408 post-first tokens and 320 trimmed per client count. |
| `mini_loader_compile.py`, `mini_loader_interpret.py` | Ported against existing loader and compiler helpers. The loader implementation, device driver, wrapper and tests were present. |
| `mini_decode.py`, `mini_decode_fixed.py`, `mini_decode_dry.py`, `test_mini_decode.py` | Recovered offline accounting, trace and fixed counts, synthetic starts and negative tests. A+B expects both kernels and 48 ordered sum calls per step. |
| `mini_decode_device.py`, `mini_decode_session.py` | Retained separately with their original tests. Raw-device comparisons require the isolated A+B selector, worker, site and probe changes. Current fusion supports separate A and B. Copying those drivers alone would leave an unsupported arm. |

Seed 8411 reproduced 131,072 unpacked words per variant, 44 passing loader/control checks at three column tiles and the rejected singleton's 22 unequal BF16 words. Aligned NVFP4 loop vector counts were 468 / 196 / 268 for control / packed16 / exact16. Offline counts cannot establish device denormal handling or speed.

## 1. Expert routes

The [fixture](scripts/mini-sensitivity.json) stores only historical input hashes, counts and shortlisted launches. Round multiplicities above two across 16 visits per group, balance heaviest first, then solve singleton and pair counts for the nearest feasible active mean and exact slot total. Assign each expert to distinct least-loaded rows. Seed 20261215 permutes IDs and slots. Each row has eight distinct choices. These groups do not reconstruct identities or chronology.

| Clients / rows / format | Visits | Active observed / old / new | Assignment share at 1–2 rows observed / old / new | Histogram L1 old → new |
|---|---:|---:|---:|---:|
| 1 / 8 / NVFP4 | 49,764 | 28.39 / 41.52 / 28.38 | 41.30 / 70.83 / 41.11% | 23.18 → 0.23 |
| 1 / 8 / MXFP8 | 4,524 | 28.32 / 41.07 / 28.31 | 41.78 / 69.73 / 42.19% | 22.36 → 0.50 |
| 2 / 8 / NVFP4 | 20,944 | 28.49 / 41.97 / 28.50 | 41.54 / 71.92 / 42.19% | 23.71 → 0.64 |
| 2 / 8 / MXFP8 | 1,904 | 27.70 / 41.00 / 27.69 | 40.31 / 69.55 / 40.53% | 23.13 → 0.40 |
| 2 / 16 / NVFP4 | 13,904 | 43.67 / 73.47 / 43.69 | 28.28 / 64.60 / 27.49% | 49.09 → 2.01 |
| 2 / 16 / MXFP8 | 1,264 | 44.40 / 74.92 / 44.38 | 28.39 / 66.14 / 28.91% | 50.71 → 1.56 |

L1 sums absolute deviations of 16 bin means in experts per visit. Old estimates weight the original five patterns by each capture's closest counts across 1,131, 476 and 316 calls. The separate sensitivity reducer rejects duplicate and missing cases. It reports means only for arms present throughout that group. Neither selector thresholds nor weights change. Rankings and device latency remain unknown.

## 2. BF16 projections

The matching 55-shape export gives nine of eleven stable shapes per width at 8 and 16 rows. Keep both grouped 4608 × 64 cases at each width on control. The 32 × 2304 winner uses 16 columns, one warp and split K at both widths. The 2304 × 3072 winner changes from 16 columns and one warp to 32 columns and two warps at width 16.

The verifier graph recorder checked full-size dyadic dots against FP64, changed and restored weights, poisoned split buffers and all 18 keys. Tests cover ordinary decode, short queries, explicit prefill metadata, eager execution and disabled keys. Use only a dedicated TP1 DSpark site since identical shapes alone cannot identify a verifier call. The interpreter also checked exact partial sums and output words on 22 real-K projection tiles.

The median-only export lacks the 15 samples. `python -B -m scripts.mini_linear_case ROOT SITE_SHA OUTPUT` expects fresh verified `rotate-8` and `rotate-16` directories. Recompute both win counts and retain only historical choices passing ten wins and 3% in **each** condition. Review against the current build and session. The plan has execution disabled, matching controls and no expert changes. Missing receipts, changed winners and ineligible shapes cannot enable dispatch.

## 3. AVX2 CPU inference

Seed 12152026, six AVX2 workers, one PyTorch thread. Fit per format and projection on synthetic 16-token panels with 1, 2, 4, 8 or 16 assignments per expert. Require a winning suffix with at least 4% median speedup and 75% of pairs faster. All four thresholds were two assignments per distinct expert. Below eight tokens for NVFP4 and two for MXFP8 bypass counting. Validate on independent chunk256 and chunk512 CPU routes, full K, 2,304 columns, real layers 0 and 20 and seeded activations. Six alternating pairs per shape after arm warmups, including selection and epilogue. Across 52 fit/validation shapes and four mixed-tail tests, **67,170,764 raw FP32 values matched** and every timed output matched BF16 bits.

The first sweep's startup may have overlapped nine seconds of a separate compile. The clean repeat (same command with output `clean.json`) confirmed the same policy and bit counts. Use this repeat for projection results. Below are paired median speedups for always / selective [selective min–max]. Short NVFP4 W2 regressed even with selection overhead included. These are component measurements, separate from full forwards.

| Tokens | NVFP4 W13 | NVFP4 W2 | MXFP8 W13 | MXFP8 W2 |
|---:|---:|---:|---:|---:|
| 1 | 0.986 / 1.001 [0.93–1.04] | 0.968 / 0.977 [0.95–1.01] | 0.999 / 1.009 [0.95–1.12] | 0.998 / 0.988 [0.90–1.07] |
| 2 | 1.029 / 0.997 [0.92–1.02] | 1.013 / 0.984 [0.97–1.14] | 1.038 / 0.999 [0.92–1.02] | 1.042 / 0.970 [0.94–1.00] |
| 4 | 1.099 / 0.999 [0.97–1.01] | 1.093 / 0.995 [0.96–1.02] | 1.209 / 0.981 [0.97–1.03] | 1.186 / 1.000 [0.98–1.02] |
| 8 | 1.142 / 0.989 [0.98–1.01] | 1.152 / 0.987 [0.97–1.03] | 1.504 / 1.488 [1.41–1.57] | 1.478 / 1.485 [1.45–1.55] |
| 16 | 1.228 / 1.232 [1.17–1.27] | 1.235 / 1.234 [1.22–1.25] | 1.596 / 1.604 [1.57–1.68] | 1.587 / 1.584 [1.48–1.59] |
| 32 | 1.400 / 1.402 [1.37–1.43] | 1.414 / 1.416 [1.41–1.48] | 1.732 / 1.700 [1.63–1.90] | 1.748 / 1.765 [1.69–1.89] |
| 256 | 1.549 / 1.570 [1.49–1.73] | 1.599 / 1.580 [1.56–1.60] | 2.250 / 2.293 [2.17–2.39] | 2.299 / 2.410 [2.04–2.49] |
| 512 | 1.533 / 1.525 [1.45–1.62] | 1.479 / 1.537 [1.42–1.72] | 2.254 / 2.246 [2.08–2.34] | 2.374 / 2.426 [2.24–2.62] |

Full-model seed 12162026, six workers and six PyTorch threads. Warm up each arm at eight tokens. Cycle the ten development prompts, take N IDs, then make two greedy cached single-token calls. Two reversed three-arm blocks per length. All 48 measured sequences matched hidden-state and route byte hashes and greedy IDs at the same split, 48 visits and 96 projections per call. Include hooks, head and greedy choice. Exclude loading, verification and digest calculation. Ratios are control seconds divided by arm seconds. Brackets show paired ranges, with too few blocks for confidence claims.

| Tokens | Median seconds control / always / selective | Always speedup | Selective speedup [range] |
|---:|---:|---:|---:|
| 1 | 0.539 / 0.541 / 0.536 | 0.997 | 1.005 [1.000–1.010] |
| 2 | 0.825 / 0.798 / 0.824 | 1.033 | 1.001 [0.970–1.033] |
| 4 | 1.308 / 1.228 / 1.313 | 1.065 | 0.996 [0.994–0.999] |
| 8 | 2.298 / 2.109 / 2.122 | 1.090 | 1.083 [1.082–1.085] |
| 16 | 4.428 / 3.816 / 3.833 | 1.160 | 1.155 [1.108–1.203] |
| 32 | 8.378 / 7.296 / 7.287 | 1.149 | 1.150 [1.140–1.160] |
| 256 | 74.824 / 65.071 / 65.600 | 1.150 | 1.141 [1.113–1.169] |
| 512 | 172.919 / 151.973 / 151.813 | 1.138 | 1.139 [1.132–1.146] |

Generation had 16 paired two-step blocks per arm. Median seconds per step were 0.568 / 0.541 / 0.543. Paired gains were only 1.004× [0.960–1.205] for always and 1.001× [0.901–1.206] for selective. Seven and eight blocks respectively regressed. Keep generation and inconclusive short calls on control. There is no clear advantage over always-reuse for long prompts. No GPU inference follows from these timings.

## 4. Compact planner

The [prototype](scripts/compact_plan.py) sorts expert and original slot keys, scans leaders and writes the exact live end. Invalid IDs and duplicates within a row clear owners and end. W13 and W2 consume one plan with unchanged 16-row arithmetic. Static capacity is R owners, 16R slot indices and one end word.

| Slots | Planner programs | Static instructions per program | VGPR | Plan bytes both | Scratch / spills |
|---:|---:|---:|---:|---:|---:|
| 64 | 64 → 1 | 195 → 543 | 8 → 20 | 4,356 | 0 / 0 |
| 128 | 128 → 1 | 265 → 1,083 | 14 → 27 | 8,708 | 0 / 0 |

Fixed projection grids still launch 72 column blocks per potential owner per projection. At 28.38 active experts, 35.62 of 64 positions are inactive. At 43.69 active, 84.31 of 128 are inactive. Compaction moves these to the tail for early exit before the owner load. Inactive launch counts do not fall. Static instructions include untaken branches. Register growth and the sort can erase any savings.

The interpreter verified 128 layouts including representative and adversarial sets, rejected six invalid layouts and matched 98,304 BF16 words in 32 projection checks. Covered guards, slot order, skew, duplicates, tails, changed and restored IDs, cancellation, both formats and projections with the shared plan. Sampled 32 columns at full K. No device timing or graph proof.

## 5. W13 read waste

[Replay](scripts/mini_waste.py) uses continuation-only CPU IDs and complete groups within each prompt at 24 repeated NVFP4 visits. Alternate sorted development prompts into two five-prompt folds. Fit previous-layer transitions on the opposite fold and rank only the previous pass's IDs. Compare taking the first B slots directly, including existing B=2. Width 8 covered 1,272 / 1,248 visits, width 16 covered 600 / 600. Consecutive CPU tokens contain no speculative branches. Slot order need not be probability order.

The table uses the full first fragment (165,888 bytes including scales), duplicate suppression and complete retention. Cells give both folds. Useful and wasted payload are decimal kB per visit for the direct predictor.

| Width | Budget per row | Direct hits % | Ranked hits % | Useful kB | Wasted kB | Direct break-even % |
|---:|---:|---:|---:|---:|---:|---:|
| Both | 0 | — | — | 0 | 0 | — |
| 8 | 1 | 89.7 / 90.7 | 94.3 / 94.6 | 721 / 751 | 83 / 77 | 27.6 / 27.5 |
| 8 | 2 | 88.2 / 89.4 | 91.2 / 91.5 | 1,278 / 1,298 | 171 / 154 | 30.4 / 30.4 |
| 8 | 4 | 82.8 / 84.5 | 85.6 / 86.2 | 2,102 / 2,157 | 435 / 397 | 37.0 / 36.9 |
| 8 | 8 | 71.5 / 72.6 | 71.5 / 72.6 | 3,158 / 3,227 | 1,257 / 1,219 | 52.1 / 52.0 |
| 16 | 1 | 92.2 / 93.1 | 96.0 / 96.5 | 1,193 / 1,259 | 101 / 93 | 31.1 / 30.8 |
| 16 | 2 | 90.8 / 91.9 | 93.5 / 94.1 | 2,035 / 2,078 | 206 / 182 | 38.6 / 38.5 |
| 16 | 4 | 86.0 / 87.3 | 88.9 / 89.7 | 3,230 / 3,327 | 524 / 482 | 56.9 / 56.5 |
| 16 | 8 | 75.3 / 76.7 | 75.3 / 76.7 | 4,688 / 4,822 | 1,534 / 1,464 | 101.4 / 100.7 |

Break-even = (issue cost × payload bytes + prediction and duplicate-check bytes) / (distinct predicted bytes × retention). One demand byte costs one unit. Model issue costs 0.25 and 1. Charge int32 saves, scans of all picks plus the current ID per pick across 72 column tiles, and transition reads for ranking. This is logical traffic, excluding instruction latency. Half retention doubles each threshold. Unit cost never breaks even. Suppressing direct B=2 duplicate reads avoids about 1.20 / 3.05 MB at widths 8 / 16. Capping at 36,864 bytes raises break-even to 49.3% / 85.6–86.1%. A 2,304-byte tile fails even at perfect hits under that scan charge. Higher ranked precision came with lower distinct coverage. Keep the existing predictor unchanged.

## 6. Bounded 256K scores

[Collector](scripts/mini_score_replay.py) requests only 1–255 forced targets, one score per position starting at 262,655. Bind observed IDs, target IDs, scores, resets, geometry and hits. Check every prefix digest before comparison.

Both **simulated** BF16 layouts matched a single cold/warm target and seven turns with three forced targets each. New branches hit 262,144. Exact repeats hit 262,624 at alignment 32 and 262,592 at 64. Eviction retained history only. Three resets per site hit zero. Rejected stale hits, missing repeat, geometry errors, failed reset, extra scores and incorrect prefixes. Injecting a 0.125 logprob gap at the second amber repeat target gave first differing position 262,657 (parity cold versus repeat). Both historical builds lack these live score rows. A live adapter and verified receipts remain necessary.

## 7. Numerical sensitivity and completion

Seven workers, original AVX2 library, fixed `edit` prefix of 24 prompt and 12 generated tokens. First difference at router weight, visit 0 row 24 (2.38e−7), then one BF16 attention mix element at visit 2 row 25 (0.00048828125). Gaps are earlier minus later token logits after softcap. FP64 recomputes only these two candidates. Zero is a BF16 tie. Forced history stays fixed even if an intervention changes earlier predictions.

| Split or intervention | BF16 gap | FP64 gap | Choice at 13 |
|---|---:|---:|---|
| Single call, with and without cache | +0.117317 | +0.109729 | Earlier |
| 24+12 or 35+1 | 0 | +0.002124 | Later |
| 24 then 12 singles | −0.115530 | −0.108226 | Later |
| Singles, substitute every single-call route and weight | +0.038509 | +0.044139 | Earlier |
| Singles, substitute only visit 2 attention mix | −0.236492 | −0.259022 | Later |
| Singles, substitute all attention mixes | −0.352175 | −0.340068 | Later, already disagreed at 5 |
| Singles, reverse eight routed summands | −0.115530 | −0.108226 | Later |

Cache allocation and reversing the routed sum each changed zero recorded stages against their controls. Substituting router outputs was sufficient to flip this decision but replaces downstream decisions too. It does not identify a unique causal operation.

Local calibration used four threads and all eight routes of the final prompt token at 192 visits. Scalar dots increased from 1,536 to 12,288 (11,264 NVFP4 and 1,024 MXFP8), all matching after BF16 rounding. All 5,308,416 reconstructed activation values and every router set matched. Maximum FP64 weight gap 4.70e−7. All 19 teacher and eight greedy rows matched the historical local calibration2 files byte for byte. The four fixed oracle templates were used for verification only. Independent provenance and blind review remain open.

[Separate completion manifest](scripts/mini_completion.py) doubles caps on four development prompts only. Local review of visible text at original CPU caps follows. All four capped historically on device. No larger-cap results yet.

| Case | Old → new | Visible | Content | Natural stop |
|---|---:|---|---|---|
| discount | 96 → 192 | Yes | Correct price and £ symbol | Yes |
| edit | 48 → 96 | No | Missing | No |
| lake | 64 → 128 | No | Missing | No |
| sql | 80 → 160 | Yes | Correct count query, truncated follow-up | No |

No native tool calls. JSON was inapplicable. The scorer tests syntax and equality, raw and parsed calls, symbol, visibility, content and stop separately. Archived CPU evidence only establishes native framing. No tool execution or held-out tuning.

## Verification and reproduction

Windows 11 build 26300, Python 3.14.4 controller, CPU PyTorch 2.15.0 and Transformers 5.25.1. The initial full CPU run passed 1,282 tests and three subtests. Draft CPU passed 235 with the existing read-only buffer warning. Focused runs passed 103 CPU and 11 draft checks. The isolated five files passed 122 separately. All three synthetic A, B and A+B comparisons verified 18 jobs each. The final focused rerun passed 65 tests. A CRLF wrapper failed before compilation and was corrected locally. After the queue changes, the [final CPU run](runs/cpu16/cpu-final.log) passed 1,285 tests and three subtests. [Draft CPU](runs/cpu16/draft-final.log) again passed 235 with the same warning. The [four synthetic rehearsals](runs/cpu16/final.log) also passed. See the [decision plan](MI210-PLAN-1216.md). Generated evidence and logs remain private.

Full source digests for both historical summaries are in the [fixture](scripts/mini-sensitivity.json). Additional SHA-256 inputs in local `hashes.json` and `edit.json` include

| Input | Digest |
|---|---|
| Mini shard | `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1` |
| Native | `6ee8935e2be0c84b9a94b020841f1129564087ddf4d75437fb711c2ca4c476e2` |
| Trajectories | `79c90e7ed65a951776a75562b5cb34946e25a4f1bd172973e7b1f262ec88ca70` |
| Routes | `f1991559d5a00e639bbda66f04976ca7c964167a307099edfb39418e905c5143` |
| Reuse DLL | `6ec9c1e00b1cc49fcd470347653f00c375e16389dfc1341d16d1be73a0f3e30d` |
| Original DLL | `890de7b28eeba3a39195edc367d7ecba0d8b7abbc2fcfa0970d9073112faa791` |
| Early prefixes | `d035bd12798b515d219f0b558629552db7d8d5fd914651b1b9e6ef54da298409` |

Use fresh output paths. Keep timings serial and separate from tests and builds. `times.json` reports medians, paired ranges and losses at each length.

~~~powershell
$root = $PWD.Path
$r = "$root/runs/cpu16-repeat"
New-Item -ItemType Directory $r
$p = "$root/.venv/Scripts/python.exe"
$t = "$root/staging/dflash-cpu/Scripts/python.exe"
$old = "$root/runs/mini-decode-cpu-1215"
$pf = "$root/runs/mini-prefetch-1215"
$weights = "$root/staging/mini-fcd43a4"
$target = "$root/runs/dspark-policy-1215/target"
$native = "$root/runs/mi210-native-20261214/inputs.private.json"
$env:HF_HUB_OFFLINE = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MKL_NUM_THREADS = $env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = '1'
& $p -B "$old/verify.py"
Push-Location "$old/src"
& $p -B -m pytest --tier cpu -p no:cacheprovider --basetemp "$r/iso-tmp" -q tests/tiers/cpu/test_mini_decode.py tests/tiers/cpu/test_dspark_efficiency.py tests/tiers/cpu/test_mini_loader.py tests/tiers/cpu/test_mini_dspark_fusion.py tests/tiers/cpu/test_mini_fusion.py
Pop-Location
Set-Location "$root/staging/cpu16"  # omit for an integrated checkout
$env:PYTHONPATH = "$PWD"
foreach ($arm in @("A","AB","B")) {
    & $p -B -m scripts.mini_decode_dry "$r/check-$arm" $arm
}
& $p -B -m scripts.dspark_efficiency "$root/runs/wiline-mi210-20261214T200755Z-native" "$r/efficiency.json"
& $p -B -m scripts.mini_sensitivity "$root/runs/wiline-mi210-20261215T203532Z-overnight" "$r/fit.json"
$common = @('--routes',"$pf/routes.private.json",'--checkpoint',$weights,'--threads','6','--library',"$pf/projection.dll")
& $t -B -m scripts.prefetch_avx @common --target $target --pairs 6 --output "$r/avx.json"
& $t -B -m scripts.prefetch_forward @common --native $native --sweep "$r/avx.json" --output "$r/forward.json"
& $p -B -m scripts.mini_cpu_results "$r/avx.json" "$r/forward.json" "$r/times.json"
& $t -B -m scripts.mini_waste "$pf/routes.private.json" "$target/trajectories.json" "$r/waste.json"
& $p -B -m scripts.mini_score_replay "$r/score.json"
& $t -B -m scripts.mini_prefix_drift --partition --checkpoint $weights --native $native --early "$root/runs/intuit-1215/prefixes" --target $target --library "$root/runs/dspark-policy-1215/projection.dll" --output "$r/edit.json"
& $t -B -m scripts.mini_calibration --checkpoint $weights --output "$r/calibration" --limit 2
& $t -B -m scripts.mini_completion $native $target "$weights/tokenizer.json" "$r/completion"
& $p -B -m pytest --tier cpu -q
& $t -B -m pytest --tier draft_cpu -q
~~~

Desktop WSL Ubuntu, Python 3.11.16, one BLAS worker, from the original checkout.

~~~bash
r="$PWD/runs/cpu16-repeat"
site="$PWD/runs/mini-decode-cpu-1215/control/site"
cd staging/cpu16
export PYTHONPATH=.:scripts UV_OFFLINE=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export TRITON_CACHE_DIR="$r/triton" TRITON_HOME="$r/thome" CUDA_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=(uv run --offline --no-project --python 3.11 --with triton==3.9.0 --with numpy==2.4.6 python -B)
TRITON_INTERPRET=0 "${py[@]}" scripts/mini_loader_compile.py "$site" "$r/l2-compiled"
TRITON_INTERPRET=1 "${py[@]}" scripts/mini_loader_interpret.py "$site" "$r/l2-interpreted"
TRITON_INTERPRET=0 "${py[@]}" scripts/compact_study.py compile "$site" "$r/c1-gfx"
TRITON_INTERPRET=1 "${py[@]}" scripts/compact_study.py interpret "$site" "$r/c1-interp"
~~~
