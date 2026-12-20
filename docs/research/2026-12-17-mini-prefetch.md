# Mini expert prefetch and prefill study

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

15 December 2026 · CPU experiments for the locked Mini parity build · gfx90a offline target

**Device follow-up on 17 December.** The [two sizes passed](2026-12-16-mi210-results.md#component-results-and-regressions) after isolated compiler and JIT specialisation repairs. The best NVFP4 component times fell 49.19% at 512 tokens and 45.02% at 256 tokens. Extra lookahead on the paired kernel regressed both formats. Real-prompt end-to-end prefill remains open. The original CPU study follows.

## 1. Double-buffered expert reads

The new Triton variants prime a packed weight fragment and its scale fragment. Each iteration carries the current pair and issues masked reads for the next K fragment before decoding and accumulating. K must be divisible by the fragment width. NVFP4 advances 128 inputs and MXFP8 advances 64. The masks cover the terminal fragment, including the final expert and output tile. Each route keeps its original output location. This is software lookahead in the kernel. Actual overlap depends on device scheduling.

The interpreter checked 120 expert launches against an independent gather, unpack and increasing-K FP32 reference, covering 5,041,152 BF16 output comparisons. These used real weight slices, deterministic synthetic activations, 32 output columns and route widths of 5, 8, 10, 16, 33, 256 and 512. The first five widths used full K. The two long stress layouts initially used two fragments. A second replay then used full K and captured routes at both prefill sizes, described in section 4. The interpreter supplies an explicit FP32 reduction order and round-to-nearest-even BF16 conversion. Device MFMA rounding still needs a separate comparison.

## 2. Dense staging

Compiled one, two and three stages at each of 11 Mini shapes and four specialisation classes. The representatives are 1, 8, 16 and 512 tokens. Widths 5, 8 and 10 share the small unaligned dense class. The 256 and 512 prefill classes have identical launch parameters. All 132 objects retained matrix instructions without reported spills. The two grouped K=64 shapes per class yielded identical executable text at all three stages. Skip those duplicate comparisons.

For the seven ungrouped prefill shapes the one-stage kernel uses 160 VGPRs, 16 KiB of shared memory and an estimated three waves per SIMD. Two stages use 182 VGPRs, 24 KiB and two waves. Three stages use 182 VGPRs, 48 KiB and two waves. Static barrier counts fall from 32 to 15 and 13 respectively. These trade-offs justify retaining one stage as the control. Occupancy estimates and static instruction counts cannot establish latency.

CPU replay covered 44 small cases and 22 additional prefill cases at the actual 256/512 row counts and full K. Outputs were restricted to selected columns with tail coverage. The 22 prefill cases checked 675,840 output elements plus split partials where applicable. Stage counts are compiler options, so these checks validate the common source arithmetic.

## 3. Expert prediction

The CPU model captured all 48 visits for each of ten development trajectories. The analysis used 874 post-prompt positions and kept held-out workloads and both stress chunks out of fitting. Each transition and frequency table excluded its evaluation prompt. The transition score sums smoothed next-visit probabilities for the eight active experts. The smoothing weight was fixed at 16 observations. These results describe teacher-forced CPU forwards. They cannot estimate acceptance or real speculative branch behaviour.

| Predictor, eight choices per token | Precision | Applicable positions |
| --- | ---: | --- |
| Same numeric IDs as previous layer | 6.36% | Visits 2–48 |
| Per-visit frequency | 31.85% | Visits 2–48 |
| Previous layer transition table | 43.34% | Visits 2–48 |
| Same layer on previous token | 44.41% | Visits 2–48, excluding first continuation token |
| Same layer on previous pass | 60.18% | 24 repeated visits only |

On repeated visits, rank the prior pass's eight IDs by the transition score. This uses information already available before the next router. The prior pass IDs alone do not depend on a predictor table.

| Experts requested per token | Useful requests | All required experts covered |
| ---: | ---: | ---: |
| 1 | 84.72% | 10.59% |
| 2 | 80.91% | 20.23% |
| 4 | 74.07% | 37.04% |
| 8 | 60.18% | 60.18% |

When a group of eight consecutive continuation tokens shares a budget of eight distinct experts, the repeated-layer predictor reaches 90.30% precision and covers 26.17% of required distinct experts. Frequency alone reaches 68.15% and covers 19.75%. These are consecutive windows from a single trajectory. They are proxies for a verifier group. If testing prediction later, restrict it to a small initial fragment, always execute the true routed experts and charge the prediction, staging and wasted reads to the result. W2 is already known once W13 has been routed.

## 4. Prefill pairing and packed decoding

Pair adjacent 16-row blocks only within an expert. A leader processes two sets of activations per decoded fragment. The follower returns immediately. Singletons use the original grouped loader, including in the paired integer variant. The planner was audited on 64 routing layouts including stale tails, skew and partial tiles. Its cost is shared between W13 and W2.

The full-K replay used real Mini expert banks and CPU-captured routes for layers 0 and 20 at 256 and 512 tokens. The fixture repeats the concatenated development prompts. It is a stress test with one layout per length. Every route and both projections were checked at one 32-column output tile per projection. All 786,432 BF16 words agreed with the independent calculation. Planner counts also agreed with the analytical traffic model.

| Tokens | Weight format | Paired groups | Single groups |
| ---: | --- | ---: | ---: |
| 256 | NVFP4 | 52 | 90 |
| 256 | MXFP8 | 53 | 83 |
| 512 | NVFP4 | 123 | 76 |
| 512 | MXFP8 | 118 | 80 |

## 5. Redundant traffic over 48 visits

For an expert receiving c routes, the control reads the packed bank ceil(c/16) times and pairing reads it ceil(c/32) times. The calculation includes weights and block scales for W13 and W2, 44 NVFP4 visits and four MXFP8 visits. The per-visit minimum assumes one read per active expert per visit. It allows no cross-visit reuse.

| Tokens | Single → paired groups | Control | Paired | Per-visit minimum | Reduction |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 9,240 → 6,678 | 41.22 GiB | 29.77 GiB | 23.81 GiB | 27.77% |
| 512 | 15,288 → 9,513 | 68.21 GiB | 42.46 GiB | 25.18 GiB | 37.74% |

These are logical reads. Caches, transaction granularity, scheduling and extra planner work affect measured traffic and throughput. The 512-token saving is 25.74 GiB, compared with 0.84 GiB for one avoidable BF16 intermediate write and read. A first W2 fragment for every active expert across these visits amounts to 0.86 GiB, which is part of the weight payload. Pairing had zero savings in the 5/8/10/16-token windows because each token chooses distinct experts. Keep short-width tests separate.

## 6. Attention and KV prefetch

One candidate looks ahead to the next page-table entries. The other also loads the next K and V tile. Both advance by the physical split stride, respect the logical high bound and retain the existing causal and sliding-window masks. The interpreter compared bit patterns of per-tile outputs and log-sum-exp values before the merge for 88 cases with shuffled pages. It covered query tiles 4 and 16, lengths 1–4,097, split counts 1 and 3, full attention and the 1,023-distance window. Guards checked the last tile and inactive outputs. A changed-value check ensured the result depended on the cache.

Two further three-split replays passed at 262,143 tokens with a 1,023-distance window and 262,144 tokens with full attention. These tests checked paged attention partials and log-sum-exp values for one KV head and its three query heads. They do not establish full-model context quality.

All 24 compiled attention objects, including the eight controls, reported scalar register spills. They had no VGPR spills or private scratch allocation. Defer both changes. At the sliding window, query tile 16 and four warps, complete KV lookahead raises VGPR use from 237 to 261 and drops estimated occupancy from two waves to one.

## 7. Offline compilation and device handoff

Two clean Triton 3.9.0 builds matched all 230 executable text hashes and resource records. Whole ELF files can differ because of build paths. The matrix contains two planners, 72 expert, 132 dense and 24 attention objects. The expert and planner objects had no reported spills. Each row in the table is a W13 example. The wave count comes from the compiler.

| Paired variant | VGPRs | Shared memory | Waves |
| --- | ---: | ---: | ---: |
| NVFP4 integer, one stage | 93 | 4 KiB | 5 |
| NVFP4 integer, explicit next fragment | 104 | 8 KiB | 4 |
| NVFP4 integer, two stages | 127 | 16 KiB | 4 |
| NVFP4 integer, three stages | 146 | 24 KiB | 3 |
| MXFP8, one stage | 83 | 2 KiB | 5 |
| MXFP8, explicit next fragment | 74 | 4 KiB | 6 |
| MXFP8, two stages | 96 | 8 KiB | 5 |
| MXFP8, three stages | 118 | 12 KiB | 4 |

The local package in `runs/mini-prefetch-1215/handoff.zip` contains only generated kernel source, the benchmark, compiler summary, plan and licensing files. It contains no checkpoint, private route data or prompts. Its 78 expert and 90 dense comparisons use deterministic synthetic data. CPU metadata checks covered 516 launch descriptions. The package does not install a plugin or contact the provider.

After extraction, `python prefetch_bench.py` validates the files without importing a device runtime. Use `--list` to inspect the plan. Explicit execution later requires a single visible gfx90a device, ROCm PyTorch, Triton 3.9.0 and a fresh output path. For example, `python prefetch_bench.py --execute 11 --output nv512-lookahead.json` tests only job 11. The harness checks compiled executable hashes, finite bit-identical outputs and planner results, then alternates the arms in twelve pairs of ten launches per arm, rechecking afterwards.

| Priority | Job IDs | Purpose |
| --- | --- | --- |
| 1 | 11, 20, 32, 41 | Isolate prefetch with pairing fixed, NVFP4 then MXFP8 at 512 then 256 |
| 2 | 0, 1, 13, 14 | Combined variants against the single-tile control at 512 |
| 3 | 2, 3, 4, 5 | Compare compiler-managed staging and the lookup-table decoder |
| 4 | Remaining short and dense tests | Check for regressions and independent dense gains |

The component timers include the planner once for each paired W13/W2 sequence. W2 has independent synthetic activations. Dense split kernels time the partials. The harness excludes routing, nonlinearity, dense merge and model execution. Require separate real-checkpoint device parity, prefill latency and decode regression measurements before promotion.

The extracted archive passed its standard-library validation. Its SHA-256 is `91b0bf875a9d318c1fff68c3bb5ac716cc81457f94612d0fa3e56a5db0f079ed`. The execution path requires later GPU validation and stops on a JIT text mismatch.

## 8. AVX2 CPU inference

The opt-in `ReuseCPU` adapter in `scripts/prefetch_avx.py` groups two or four routes to an expert, decodes once and scatters results in original order. Singletons use the control row functions. Workers own disjoint output columns. Each accumulator preserves its FP32 FMA order. No inference defaults changed.

The comparison DLL builds both arms from the same translation unit. Four workers timed eight alternating pairs per shape after warm-up, with actual weights, captured route IDs, synthetic activations, full K and all 2,304 output columns. Results below are ratios of median control to median reuse times. All 58,397,132 raw FP32 words, including adversarial route mixtures, matched bitwise. Rounded outputs were checked on every timed call.

| Projection | 8 tokens | 16 tokens | 256 tokens | 512 tokens |
| --- | ---: | ---: | ---: | ---: |
| NVFP4 W13 | 1.04× | 1.15× | 1.42× | 1.41× |
| NVFP4 W2 | 0.97× | 1.08× | 1.34× | 1.46× |
| MXFP8 W13 | 1.46× | 1.62× | 2.33× | 2.40× |
| MXFP8 W2 | 1.49× | 1.55× | 2.27× | 2.33× |

Three five-worker CPU language-model forwards per arm at 8, 32 and 256 tokens matched all 681,984 final hidden values and 113,664 selected route IDs. The 256-token check took 93.09 s for control and 81.62 s for reuse. This single control-first comparison ran alongside other CPU work and excludes generation. The short NVFP4 W2 regression merits retaining the original path at small widths.

## Local evidence

The final CPU suite passed 1,181 tests and three subtests. The draft CPU suite passed 230 tests with one PyTorch warning about a read-only buffer in the existing mapping test. The reporting and packaging checks used no device. The serving plugin, launch defaults and existing GPU queue were left unchanged.

The study directory is `runs/mini-prefetch-1215`. The final records are `traffic2.json`, `avx-full.json`, `forward.json`, `gfx2/summary.json`, `gfx4/summary.json`, `replay2/summary.json`, `chunks1/summary.json`, `dense1/summary.json` and `long1/summary.json`. Raw routes stay local. The compiler outputs include assembly, intermediate representations and code objects. Earlier partial attempts and sampled-width pilot timings are excluded from the handoff.

### Reproduction

From this checkout, the CPU-only Windows interpreter is `staging/dflash-cpu/Scripts/python.exe`. Set `HF_HUB_OFFLINE=1` and use `python -B -m scripts.prefetch_routes` with the archived native input file, trajectory directory, pinned Mini checkpoint and original capture DLL. Use the saved private result directly when available. Run `scripts.prefetch_traffic` with the same target directory. Each command exposes its paths through `--help`.

Build `scripts/prefetch_projection.c` alone with Zig CC `-c -O3 -mavx2 -mfma`, then link the object with `zig lld-link /dll /noentry /nodefaultlib`. Point `scripts.prefetch_avx` and `scripts.prefetch_forward` at that DLL. The forward check uses read-only expert mappings and copies the dense weights to avoid a Windows full-shard private mapping. Always use fresh output names.

The WSL runs used Python 3.11, cached Triton 3.9.0 and NumPy, `PYTHONPATH=.:scripts`, single-threaded BLAS, invisible GPU devices and separate Triton caches. The local `runs/mini-prefetch-1215/local.sh` wrapper accepts a mode and a fresh output label. Use `compile` twice, then `interpret`, `chunks`, `dense` and `long`. These invoke the corresponding `scripts/prefetch_*.py` entry points. The long mode uses `prefetch_interpret.py --long-kv`.

To verify the saved evidence and rebuild a fresh package without loading the model or any runtime, run this from PowerShell with the existing study directory.

```powershell
$run = 'runs/mini-prefetch-1215'
$site = 'runs/mini-screen-1215/bundled/mini-parity/site'
.\.venv\Scripts\python.exe -B -m scripts.prefetch_report --site $site `
  --first "$run/gfx2" --second "$run/gfx4" --replay "$run/replay2" `
  --chunks "$run/chunks1" --dense "$run/dense1" --long_kv "$run/long1" `
  --traffic "$run/traffic2.json" --avx "$run/avx-full.json" `
  --forward "$run/forward.json" --dest "$run/rechecked"
```
