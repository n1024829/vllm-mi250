# Paired expert prefill at a fixed 512-token budget

**Screen 512 rows first and test the 256-row tail before any model timing.** In the synthetic uniform and skewed 512-row chunks, pairing removes about 41–42% of packed weight and scale fragment loads. In the balanced 256-row chunk it saves none, yet still launches a planner on all 48 visits. Larger register counts and unchanged grid sizes can erase the savings. No device was used and no throughput gain is established.

The [offline model](../../../scripts/cpu_prefill.py) and [tests](../../../tests/tiers/cpu/test_cpu_prefill.py) extend the [prefill experiment](../../../MINI-PREFILL.md) on `7bc84f4e9345101fa63c91c0a40cd38fed1e9cb2`. The serving code, runtime, checkpoint and generated wheel transform are unchanged. Keep this experiment separate from the ordinary Mini and DSpark measurements.

## Expected dispatch

The schedule assumes an uncached solo request with no concurrent work. The reviewed Mini has six initial visits, three passes through 12 layers and six final visits. That gives 44 NVFP4 visits and four MXFP8 visits. A paired chunk issues one planner, two quantisations and two paired projections per visit. A control chunk issues two quantisations and two grouped projections. The following counts exclude alignment, activation, combine and other model work. They describe prefill only.

| Input tokens | Chunks in order | Planner | Paired MM | Grouped MM | Quantise |
| ---: | --- | ---: | ---: | ---: | ---: |
| 255 | 255 control | 0 | 0 | 96 | 96 |
| 256 | 256 paired | 48 | 96 | 0 | 96 |
| 511 | 511 paired | 48 | 96 | 0 | 96 |
| 512 | 512 paired | 48 | 96 | 0 | 96 |
| 513 | 512 paired, 1 control | 48 | 96 | 96 | 192 |
| 1,024 | 512 paired twice | 96 | 192 | 0 | 192 |
| 3,840 | 512 paired seven times, 256 paired once | 384 | 768 | 0 | 768 |

A 512-row padded, mixed, batched decode, speculative, graph, microbatch, missing-context or unsupported-layout step stayed on the grouped control in the generated dispatch spy. Each such step gives 96 grouped projections and no planning. A one-token decode step also stays grouped. The 1,024/128 profile should therefore add 12,192 grouped decode projections over 127 steps. Confirm all counts on device.

**One synthetic guard defect remains in the experimental transform.** Run `python -c 'from scripts.cpu_prefill import guard_witness; print(guard_witness())'`. For 512 physical rows with eager metadata, put a matching solo 512-row attention entry first and a padded 511-row entry second. Both have query-offset and sequence-length shapes of (2,) and (1,). The generated `_solo_prefill` accepts this order and rejects the reverse. It returns on the first attention entry. The evidence does not show contradictory metadata on a real TP1 worker. Before using the experimental model, require at least one relevant entry and agreement from **every** attention entry, excluding non-attention metadata. Repeat the launch spies, both orders and wheel checks after that shared edit. The component screen calls the planner directly and does not exercise this guard.

## Routing and cost model

Each token selects eight distinct experts out of 128. Random draws use Python seed 20261213 plus the chunk's prompt offset. Each simulated chunk holds one routing layout fixed over all visits for a controlled comparison. Live layers and loop passes can route differently. Uniform samples all experts. Skewed selects four of the first 16 and four of the remaining 112. Dispersed cycles through a shuffled bank of 128. Odd splits the experts into groups of eight, allocating 16 rows to half and 48 to half at 512. That produces 64 single-tile and 64 three-tile runs.

Each expert run pads to 16 routed rows. A width-two leader owns only adjacent tiles of that expert. An odd final tile has width one. Followers and stale slots have width zero. The grid bound is `a + floor((8n - a)/16)` with `a = min(128, 8n)`. The allocation can be larger, but the launch is bounded. The table reports **active / inactive programs per projection** over 72 column tiles. The load counts are per column and K step. The last column is an illustrative planning limit in microseconds per visit for NVFP4 / MXFP8.

| Rows and routes | Control programs | Paired programs | Loads before → after | Leftover tiles | Limit at 1 TB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 512 uniform | 22,680 / 4,392 | 13,464 / 13,608 | 315 → 187 | 59 | 573 / 1,051 |
| 512 skewed | 22,896 / 4,176 | 13,248 / 13,824 | 318 → 184 | 50 | 600 / 1,100 |
| 512 dispersed | 18,432 / 8,640 | 9,216 / 17,856 | 256 → 128 | 0 | 573 / 1,051 |
| 512 odd | 18,432 / 8,640 | 13,824 / 13,248 | 256 → 192 | 128 | 287 / 526 |
| 256 uniform | 12,816 / 5,040 | 9,216 / 8,640 | 178 → 128 | 78 | 224 / 411 |
| 256 skewed | 13,536 / 4,320 | 11,016 / 6,840 | 188 → 153 | 118 | 157 / 287 |
| 256 dispersed or odd | 9,216 / 8,640 | 9,216 / 8,640 | 128 → 128 | 128 | 0 / 0 |

The JSON also records 511, all fallback and multi-chunk cases. Across 3,840 tokens the model removes 39.82%, 41.07%, 46.67% and 23.33% of logical loads respectively for uniform, skewed, dispersed and odd. The 256 tail there has its own seed.

Each pair saves one packed fragment plus scales per K step and column tile, across both projections. NVFP4 uses 27 steps of 2,304 bytes and MXFP8 uses 54 steps of 2,112 bytes. The illustrative limit divides saved bytes by an assumed decimal 1 TB/s, assuming every avoided load would otherwise be a serial off-chip read. If only 10% of the traffic is exposed at that rate, divide the figures by ten. Planning plus any added execution cost must be smaller than the time actually saved. Width lookup, inactive programs, cache reuse, overlapped work and occupancy can change the result. The 512-row width buffer consumes 1,504 bytes per visit.

## Offline checks

- Fresh parity and paired wheels passed site checks and compatibility against 3,745 pinned source files with 80 and 81 imports respectively. The synthetic timing rehearsal covered 160 streams and rejected all five mutations.
- Triton 3.9.0 compiled 34 gfx90a wave64 artefacts. There were no register spills, private scratch or changes to any of the four decode executable sections. W13 and W2 retained their MFMA families and reused the same packed fragment in the two-dot loop. NVFP4 used 79 → 108 VGPRs, 33/32 → 86 SGPRs and 4 KiB LDS. MXFP8 used 60 → 83 VGPRs, 45 → 47 SGPRs and 2 KiB LDS. Planners used 15–17 VGPRs and 16 bytes LDS.
- The CPU interpreter agreed with the independent planner on 12 layouts at 256, 511 and 512. For all four 512-row patterns it matched 2,097,152 synthetic BF16 words over one K fragment and 32 output columns, W13 and W2, both formats. W13 uses source row `r // 8` and W2 uses `r`. Both scatter exactly once to routed row `r`. Sentinels remained intact. This uses the existing scalar FP32 dot and BF16 rounding emulation. It cannot validate full-K device rounding.
- All 17 selected CPU tests passed with both optional artefact checks enabled. They reject an injected cross-expert leader, a stale leader, a lost tail, a duplicated write and incorrect source strides. The guard discrepancy above is distinct from projection arithmetic.

## Recommended device screen

Under a separately admitted session run the existing paired component screen at 512 on layers 0 and 20. Require finite bitwise equality at W13, activation, W2 and combined output, including isolated rows and changed-input graph replay. Use all 20 alternating event samples per arm. Time the whole path including alignment, planning, both quantisations, projections, activation and combine. Stop on incomplete evidence, a mismatch or a median regression. Check 511 and 256 including dispersed routes before committing to full runs. The present direct screen times the changed skewed input, so a separate balanced-tail timing is still needed. For model work also require corrected guard handling, unchanged decode executables, independent reference and ordinary gates, launch and replay evidence, exact IDs and the existing TTFT, decode and memory criteria. The current study establishes no hardware eligibility.

## Reproduction

Use a fresh ignored output directory, a private offline uv build cache populated with setuptools, the controller Python and the pinned source root. The compiler and interpreter commands use a separately cached Linux Python with Triton 3.9.0 and NumPy. Translate paths when splitting Windows and WSL.

```bash
set -eu
export PYTHONPATH=.:tests PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
r=runs/paired
b=$r/builds
mkdir -p "$r"
export UV_CACHE_DIR="$PWD/$r/cache" TRITON_CACHE_DIR="$PWD/$r/triton" TRITON_HOME="$PWD/$r/triton"
python -m cdna2.stage --offline --profile mini-parity --output "$b/control"
python scripts/prefill_stage.py "$b"
python -m cdna2.compat "$VLLM_SOURCE" --site "$b/control/site"
python -m cdna2.compat "$VLLM_SOURCE" --site "$b/pair/site"
python scripts/prefill_bench.py "$b" dry "$r/rehearsal"
python -m scripts.cpu_prefill > "$r/study.json"
"$TRITON_CPU" scripts/prefill_compile.py "$b" "$r/gfx90a"
TRITON_INTERPRET=1 "$TRITON_CPU" -m scripts.cpu_prefill --interpret "$b" > "$r/interpreter.json"
MINI_PREFILL_BUILDS="$b" MINI_PREFILL_GFX90A="$r/gfx90a" python -m pytest --tier cpu -q tests/tiers/cpu/test_cpu_prefill.py tests/tiers/cpu/test_mini_prefill.py
git diff --check
```
