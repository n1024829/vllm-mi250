# Mini prefill on one MI210

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

**Run the 512-token paired expert screen first.** The CPU checks support spending a small amount of GPU time. Throughput, device accuracy, replay, occupancy and decode latency remain unmeasured for this experiment. The first target is **3,000 fresh input tokens/s**, then **5,000**, for one user at 1K–4K. Keep the chunk budget at 512.

Branch `codex/mini-prefill-desktop` starts from `1fc11749a5593546d0b686093435f7bb2957ee6b`. The experiment has its own [wheel builder](scripts/prefill_stage.py). It reconstructs the changes to two files from an independently verified `mini-parity` control, updates the wheel RECORD and checks the entire installed site. No existing profile, backend source, runtime, checkpoint, model threshold or serving default changed. Roll back by selecting the control site with its own cache and restarting. The merged checkout includes [bounded parity prefill](prompts/mi210-diagnostics.md#bounded-prefill). Rebuild both arms from the same revision and repeat the gates. The compiler and interpreter observations below describe the original desktop study.

## Historical evidence

[Recalculation](scripts/prefill_history.py) from the checksummed Dec 12 overnight archive. Warm uncached TP1, graph decode, five measured requests per length. Client rate divides new tokens by median time to first token (TTFT). Server prefill uses per-request histogram deltas. Separate traces give summed kernel shares and may include overlap.

| Input | Client TTFT | Server prefill | Fresh tok/s, client / server | TTFT budget at 3k / 5k | Required client speedup |
|---:|---:|---:|---:|---:|---:|
| 128 | 271.8 ms | 266.0 ms | 471 / 481 | 42.7 / 25.6 ms | 6.37× / 10.62× |
| 512 | 329.9 ms | 323.8 ms | 1,552 / 1,581 | 170.7 / 102.4 ms | 1.93× / 3.22× |
| 1,024 | 657.4 ms | 650.6 ms | 1,558 / 1,574 | 341.3 / 204.8 ms | 1.93× / 3.21× |
| 3,840 | 2,529.6 ms | 2,520.5 ms | 1,518 / 1,524 | 1,280 / 768 ms | 1.98× / 3.29× |

| Input | Expert MM | Other projections | Attention | Quantisation | Route and combine | Unattributed |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 58.02% | 20.62% | 8.92% | 1.48% | 0.56% | 10.40% |
| 3,840 | 55.23% | 19.94% | 12.71% | 1.46% | 0.56% | 10.11% |

The main BF16 group kernel alone accounts for 17.84% and 17.21%. The observed rates are close across these lengths. The two targets require roughly 27–28 and 45–47 TFLOP/s of counted matrix and causal attention work, excluding unpacking, padding, routing, softmax, convolutions and transfers. Kernel shares cannot predict wall time. Weight reuse alone is unlikely to halve TTFT.

* In the Dec 13 `focus` final export, both 1,024/128 graph builds matched all 16 Dec 12 E input and output sequences including warmups. Across ten measured streams, measured gave 665.5 ms TTFT, 1,539 fresh tok/s and 37.61 decode tok/s. Parity gave 679.3 ms, 1,507 and 35.54. Measured failed one application check and parity failed zero in this short comparison. The broader diagnostics recorded 11/14 on both model suites. Keep ordinary model gates mandatory. These historical sites differ from the new wheel pair.
* The separate 262,656-token cold observations were 456.34 s measured and 485.32 s parity. With periodic retention and 262,144 hits, ten warm turns had median TTFT 1.695 s and 1.605 s for **512 new tokens**. Generated IDs differed across those builds. No long-context jobs were run here.
* The Dec 12 schedule E 512-token NVFP4 W13 + W2 medians totalled 4.135 ms selected versus 3.576 ms with `kpack=2`. MXFP8 selected totalled 4.244 ms. Both schedule sweeps found 79 differing MXFP8 outputs with that shortcut. This experiment keeps the original packing and reduction settings.

## Implementation and evidence

The stable top-eight router, gamma, alignment, capped activation, eight-slot sum, final padding mask and all three loop passes stay intact. A 512-token chunk has 4,096 routed rows. W13 reads source `r // 8` at K=2,304 and W2 reads `r` at K=1,152. Both scatter to routed row `r`, N=2,304. Each tile uses two warps, one stage, LUT loader 2, FP fusion disabled and increasing K with FP32 accumulation. Each accumulator rounds once to BF16 after scaling.

* NVFP4 uses 16×32×128, two low-first E2M1 nibbles per byte, E4M3 scales every 16 K values, FP16 operands and the original row maximum, expert maximum and scalar denominator epilogue.
* MXFP8 uses 16×32×64, E4M3 weights and one E8M0 scale per 32 K values, with BF16 operands. In both formats the packed and scale arrays are expert-major, then output column, then compressed K.
* One four-warp device scan per MoE visit finds the start of each run of aligned 16-row expert tiles. Leaders take two tiles or one leftover. Followers and stale blocks get zero width. W13 and W2 share this plan. The existing upper-bound grid remains, so inactive workgroups, width loads, one extra launch and a small temporary buffer (1,504 bytes at 512) all cost time. No scalar readback is needed. One paired workgroup unpacks once per K step and updates two distinct 16-row FP32 accumulators.
* Dispatch is limited to ordinary uncompiled Mini TP1, one eager request with 256–512 live query rows and matching weight layouts. This covers the last 256 rows at 3,840. The [guard](scripts/prefill_stage.py) requires at least one attention entry. Every attention entry must confirm the live row count, maximum query length and single-request shapes. Convolution metadata is ignored. Missing or conflicting attention metadata, mixed batches, speculative configurations, graph dispatch, decode and unsupported shapes keep the original projection. Trace counts must confirm selection.
* A separate BF16 component uses the existing 32×64 tile and computes three ordered 1,024-wide groups in one program, avoiding the FP32 partial buffer and sum launch. Groups still start at zero and use eight 128-wide steps. This arm is absent from the paired wheel. Its VGPR count rose from 160 to 194, with 16 KiB LDS and no spills. Test it independently.

[Offline compiler](scripts/prefill_compile.py) results for gfx90a wave64, Triton 3.9.0. W13 and W2 gave the same counts below for aligned and odd input sizes. Counts per K step refer to the basic block containing the matrix instructions. They exclude activation loads in other blocks.

| Format | VGPR control → pair | SGPR control → pair | LDS | MFMA | Packed + scale loads | Conversion instructions |
|---|---:|---:|---:|---:|---:|---:|
| NVFP4 | 79 → 108 | 33 / 32 → 86 | 4 KiB | 8 → 16 | 2 → 2 | 40 → 40 |
| MXFP8 | 60 → 83 | 45 → 47 | 2 KiB | 4 → 8 | 2 → 2 | 16 → 16 |

Both dots reference the same converted fragment in Triton IR. The 16×16×16 MFMA instruction families are unchanged. No spills or private scratch across 34 compilations. The four decode executable sections match their controls byte for byte. The planner uses 15–17 VGPRs and 16 bytes LDS. Register pressure may reduce occupancy. One seeded 512-token uniform layout went from 311 to 183 logical weight loads per column tile and K step, and skewed from 324 to 182. These reductions of 41.2% and 43.8% are simulated. Actual HBM traffic and latency require hardware.

[Interpreter](scripts/prefill_interpret.py) results used a verified Mini checkpoint. All 64 layouts passed ownership, tail and unique-write checks including empty experts, duplicate routes and stale storage. Both formats and projections matched the independent NumPy oracle on 558,080 BF16 output words. The 33-token cases use full K, the first 32 output columns and real quantisation. The 512-token cases use all routes, 32 columns, a single real packed fragment and reference-quantised inputs. All 3,211 dot operand and FP32 update records matched between arms. Missing and duplicate writes and 16 injected source or scale errors were detected. BF16 split and unsplit results matched at K=2,304 and 3,072 including tails. CPU dot emulation uses increasing scalar K and explicit BF16 rounding. Device MFMA rounding and timing remain open.

The controller suite passed 350 tests and three subtests including launch spies, changes to replay and HBM evidence, compiler artefacts and stale build rejection. The first mock test incorrectly expected a padding mask without a forward context. It now checks the original conditional mask. Both wheels reproduced byte-for-byte in fresh output directories and passed static compatibility with the pinned vLLM source. The synthetic rehearsal passed 160 streams and rejected five evidence mutations.

## Reproduce offline

Use a fresh ignored directory. Set `ORIGINAL_RUNS`, `VLLM_SOURCE`, `MINI_CHECKPOINT` and `TRITON_CPU` to local inputs and the cached Linux Python with Triton 3.9.0 and NumPy. Use a private copy of the populated uv build cache. The controller uses Python, pytest, jsonschema and Git. The commands also work split between Windows and WSL with translated paths and the same worktree. Keep raw results private.

```bash
set -euo pipefail
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
r=runs/prefill-repro
mkdir -p runs
mkdir "$r"
export TRITON_CACHE_DIR="$PWD/$r/cache" TRITON_HOME="$PWD/$r/cache"
b=$r/build
python -c 'import cdna2; print(cdna2.__file__)'
python scripts/prefill_history.py "$ORIGINAL_RUNS" > "$r/history.txt"
python -c 'from cdna2.models import checkpoint_check; import sys; assert not checkpoint_check(sys.argv[1], True)' "$MINI_CHECKPOINT"
python -m cdna2.stage --offline --profile mini-parity --output "$b/control"
python scripts/prefill_stage.py "$b"
for arm in control pair; do
    python -m cdna2.compat "$VLLM_SOURCE" --site "$b/$arm/site"
done
"$TRITON_CPU" scripts/prefill_compile.py "$b" "$r/gfx90a"
TRITON_INTERPRET=1 "$TRITON_CPU" scripts/prefill_interpret.py "$b" "$MINI_CHECKPOINT" "$r/interpreter.json"
MINI_PREFILL_BUILDS="$b" MINI_PREFILL_GFX90A="$r/gfx90a" python -m pytest --tier cpu -q -p no:cacheprovider
python scripts/prefill_bench.py "$b" dry "$r/rehearsal"
bash -n scripts/prefill-hardware.sh
```

## Next authorised device session only

Use the existing [protected-host procedure](REVIEW-RUNBOOK.md#host-preflight), an idle MI210, verified source and assets, pinned offline image, fresh results and separate compilation caches. Never use the other campaign's queue. Set absolute paths for `PREFILL_BUILDS`, `PREFILL_RESULTS`, `PREFILL_CACHE` and `INKLING2_MINI_CHECKPOINT`. The [wrapper](scripts/prefill-hardware.sh) runs one local job per explicit invocation. Start with the screen below, using a separate results root from the full run. Inspect both layers' exact eager, isolated and changed-input replay checks. Compare the 20 alternating graph event samples including alignment, planning, W13, activation, W2 and combine. If planning or register pressure cancels the savings, stop the paired experiment and use the separate linear screen.

```bash
bash scripts/prefill-hardware.sh --local-mi210 pair screen
# Independent BF16 test on the control site
bash scripts/prefill-hardware.sh --local-mi210 control linear
```

For a full comparison, select new absent results and cache roots. Set the reviewed `CDNA2_REFERENCE_SCORES`, its `CDNA2_REFERENCE_SHA256`, the device `BUS` and optional offline `CDNA2_TEST_WHEELS`. Run one admitted job at a time. Stop on a failure, skip or missing evidence. Existing ordinary model failures must be resolved before timing.

```bash
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1
audit() { python3 scripts/prefill_bench.py "$PREFILL_BUILDS" "$1" "$PREFILL_RESULTS" "$CDNA2_REFERENCE_SCORES" "${@:2}"; }
job() { bash scripts/prefill-hardware.sh --local-mi210 "$@"; }
audit bind
job pair components
job control gates
job pair gates
job control profile
job pair profile
audit prerequisites
job control start0
job pair start0
job pair start1
job control start1
audit review --bus "$BUS"
```

The [evidence checker](scripts/prefill_bench.py) requires independent scores, model and isolation suites, matching IDs and separate profiler traces. At 1,024 prompt tokens expect 96 planner calls and 192 paired projections for the candidate, with ordinary graph decode only. Four unprofiled starts use three warmups and five timed requests per shape, held-out text on start 1, cache disabled and local-compute deltas equal to the entire prompt. Test 511, 512, 513 and 3,840 with eight outputs, plus 1,024/128 for decode. The [device helper](tests/inkling_helpers/prefill_device.py) keeps token IDs, timing, graph counts and server counters private. Review HBM coverage, bus identity and launch behaviour. Eligibility requires at least 5% paired TTFT speedup at both target lengths with lower 95% bootstrap bounds above one, no median decode slowdown and at most 5% higher peak HBM. This is a diagnostic screen. Keep larger chunk sizes and longer contexts separate.
