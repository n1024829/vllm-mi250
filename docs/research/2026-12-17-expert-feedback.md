# Packed expert experiments on gfx90a

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

16 December 2026 · Mini on one MI210 · Reviewed against `3b3cbe8` · [Shared kernels](PACKED-EXPERTS.md) · [CPU work](CPU-AUDIT.md)

**Keep grouped decode first.** The three reviews use `a4c4126`. The integrated tree already contains a grouped MXFP4 × BF16 projection for Ergo and two independent NVFP4 loader candidates for Mini. The main remaining questions concern the bits entering the matrix instructions, output order and which changes warrant a device comparison. These experiments are isolated from the plugin, selection rules, workload files and MI210 queue.

**Follow-up.** CPU verification selected two new loaders for the [separate MI210 comparison](prompts/mi210-expert-loaders.md). The NVFP4 candidate applies to 44 of 48 Mini visits. The MXFP8 candidate improves on the first screen's `bits` result. Keep both experimental until device results are available.

## Which suggestions apply

| Review | Finding | Action |
|---|---|---|
| [Humming at d7793fe](https://github.com/vllm-project/humming/blob/d7793fe/README.md) | The implementation requires a CUDA toolchain. Its packed arithmetic and data layout ideas transfer. | Retain the existing [packed16 and exact16 trials](scripts/mini_loader.py). Screen two E8M0 scaling alternatives and one reversible tile layout on the measured Mini source. |
| [Petit at d6f5289](https://github.com/causalflow-ai/petit-kernel/blob/d6f5289/lib/moe/rocm/CMakeLists.txt) | Its fused MoE build targets gfx940, gfx941, gfx942 and gfx950. The [MI200 subnormal warning](https://rocm.docs.amd.com/projects/rocBLAS/en/docs-7.1.1/conceptual/rocblas-design-notes.html) applies to the FP16 and BF16 matrix instructions here. | Check the weight and activation ranges before considering compensation. Keep the existing FP32 route combine and exact activation rules. |
| [DeepSeek-V4-Flash study](https://arxiv.org/html/2609.15627v2) and [companion report](https://github.com/Media-Foundry/sglang-gfx90a/blob/147ce11b25aecdb04c8802fcd15429d1ce2fb944/reports/gfx90a-dsv4/main.tex) | The W2 permutation and INT8 activation path are specific to another model and runtime. The validation methods and reuse question apply. | Fingerprint every output column, invert the scale maps independently, vary prefill grouping and measure the changed arithmetic on the local MXFP4 sample. Use no DeepSeek-specific permutation or throughput estimate. |

### Work already covered

- [Shared grouped projections](cdna2/packed_ops.py) already decode E2M1 with E8M0 and accumulate BF16 operands in FP32. [Ergo](ERGO-EXACT.md) still needs device verification. Mini's measured expert path uses NVFP4 and MXFP8. Adding a second MXFP4 backend would not speed up Mini.
- [Fusion A and B](MINI-FUSION.md) cover preparation of W2 and deterministic reduction. [Prefill pairing](MINI-PREFILL.md) reuses a weight tile across two separate 16-row accumulators. [Existing verifier work](MINI-VERIFIER.md) handles sparse 8- and 16-token verification. Today's CPU project owns representative routes, compact planning, AVX2 timings, the linear shortlist and the split-dependent `edit` replay.
- The [active quantiser](plugin/cdna2_inkling/ops/cdna2.py) writes 16-bit activations. Moving it directly into each 32-column program would recompute it for 72 output tiles per route. W13 also shares one input across eight routes. NVFP4 needs a row maximum and the exact four-versus-six comparison. Require a measured launch or traffic bottleneck and a way to share those results before attempting deeper fusion.
- The current linear implementation caps M tiles at 32 on gfx90a. Both split and unsplit paths sum ordered 1,024-wide FP32 groups. The [source](plugin/cdna2_inkling/ops/linear.py) does not support attributing a token flip to a changed addition order solely from the split switch. Keep split and batch isolation checks. Multi-GCD reductions, sparse DeepSeek attention and prefill graph capture remain outside the single-die experiment.

## Checkpoint and numerical exposure

The [read-only audit](scripts/expert_layout.py) verified the pinned Mini shard `65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1`. It scanned every W13 and W2 bank in the 24 stored layers. Loop passes reuse banks. The following counts refer to storage.

| Format | Banks | Scale groups | Raw scale bytes, min–max | Negative-zero weight codes | Groups at risk of a tiny or overflowing weight |
|---|---:|---:|---:|---:|---:|
| NVFP4 | 40 | 1,274,019,840 | 76–126 | 703,609,090 | 0 |
| MXFP8 | 8 | 127,401,984 | 113–118 | 18,405 | 0 |

All code and scale bytes were finite. A transform that clears negative zero would fail the byte comparison. The reversible layout groups each expert by 32 output columns and one K step (128 NVFP4 or 64 MXFP8). Each tile stores the original packed codes followed by the corresponding scale bytes. All **15,670,444,032 bytes** round-tripped exactly with unchanged total size. The report records separate SHA-256 digests for source codes, source scales and derived bytes per bank. It retains no new weight files.

Finite nonzero E2M1 × E4M3FN products span 2⁻¹⁰ to 2,688. They fit exactly in FP16. The row and expert factors come after the matrix instruction. For MXFP8, an E8M0 byte from 10 through 246 keeps every finite nonzero E4M3FN code normal in BF16. This follows from the 2⁻⁹ minimum and 448 maximum multiplied by 2^(byte−127). The observed MXFP8 range lies well inside that interval. Temporary FP16 subnormals during unpacking are a separate issue. A compiler denormal-mode flag alone cannot prove device behaviour.

The [CPU activation replay](scripts/expert_activations.py) used all ten development prompts, the first continuation token and a teacher-forced eight-row call per prompt. Across 2,880 projections it found **zero subnormals** in 238,233,600 FP16 values and 21,657,600 BF16 values. Minimum nonzero magnitudes were 0.1875 and 2⁻²⁴ respectively. Each W13 input was counted once before route replication. The prompt and one-token greedy decisions matched the archived CPU trajectories. The eight-row calls test operand ranges only. The cached model, input, source and AVX2 library identities were checked. No held-out prompts were used.

**Leave compensation off.** This sample gives no indication that matrix-input flushing explains Mini's unresolved accuracy questions. It cannot rule out other prompts, differences in on-device quantisation or temporary subnormals in the new decoders.

The [matrix probe](scripts/expert_mfma.py) stores the decoded weights before the dot and checks one-product FP32 accumulations after BF16 output rounding. Across seven instrumented cases the interpreter matched the independent IEEE result and every pre-dot word. The predicted flush-to-zero result differs at 96 of 512 positions per NVFP4 case, 48 per normal-scale MXFP8 case and 136 in the MXFP8 boundary case. This is intentional. The artificial subnormal inputs bypass the activation quantiser. All seven cases compiled offline to gfx90a MFMA. Only a device run can confirm which values actually flush.

## Which kernels to retain

The [offline screen](scripts/expert_screen.py) starts with the hash-checked measured grouped projection. It builds temporary sources without installing a site. Counts below cover each complete static assembly listing for aligned buffers and a multiple of 16 routed slots. The compiler's occupancy estimate is in waves per SIMD. Device occupancy, dynamic instructions, HBM traffic and latency remain unmeasured.

| Loader, 16 rows | Vector instructions W13 / W2 | VGPR | Estimated waves | Decision |
|---|---:|---:|---:|---|
| NVFP4 control | 636 / 624 | 79 | 6 | Retain as reference |
| NVFP4 tile | 638 / 626 | 79 | 6 | Park |
| MXFP8 control | 375 / 371 | 60 | 8 | Retain as reference |
| MXFP8 tile | 377 / 373 | 60 | 8 | Park |
| MXFP8 fold | 360 / 356 | 59 | 8 | Secondary candidate |
| MXFP8 bits | 311 / 307 | 64 | 8 | First screen winner, superseded below |

The tile transformation retained the static load counts. A coalescing or cache win would need device evidence. Control already emits buffer and global loads, waits and a first-lane read. The instruction listing does not justify adding a new HIP backend or manual barriers.

The fold variant includes the E4M3 exponent rebias in the group multiplier. The bits variant adjusts the high 16 bits after widening the temporary half, handles signed zero and NaN separately and skips a floating-point scale multiply. Its 64-instruction reduction costs four more VGPRs and 11 more SGPRs. Only four of Mini's 48 visits use MXFP8. No percentage from this table predicts whole-model speed. For either variant, the host checks the **whole fixture's** scale range before launch. An out-of-domain group sends the fixture to control. A future serving adapter must bind this check to immutable banks at load time, with no per-token scan or graph readback.

### Correctness evidence

- Each MXFP8 path covered 65,536 value/scale combinations. Each specialised path processed 60,672 directly and 4,864 through control. Finite bits, signed zeros, infinities and NaN positions matched an independent scalar oracle. The raw E8M0 byte 0 means 2⁻¹²⁷. Byte 255 denotes NaN.
- Twenty cases matched 184,320 BF16 words using four impulses per 2,304-column projection, K=128. The four base-seven digits distinguish all column indices. Fault tests changed scales alone, weights alone and both together. The actual auxiliary R8c4, R128c4 and row-major maps inverted exactly for 256 rows and both 36 and 72 groups using unique indices and shuffled byte values. Those auxiliary layouts are separate from Mini's row-major checkpoint scales.
- Twenty dense cases matched 63,360 live BF16 words at K=2,304 or 1,152 on one 32-column tile, including 65-row runs, different owners, sparse slots and guards. They use synthetic inputs, neutral NVFP4 outer factors and an increasing-K FP32 interpreter. They do not reproduce hardware MFMA reduction.
- The fixed 16×32 and stock-shaped linear probes matched the same 32-column reference at 12 runtime widths from 1 through 4,097, including both sides of the split threshold. One cancellation column distinguishes left from right association. The test executes the first M tile and moves the observed row within it. Whole-model batch invariance and compilation latency remain open.

### Follow-up on both Mini formats

The [second CPU screen](scripts/expert_tune.py) compiled 38 labelled grouped kernels and ten operand probes with Triton 3.9.0. Each grouped kernel retained one dot, wave64 and the 16×16×16 MFMA family. No grouped object spilled or used scratch. R=8 uses three waves per EU. R=64 and 128 share the aligned runtime integer specialisation. The counts below are for the complete aligned assembly, including the loop body once. The loop column counts vector instructions in the single basic block containing MFMA. Counts from tools that include other loop blocks will differ.

| Format and loader | W13 / W2 vector instructions | MFMA block | VGPR | Estimated waves |
|---|---:|---:|---:|---:|
| NVFP4 control | 636 / 624 | 460 | 79 | 6 |
| NVFP4 packed16 | 361 / 349 | 188 | 78 | 6 |
| NVFP4 normal | **324 / 312** | **152** | 75 | 6 |
| NVFP4 late | 324 / 312 | 152 | 75 | 6 |
| MXFP8 control | 375 / 371 | 246 | 60 | 8 |
| MXFP8 bits | 311 / 307 | 186 | 64 | 8 |
| MXFP8 offset | 280 / 276 | 156 | 64 | 8 |
| MXFP8 offset_signed | 284 / 280 | 161 | 70 | 7 |
| MXFP8 trunc | 241 / 237 | 118 | 60 | 8 |
| MXFP8 trunc_signed | **225 / 221** | **102** | 54 | 8 |

- **NVFP4 normal** keeps the paired E2M1 expansion from `packed16`. For a positive normal finite E4M3FN scale byte `s` in 8–126, the FP16 encoding is `(s + 64) << 7`. This removes the scale special cases and a multiply. The original order restores the E2M1 magnitude first. Restoring it last passed the operand sweep but gave equal counts and two potentially tiny intermediates. Retain the original order.
- **MXFP8 trunc_signed** sign-extends E4M3FN into a half-word, shifts and clears the extra exponent bit, widens the resulting value divided by 256, then restores that factor in the E8M0 multiplier. All legal finite products are exactly representable as normal BF16 or signed zero. The low 16 FP32 bits are zero, so taking the high word is exact. Reject both signs of the NaN code and scales outside 10–246 before using this path.
- The [range checks](scripts/expert_candidates.py) run over whole immutable banks. An invalid synthetic fixture uses control. An invalid pinned checkpoint bank stops the experiment. Both original and changed loaders keep wide address arithmetic. A separate [address and packing screen](runs/feedback-1216/narrow.log) found only two fewer instructions outside the MFMA block from narrowing the expert index. Narrowing the route slot added six to eight instructions. Three alternate paired-bit expressions gave no reduction.

On the CPU interpreter, all 65,536 raw byte and scale combinations per format matched the independent oracle, including sign bits on zero and NaN positions. NVFP4 tested 30,464 pairs directly and 35,072 via control. MXFP8 tested 60,198 directly, 4,864 via out-of-range scales and 474 via excluded NaN codes. The operative test is per complete group or bank. A single invalid element disallows the restricted loader.

The real-weight replay used Mini layers 0 and 20, both projections at full K, the production activation quantiser on seeded BF16 inputs and actual NVFP4 row, expert and denominator factors. At 8, 64 and 128 routed rows it checked 32-column tiles beginning at 0, 1,152 and 2,272 respectively. Across 36 original, changed and restored steps, **76,800 reference BF16 words** matched every tested arm under the same increasing-K FP32 reduction. The replay included negative owners, stale tiles and a guard row. These checks exercise three column tiles. Full-column and hardware accumulation checks remain in the device comparison.

Separately, the [CPU operand audit](scripts/expert_operands.py) scanned every code and scale in the 16 selected real banks. A small table built from independent scalar decoders streams consecutive products into SHA-256 in little-endian FP16 or BF16 order. The [reference file](scripts/expert-operands.json) covers **8,153,726,976 decoded operands** across all 128 experts, both projections, layers 0–3 and 20–23. It contains only hashes. The MI210 check compares the full control stream to those hashes and each candidate to the device control before timing. This measurement includes no CPU work in the GPU event intervals.

## Prefill reuse and padding

The [traffic model](scripts/expert_tradeoffs.py) replayed the [saved CPU development routes](MINI-PREFETCH.md) for 48 visits per chunk. Logical bytes include both projections. Row counts apply to each projection. Their arithmetic excludes planner time, cache hits and transaction padding.

| Tokens | Grouping | Logical GB | Executed rows | Useful rows |
|---:|---|---:|---:|---:|
| 256 | 16 control | 44.26 | 147,840 | 98,304 |
| 256 | Existing pair | 31.97 | 147,840 | 98,304 |
| 256 | Fixed 32 | 31.97 | 213,696 | 98,304 |
| 256 | Fixed 64 | 27.53 | 367,872 | 98,304 |
| 512 | 16 control | 73.24 | 244,608 | 196,608 |
| 512 | Existing pair | 45.59 | 244,608 | 196,608 |
| 512 | Fixed 32 | 45.59 | 304,416 | 196,608 |
| 512 | Fixed 64 | 33.27 | 444,416 | 196,608 |

At 512, fixed 64 saves 27.0% logical bytes versus pairing and executes 81.7% more rows. At 256, the saving falls to 13.9% while extra rows rise to 148.8%. Across 24 synthetic combinations of four patterns and 511, 512, 513, 1,024, 3,840 and 4,096 tokens, savings range from zero to 33.3%. All use the 512-token chunk cap and keep the one-token tail on control.

All 28 main objects compiled without spills or scratch. Default 32- and 64-row shapes switched from 16×16×16 to 32×32×8 MFMA. Forcing the original family with `matrix_instr_nonkdim=16` reduced NVFP4's 64-row VGPR count from 168 to 107, with 16 KiB LDS and an estimated four waves versus six for control. MXFP8 used 99 VGPRs and 8 KiB LDS at 64 rows, four waves versus eight. Preserving instruction shape alone does not prove identical accumulation.

**Keep the existing 512 then 256 paired checks.** If both show a useful device gain, test leaders that share one tile among up to four 16-row accumulators and leave tails short. The `up_to_64` entry models the best logical reads for that grouping, with no extra padded rows. It is a bound. The fixed-size kernel trials require separately aligned routes at their own widths.

## Ergo activation precision

The CPU study decoded two authenticated expert-zero MXFP4 prefixes, 16 up rows at K=8,192 and 32 down rows at K=4,096. Twice each E2M1 value fits an integer exactly. INT8 activation rounding per group of 32 introduces a separate loss. With 16 test inputs per projection, the integer calculation changed **0/768** BF16 outputs on unit impulses, **555/768** on seeded dense inputs and **644/768** with an outlier per group. Rounding only the activations and retaining the reference sum gave the same mismatch counts. Keep the native BF16 path. These are component differences on synthetic inputs, with no inferred model score or performance.

### When to revisit INT8 for Ergo

**Defer implementation until full-size Ergo runs correctly with BF16 activations and has a reproducible end-to-end benchmark.** The [grouped MXFP4 projection](PACKED-EXPERTS.md) and [Tiny Ergo replay](ERGO-EXACT.md) provide component evidence. The full-model baseline still needs device validation, quality scores, prefill and decode timings, and the fraction of each spent in routed up and down projections. Inkling 2 Mini and Small use NVFP4 and MXFP8, so this proposal stays outside their queues.

Treat 1.5–2.5× faster kernels and 15–25% higher throughput as hypotheses. For example, if the affected projections run twice as fast, they must account for about 26–40% of baseline time to deliver that throughput range, assuming all other costs stay fixed. Measure the share separately for prefill and decode.

If the profile supports a trial, keep weights packed as MXFP4 and unpack E2M1 to signed twice-values inside the kernel. Include activation quantisation, integer dots and per-group rescaling in the measured cost. Compare against BF16 on the same checkpoint, hardware and workloads. Report held-out quality, first-token latency and sustained decode throughput alongside kernel time. Retain BF16 as the reference and fallback.

## Reproduce offline

Use fresh destinations and run outside any CPU timing window. The private inputs and generated results stay under ignored directories. The layout and trade-off commands use NumPy. The activation replay additionally uses the local PyTorch environment, its validated AVX2 library and the archived trajectory settings (seven workers).

```powershell
$env:PYTHONPATH = "$PWD"
$env:HF_HUB_OFFLINE = "1"
$env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = "1"
$py = "staging/dflash-cpu/Scripts/python.exe"
$r = "runs/feedback-repeat"
$target = "runs/dspark-policy-1215/target"
$native = "runs/wiline-mi210-20261215T203532Z-overnight/b0/inputs.private.json"
& $py -B -m scripts.expert_layout staging/mini-fcd43a4 "$r/banks.json"
& $py -B -m scripts.expert_tradeoffs "$r/trade.json" --samples staging/official-prefixes `
    --routes runs/mini-prefetch-1215/routes.private.json --target "$target/trajectories.json"
& $py -B -m scripts.expert_activations staging/mini-fcd43a4 $native $target `
    runs/dspark-policy-1215/projection.dll "$r/activation.json"
.\.venv\Scripts\python.exe -B -m pytest --tier cpu -q
& $py -B -m pytest --tier draft_cpu -q
```

In Ubuntu from the same root, use the cached Triton environment. The interpreter uses the project's explicit BF16 rounding shim and increasing-K sum for dense rows. Impulse rows need only a single nonzero product.

```bash
set -euo pipefail
export PYTHONPATH=.:scripts UV_OFFLINE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export ROCR_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES=''
r=runs/feedback-repeat
export TRITON_CACHE_DIR="$PWD/$r/triton" TRITON_HOME="$PWD/$r/home"
py=(uv run --offline --no-project --python 3.11 --with triton==3.9.0 --with numpy==2.4.6 python -B)
TRITON_INTERPRET=0 "${py[@]}" scripts/expert_screen.py compile "$r/compiled"
TRITON_INTERPRET=1 "${py[@]}" scripts/expert_screen.py interpret "$r/interpreted"
TRITON_INTERPRET=0 "${py[@]}" scripts/expert_mfma.py compile "$r/matrix-compiled.json"
TRITON_INTERPRET=1 "${py[@]}" scripts/expert_mfma.py interpret "$r/matrix-interpreted.json"
TRITON_INTERPRET=0 "${py[@]}" scripts/expert_tune.py compile "$r/tune-c"
TRITON_INTERPRET=1 "${py[@]}" scripts/expert_tune.py interpret "$r/tune-i" --mini staging/mini-fcd43a4
```

## Verification and coordination

The final [controller run](runs/feedback-1216/cpu3.log) passed 1,247 tests and three subtests. The [draft CPU run](runs/feedback-1216/draft2.log) passed 261 tests with the existing PyTorch read-only buffer warning. Ruff passed. The [combined patch](runs/feedback-1216/expert-loaders.patch) applies cleanly to the concurrent CPU checkout at `3b3cbe8`. This is a patch compatibility check. The other checkout's integration tests and packaged queue remain separate.

The [initial regressions](tests/tiers/draft_cpu/test_expert_layout.py) cover independent tile addresses, corrupted inverses, scale thresholds, signed zeros, impulse and permutation faults, activation classification, padding and INT8 counterexamples. Further [operand tests](tests/tiers/draft_cpu/test_expert_operands.py) cover the entire legal table, signed zeros and an outlier in the last chunk. [Device harness tests](tests/tiers/cpu/test_expert_trial.py) check the 28-case matrix, buffer guards, argument retention, timing order, full evidence parser and rejection of altered digests or incomplete results.

Local evidence is in [runs/feedback-1216](runs/feedback-1216/). The final reports are `banks-final.json`, `activation.json`, `trade.json`, `c2/report.json`, `i1/report.json`, `den-c2.json` and `den-i2.json`. The compiler and interpreter use Triton 3.9.0 with NumPy 2.4.6. Windows used NumPy 2.5.4 and PyTorch 2.15.0+cpu for the model replay. All outputs are offline diagnostics.

The second screen adds [offline compilation](runs/feedback-1216/tune-c2/report.json), [CPU replay](runs/feedback-1216/tune-i2/report.json) and the [bundle rehearsal](runs/feedback-1216/bundle/rehearsal.json). The package reproduced the same plan under Windows and Linux. A recording executable substituted for Docker to exercise both launch modes and reject reused output directories and invalid counter arguments. No container, ROCm device or profiler ran.

The concurrent CPU work runs in a separate checkout. The first low-priority offline compile ran from 07:22:52 to 07:23:01 UK time, overlapping the start of its AVX2 process at 07:22:51. The AVX2 process checks the full checkpoint before measurements. The first timed sample has no recorded wall-clock start here, so the overlap was flagged to that task. The full-model timings ran separately. None of the conclusions in this review depend on CPU timings.

## Device handoff

Keep these checks outside today's grouped-decode decision. On a separately admitted gfx90a system with the checkout, ROCm PyTorch, NumPy and Triton, the standalone diagnostic command is `PYTHONPATH=.:scripts TRITON_INTERPRET=0 ROCR_VISIBLE_DEVICES=0 python -B scripts/expert_mfma.py device runs/matrix-device.json`. It needs no model or server. Review the pre-dot changes and all three output comparisons if it exits unsuccessfully. The device hypothesis expects subnormal inputs and outputs to flush. The interpreter expects IEEE results. A matching device result confirms only these constructed cases.

Use the [separate component handoff](prompts/mi210-expert-loaders.md) for NVFP4 and MXFP8, including the [runnable archive](runs/feedback-1216/bundle/expert-loaders.tar.gz). It defines 28 cases, 336 complete projection checks across both formats and 80 paired timing comparisons. The application queue and the [accuracy and application gates](TESTING.md) remain independent. No loader, compensation, route policy or prefill change is enabled by this study.
