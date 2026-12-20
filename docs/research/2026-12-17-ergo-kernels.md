# Offline optimisation of the complete Ergo MoE layer

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

**16 December 2026, desktop CPU.** The full NumPy model of the desktop's accumulation order matched eager Transformers on **14,745,600 BF16 words** after routing. The Triton interpreter matched all **491,520** final words with the branch inputs fixed, plus every sampled projection and activation in the desktop-order check. The complete weight bank ran through the CPU models. The interpreter exercised selected full-length dots and complete merges. No device execution or timing took place.

**Keep two comparisons for a future hardware run.** Use the [desktop-order kernels](cdna2/ergo_order_ops.py) to diagnose numerical drift. Test the [shorter decoders](cdna2/ergo_kernel_ops.py) against their original reduction order. The integer version avoids the FP16 subnormal dependency. The folded version has the smallest instruction count among the eight-row matvec candidates. Neither result establishes throughput or GPU parity. These experiments have no serving registration and leave the Mini GPU campaign unchanged.

## What ran

The [full-layer run](ERGO-FULL.md) supplies six synthetic hidden-state cases and a verified eager trace. Each new replay checked the pinned shard SHA-256, the saved cases and the top-eight sets using FP64 router products. It reused the original slot order and BF16-rounded gains. This is a test of the feed-forward block after routing. It does not measure prompt quality or address the earlier [Tiny Ergo hardware result](TINY-ERGO.md#mi210-replay-on-13-december-2026).

* The trained 8.76 GiB block contains both 4 GiB routed projections, 536,870,912 scale bytes, the shared matrices, normalisation weights, gate and bias. The CPU models consumed all weights in both projection banks. The 32-row coverage case selects every expert once.
* The cases have 60 input rows and 480 routes. The two NumPy models independently computed 352 routes each. For the repeated case each computed one row after checking all 17 copies for identical inputs and non-router arrays. The interpreter exercised all 17 rows including the second group of each expert.
* The [wave model](scripts/ergo_kernel_model.py) uses a scalar-derived E2M1 table, 128 interleaved FP32 sums and the existing wave reduction. The shared branch adds groups of four. Each down projection consumes that model's own BF16 squared ReLU outputs.
* The [desktop model](scripts/ergo_cpu_order.py) uses four interleaved FP32 sums for each routed dot and adds them in order. Shared dots accumulate 64 lanes, combine halves at distances 32, 16 and 8, then add the eight results serially. RMS sums use a 16 × 16 × 4 × 8 layout with the second axis reduced first. This describes the recorded AVX2 host and CPU dispatch. Recheck it when the library or hardware changes.

## Numerical checks

The wave model differed from eager at 39 routed up, 27 activation, 167 routed down, 171 shared up, 76 shared activation and 2,047 shared down values. These counts include the repeated rows and propagation through each branch. The desktop model was bit-exact across those six stages, both normalisations, the weighted sum and the final output.

The [desktop-order interpreter](scripts/ergo_order_check.py) reproduced all 2,527 previously different coordinates. Its 5,767 selected values also included the first and last column of every row, using the original expert IDs and strides. It checked the same 1,728 additional dense-tile outputs at each of 16, 32 and 64 rows per tile on the decode case. These are fixed-input checks. Down uses eager activations. A separate pass checked all 540 FP32 inverse RMS factors and all 491,520 merged BF16 words with eager down inputs.

An [independent holdout](scripts/ergo_kernel_holdout.py) generated seven new BF16 rows with seed 88173, including zero, opposite signs, different magnitudes and sparse channels. The real gate selected 44 experts. The desktop model matched all **1,720,320** post-routing values including 57,344 final words. Using the wave projections with the same desktop normalisation and merge changed 59 final words, with a maximum absolute difference of 0.03125. This holdout used the NumPy reductions and a new eager forward.

### Where the earlier differences enter

The [Triton replay](scripts/ergo_kernel_check.py) ran the existing rolled merge with four combinations of full-width branch inputs. Each row below compares 491,520 BF16 outputs with eager. In the two cases where both branches come from the same source, the two-kernel split with ordinary RMS matched the rolled merge bit for bit.

| Routed down | Shared down | Different final values | Maximum absolute error | Relative L2 error |
|---|---|---:|---:|---:|
| Eager | Eager | 4 | 0.0078125 | 3.47 × 10⁻⁶ |
| Wave model | Eager | 23 | 0.0078125 | 4.27 × 10⁻⁶ |
| Eager | Wave model | 542 | 0.03125 | 7.40 × 10⁻⁵ |
| Wave model | Wave model | 561 | 0.03125 | 7.40 × 10⁻⁵ |

The shared branch explains most of the observed drift. The 17 identical rows account for 425 of the 561 differences, so this fraction is specific to the fixtures. All four fixed-input differences were in the coverage batch. Switching to the desktop-order inverse with the same apply kernel removed all four. Changing only the weight decoder leaves the original accumulation order intact.

For each decoder the interpreter checked 11,520 direct matvec words against the wave model and 46,080 grouped words against a separate increasing-K FP32 oracle. The existing matvec passed the same checks. All grouped samples also matched eager. Each grid read the final eight or 32 output channels per route at full input width, reaching the final byte of both 4 GiB packed banks. The grouped tests exercised padding, a non-local block and a stale block after the live end. The interpreter models BF16 round-to-nearest-even and a specified FP32 dot order. Device MFMA reduction order, subnormal handling and elapsed time still require hardware tests.

## Kernel choices for gfx90a

Each specialised weight decoder requires a bank check before use. The trained up scales span 99–123 and down scales span 113–125. The integer path constructs signed FP32 bits including negative zero for scale codes 2–252. The folded path rebiases E2M1 by adding 14 to the scale exponent for codes 2–240. It needs FP16 subnormal preservation when decoding ±0.5. The interpreter exhaustively matched the scalar decoder at 128,512 integer and 122,368 folded outputs, including sign bits. Use the existing general decoder for unsupported finite banks and reject reserved code 255.

The [offline compiler](scripts/ergo_kernel_build.py) targets gfx90a wave64 with FP contraction disabled. The checkpoint offsets are 8 modulo 16. The tables use an eight-byte guarantee on all pointer arguments. Separate builds cover no alignment guarantee and 16-byte alignment. The latter requires suitably aligned storage.

### Direct routed matvec

Counts cover eight output rows and 128 input columns, summed over waves. They count vector instructions within the loop body, excluding memory and scalar instructions. LLVM unrolled some loops twice or four times. The counter infers K processed from FP32 accumulator additions, counting a packed add as two. The up, fused up and down counts agree.

| Decoder | Rows × waves | Vector instructions | VGPRs | LDS KiB | Barriers per 128 K per group |
|---|---:|---:|---:|---:|---:|
| Existing | 8 × 4 | 348 | 92 | 4 | 0 |
| Integer | 8 × 4 | 210 | 110 | 4 | 0 |
| Folded | 8 × 4 | 114 | 110 | 4 | 0 |
| Integer | 4 × 2 | 200 | 80 | 2 | 2 |
| Folded | 4 × 2 | 102 | 80 | 2 | 2 |

The folded eight-row version cuts loop vector instructions by 67.2% while increasing register demand. The smaller four-row version adds synchronisation and requires twice as many workgroups. Keep the barrier-free eight-row version as the first folded candidate. The interpreter checked eight-row folded and integer paths and the four-row integer alternative. The four-row folded result is compiler evidence only.

### Grouped BF16 matrix multiplication

Each aligned group covers 16 slots and 32 output channels. Counts are per wave per 128 K, including eight BF16 matrix instructions. Both new variants support squared ReLU in the up epilogue with BF16 rounding before and after squaring. This eliminates a separate intermediate write and read totalling 16 KiB per live route when replacing a separate activation pass.

| Linear decoder | K tile | Vector instructions | VGPRs | LDS KiB |
|---|---:|---:|---:|---:|
| Existing direct | 64 | 696 | 82 | 2 |
| Integer | 64 | 400 | 53 | 2 |
| Integer | 128 | 382 | 100 | 4 |
| Folded | 64 | 208 | 56 | 2 |
| Folded | 128 | 190 | 90 | 4 |

Start with K = 64 for the lower register and LDS cost. At 16-byte alignment the existing lookup baseline is 554 instructions and 60 VGPRs. The folded 64 and 128 candidates take 204 and 181 instructions respectively. Without alignment guarantees all six new K = 128 grouped builds spilled 33–50 scalar registers. Exclude those variants. The grouped route padding remains substantial for sparse selections. The coverage case has a single live slot per tile, so use it for address coverage and correctness.

### Desktop order and merge

The [second compiler sweep](scripts/ergo_order_check.py) tested dense tiles of 16, 32 and 64 output rows with one, two and four waves. For a 32-row routed tile, one wave removes both loop barriers and uses 1 KiB of LDS versus 4 KiB at four waves. VGPR use increases from 42 to 60. The one-wave version still accesses LDS and carries a serial dependency through K. Start with that shape for checking desktop agreement. The shared 64-row, four-wave kernel uses 66 VGPRs and has no barriers in its 128-iteration loop.

Splitting inverse RMS calculation from the ordered gain sum lets multiple workgroups process each token. At a 1,024-column tile the apply kernel uses 32 VGPRs. The ordinary inverse uses 37 and the desktop-order inverse uses 86, compared with 126 for the existing rolled merge. The split adds a launch, rereads nine BF16 vectors per token (144 KiB) and stores nine FP32 factors. It preserves the BF16 boundaries and the order of all eight gains.

## Reproduction

Start from the [verified full-layer archives](ERGO-FULL.md#reproduce). All paths below are relative to the checkout. Use a fresh output root. Run the two complete numerical models on the same desktop NumPy environment as the original CPU reference.

~~~sh
r=runs/ergo-kernels-new
w=staging/ergo-complete-6c3135e
cpu=runs/ergo-complete-1216/first
python -B -m scripts.ergo_kernel_model "$w" "$cpu" "$r/model"
python -B -m scripts.ergo_cpu_order "$w" "$cpu" "$r/order.json"
python -B -m scripts.ergo_kernel_holdout "$w" "$r/fresh.json"
~~~

In local Ubuntu WSL set the same three paths. The recorded runs used the offline uv cache with Python 3.11, Triton 3.9.0 and NumPy 2.4.6. The two builds use separate fresh caches. No ROCm device is required.

~~~bash
export PYTHONPATH=.:scripts HF_HUB_OFFLINE=1 UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never
export HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES='' CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
py=(uv run --offline --no-project --python 3.11 --with triton==3.9.0 --with numpy==2.4.6 python -B -u)
for i in 1 2; do
  export TRITON_INTERPRET=0 TRITON_CACHE_DIR="$PWD/$r/cache-build$i"
  "${py[@]}" scripts/ergo_kernel_build.py "$r/build$i"
  export TRITON_CACHE_DIR="$PWD/$r/cache-tune$i"
  "${py[@]}" scripts/ergo_order_check.py compile "$r/tune$i"
done
export TRITON_INTERPRET=1
"${py[@]}" scripts/ergo_kernel_check.py "$w" "$cpu" "$r/model" "$r/replay1.json"
"${py[@]}" scripts/ergo_order_check.py check "$r/ordered.json" --directory "$w" --cpu "$cpu" --archive "$r/model"
python3 -B -m scripts.ergo_kernel_report "$r" "$r/summary.json"
~~~

The [report checker](scripts/ergo_kernel_report.py) compares both sets of 181 objects and their assembly, IR and manifests. It checks source hashes, references, interpreter coverage, bit comparisons and spill exclusions. The weights, builds and numerical archives remain in Git-ignored directories. No model or GPU campaign configuration is changed.

The local evidence is under `runs/ergo-kernels-1216`. Windows and Ubuntu WSL independently produced identical `summary.json` bytes with SHA-256 `2b54b2b6815722ca64b763454e4f728e90d6ce1733c5f465fc60da4758471607`. The temporary Bash launcher was edited during the long replay and reported an error after the interpreter wrote its complete JSON. The current launcher passed both Bash syntax checks. The reproduction commands above invoke the scripts directly.

The full desktop suites passed 1,324 CPU tests, three subtests and 278 draft CPU tests. A Windows simulation test encountered a transient read error on its temporary state file during an earlier run. It passed in isolation and on the full rerun. The existing read-only buffer warning in the draft CPU suite remains.
