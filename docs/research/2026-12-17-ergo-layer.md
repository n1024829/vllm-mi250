# Trained Ergo MoE on the desktop CPU

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

The [complete 256-expert follow-up](2026-12-17-ergo-full.md) reuses the weights and reference inputs from this experiment.

**16 December 2026.** The [packed CPU implementation](../../src/vllm_cdna2/models/ergo/ergo_layer.py) matched eager Transformers at every checked stage on two synthetic inputs to the first MoE of [Amazon Ergo](https://huggingface.co/Amazon-FMR/Ergo/tree/6c3135eb42c8ef2ae46eb693e1a503f57432ff26). The test covers one feed-forward block at its full 8,192 / 4,096 dimensions. It makes no claim about prompt quality, GPU accuracy, throughput or full-model serving. The [Tiny Ergo device discrepancy](2026-12-13-tiny-ergo.md#mi210-replay-on-13-december-2026) remains open. The Mini campaign and plugin are unchanged.

## What was exercised

The [range plan](../../src/vllm_cdna2/models/ergo/ergo_slice.py) uses the [locked shard header](../../src/vllm_cdna2/data/headers.lock.json) and [sparse router probe](../../src/vllm_cdna2/data/probes.lock.json). The live header of shard 3 of 65 agreed with the ten tensor layouts and offsets. The first capture also matched all five available common-tensor prefixes. The [SHA-256 lock](../../src/vllm_cdna2/data/ergo-slice.lock.json) covers 45 individual ranges totalling **558,138,368 bytes (532.28 MiB)**. These hashes record the captured bytes. The complete shard was neither fetched nor authenticated.

| Stored weights | Coverage | Bytes |
|---|---|---:|
| Packed routed up and down plus E8M0 scales | Eight complete expert pairs, one scale per 32 inputs | 285,212,672 |
| Routed RMS scales | Eight vectors | 262,144 |
| Shared up and down plus RMS scale | Complete BF16 matrices and FP32 scale | 268,468,224 |
| Router and selection bias | All 256 experts | 4,195,328 |

The sparse BF16 input uses `((i % 7) - 3) / 16` for the first 128 positions and zero for the remaining 8,064. The second input keeps the prefix and fills the tail with seeded random signs times 2⁻¹⁰. Both inputs select experts 56, 141, 160, 168, 212, 231, 237 and 252. Slots for 56 and 212 swap on this CPU. The gap between scores eight and nine is 0.00056016 and 0.00014704 respectively. The two forwards run separately. An input selecting an unavailable expert fails.

The [reference](../../src/vllm_cdna2/models/ergo/ergo_layer_reference.py) instantiates Transformers 5.25.1's eager ErgoMoE and keeps its complete router. A hook translates global IDs to eight local addresses just before dispatch, retaining slot order. NumPy tables derived from the scalar E2M1 and E8M0 definitions matched all **536,870,912 decoded BF16 words** from the packed CPU decoder, including sign bits. The reference uses transposed, contiguous routed matrices. The candidate uses packed grouped projections, explicit squared ReLU, per-expert RMS normalisation, route gains and a separately normalised shared branch.

| CPU check | Sparse | Perturbed tail |
|---|---:|---:|
| Stages matching eager, including IDs and compact addresses | 14 / 14 | 14 / 14 |
| Compared values, including intermediate arrays | 246,040 | 246,040 |
| Final output differences out of 8,192 | 0 | 0 |
| Final differences after reversing gains | 5,044 | 5,015 |
| Final differences after dropping the shared branch | 7,967 | 7,948 |

Two fresh processes with PyTorch 2.15.0+cpu, two threads and NumPy 2.5.4 produced byte-identical reports and reference archives. The archive SHA-256 was `6594073378242c7a1e6043d608bf6fe892564c4ae9df3b1aa157b5dd691bdce3`. This fingerprint is specific to the recorded software and CPU dispatch.

## Rounding and offline kernels

With projection inputs fixed at the eager values, FP64 accumulation followed by BF16 conversion changed 12 of 131,072 routed down values and one of 16,384 shared up values. The largest absolute change was 7.63 × 10⁻⁶. Both routed up and shared down matched. The archive preserves these comparisons alongside the original stages.

The Triton interpreter checked three groups of routed rows from the start, middle and end of each matrix. It copied those rows into the first tile of each original expert in a 4 GiB virtual bank, preserving full K and global expert offsets. It checked 32 rows per group for each grouped variant and eight for the matrix-vector kernel, including fused squared ReLU on up. It also checked the first 128 shared columns and all 8,192 merge outputs for both merge variants with fixed branch inputs. All **40,832** regular comparisons matched eager. The interpreter emulates BF16 conversion and increasing-K FP32 dots. Device matrix instructions may reduce in a different order.

**Keep the 13 rounding-sensitive coordinates as separate tests.** At the 12 selected down outputs, direct and lookup agreed with each other and the ordered NumPy reference. Each differed from eager at seven. The matrix-vector path also differed at seven. The shared projection differed at the one selected shared up output. The [substitution check](../../tests/helpers/ergo_layer_impact.py) replaced only these coordinates and ran the remaining CPU arithmetic, separately and together. Each grouped path changed seven normalised values and zero routed sums. The matrix-vector path changed six normalised values and one routed sum. The shared difference changed one activation. All 16,384 merged outputs remained equal in each comparison. This isolates specific differences. It cannot establish exactness for a complete Triton forward.

Two clean-cache builds produced identical manifests for 22 fusion and control kernels and six full-width grouped projections on gfx90a wave64. No register spills or private scratch allocations were reported. Grouped builds emitted matrix instructions and 64-bit address arithmetic. With 16-byte alignment, both up and down used 60 vector registers for lookup and 91 for direct decoding. The unaligned direct builds used 103 and 133. The rolled merge used 168 versus 280 for the explicitly ordered merge. These counts justify comparing candidates later on hardware. They do not measure speed.

## Reproduction

Use the project's test and draft extras. Run from the repository root. Only the explicit fetch option enables network reads. It allows the missing ranges up to the specified budget, verifies each digest before saving and refuses corrupt cached files. Omit the first command if the weights are already staged.

~~~sh
python -B -m cdna2.ergo_slice staging/ergo-layer1-6c3135e --fetch-cap-bytes 558138368
python -B -m cdna2.ergo_slice staging/ergo-layer1-6c3135e
python -B -m pytest --tier cpu -q tests/tiers/cpu/test_ergo_slice.py
python -B -m pytest --tier draft_cpu -q tests/tiers/draft_cpu/test_ergo_layer.py
python -B -m cdna2.ergo_layer staging/ergo-layer1-6c3135e runs/ergo-new/cpu
~~~

For the offline compiler and interpreter, use Linux or WSL with cached Triton 3.9.0 and NumPy. Choose fresh paths for every output. No model runtime or GPU is needed.

~~~bash
export PYTHONPATH=. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TRITON_CACHE_DIR="$PWD/runs/ergo-new/cache"
py=(uv run --offline --no-project --with triton==3.9.0 --with numpy python -B scripts/ergo_layer_check.py)
TRITON_INTERPRET=0 "${py[@]}" compile runs/ergo-new/build
TRITON_INTERPRET=1 "${py[@]}" interpret runs/ergo-new/interpret.json \
  --weights staging/ergo-layer1-6c3135e --cpu runs/ergo-new/cpu
~~~

Return to the original CPU environment for the substitution check.

~~~sh
python -B -m scripts.ergo_layer_impact staging/ergo-layer1-6c3135e runs/ergo-new/cpu runs/ergo-new/interpret.json runs/ergo-new/impact.json
~~~

Local evidence is under `runs/ergo-layer1-1216/` in `verified/`, `repeat/`, `build-verified/`, `interpret-verified.json` and `impact.json`. Keep the weights and replay data outside Git. A future hardware comparison should check the original Tiny Ergo failures and the saved full-width stages before timing. It should preserve the first differing slot and column for both standard tiles and sensitive coordinates.
