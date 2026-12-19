# Mini fused INT8 KV cache on CDNA 2

**19 December review.** Keep BF16 on the production candidate. The new CPU experiments below reopen quantisation for investigation. No compressed cache has passed the device accuracy checks.

## Compressing a frozen prefix

The 18 December paired MI210 diagnostic went beyond the initial admission failure. Both arms scored 10/15 spans and 34/39 answer tokens. INT8 keys and values on the eight full visits changed two answer winners, including a newline instead of Blue, and changed nine of 15 greedy continuations. Eleven answer scores moved by at least 0.10 nats, with a maximum of 0.5763. The CPU group sweep recovered Blue with smaller groups but still changed two winners at each size. This is evidence of numerical sensitivity. It does not isolate a broken store or reader.

**New approach.** Build shared history in BF16 first. Only after a prefix is committed, round selected complete interior pages to INT8 and read them back as BF16. Keep both edges, all private writes, sliding layers, convolution and draft state in BF16. This avoids propagating compression error through later layers during prefill. The [CPU prototype](scripts/mini_frozen_kv.py) copies a cache for independent trials and emulates the conversion. A device implementation needs immutable page ownership, separate representations or explicit cache identity, and fused reads without expanding a second full history.

**Real Mini checkpoint, CPU only.** A 512-token history used 128-token prefill chunks. Positions 64–447 contained all three planted codes and were eligible for conversion. Each branch used a 32-token question plus a forced visible-answer header. BF16, INT8 values, INT8 K and V, and INT8 K and V on the last four full visits all predicted 12/12 code tokens. Maximum answer score drift was below 0.000001 nats. The answers were highly predictable. This small test establishes neither natural generation nor 256K retrieval.

**Sensitivity test.** The separate CPU replay deliberately bypassed the edge exemptions. Otherwise every short prompt would stay entirely BF16. It prefills all but the final prompt token, converts the entire past for the selected visits, then scores the fixed continuation. The results compare each arm with the same split BF16 control.

| Frozen past | Changed winners / 39 | Gaps ≥0.10 nats | Largest gap |
|---|---:|---:|---:|
| BF16 | 0 | 0 | 0 |
| BF16 K, INT8 V | 0 | 6 | 0.7962 |
| INT8 K and V, eight full visits | 0 | 7 | 0.3645 |
| INT8 K and V, last four full visits | 0 | 4 | 0.1618 |

All four scored 9/15 spans and 33/39 tokens. Even BF16 missed Blue with this split. The control is below the admission floor. No arm qualifies. Investigate the prefill boundary on matched device inputs before drawing conclusions about the original failure. Keep the 0.10-nat limit, all 39 winners and the known answer check.

**Speed implications at four readers.** Per full target K/V pair, the unpadded bytes are 512 for BF16, 388 for values-only and 264 for both INT8. If reader time fell in direct proportion to bytes with no conversion cost or uncompressed edges, the [measured-time model](MINI-READERS.md#conditional-estimates) gives 18.4–19.5 tokens/s per reader for values-only and 21.2–22.5 for both. Compressing only four of eight equal-cost full visits saves the same theoretical bytes as values-only. These are optimistic scenarios. The kernels also compute scores and write partials. The model does not predict performance for quantising the other 40 sliding visits or DSpark, which have no corresponding accuracy data.

For the next precision study, cache BF16 at one fixed branch point, compare identical forced prefixes in BF16 before and after cache reuse, then try the last four visits and values-only independently. Include difficult distractors and matched natural stops. Measure page traffic and conversion cost before considering a timing run. The [shared allocator](MINI-V8-SHARED-CPU.md) remains a separate capacity experiment.

**Mixed KV now works in an isolated packed DSpark build on CPU.** The [combined checks](#packed-dspark-and-sampled-decoding) cover greedy and probabilistic proposals, BF16 draft KV, rejection recovery and simulated prefix reuse. [MI210 validation](TASKS.md#fused-int8-kv-cache) is still required for live allocation, graph replay, model quality and speed. The normal [cache adapter](cdna2/cache.py), sealed DSpark queue and serving defaults remain unchanged.

## How it works

The [ordinary builder](scripts/mini_kv_stage.py) derives a second wheel from a verified `mini-parity` control. Its [admission check](cdna2/mini_kv.py) requires an explicit `CDNA2_MINI_INT8_KV=1`, the Mini loop geometry, BF16 model, TP1, a 32-token base block and hybrid cache management. The ordinary pair excludes speculation, cache transfer and per-layer precision overrides.

- **Write.** The K/V programs in the existing convolution prologue clip keys and normalise values, then round to BF16 at the original store boundary. For each token, head and side, compute `max(absmax / 127, 1e-6)` in FP32. Multiply by its reciprocal, round halfway cases away from zero and clamp to [−127, 127]. Skip both data and scale stores for negative slots.
- **Store.** Every 264-byte cell contains 128 signed key bytes, 128 signed value bytes and two aligned FP32 scales at offsets 256 and 260. Page ownership covers both scales. The eight full visits are layers 5 and 23 once each and layers 11 and 17 on each of three passes. All 40 sliding visits and 48 convolution states remain BF16.
- **Read.** The relative-attention kernel loads each scale through the same physical page, token and head strides as its data. It scales INT8 values in FP32 and casts the tile to BF16 before the matrix products. Accumulation stays FP32. There is no separate expansion of the full cache.

## Allocation and prefix reuse

A direct dtype substitution lost the whole capacity benefit to page padding in this layout. With the revised geometry each group contains eight visits. A shared block holds eight pages of the indicated size.

| Layout | Tokens per full / sliding / conv page | Bytes per visit page after padding | Full blocks at 262,144 | Full history |
|---|---|---:|---:|---:|
| BF16 | 32 / 32 / 8 | 131,072 | 8,192 | 8 GiB |
| INT8 with original block sizes | 32 / 32 / 8 | 131,072 | 8,192 | 8 GiB |
| Fused INT8 candidate | 64 / 32 / 8 | 135,168 | 4,096 | 4.125 GiB |

**The projected saving is 3.875 GiB for the full history.** This includes 128 MiB of scales. The candidate adds 4,096 padding bytes to each sliding or convolution page. With a 262,912-token limit and 4,096 tokens in flight, the single-request admission calculation including the window groups and one null block gives 11.82 GiB for BF16 and 8.05 GiB for INT8. This example excludes retained inactive prefixes, weights, workspaces, graph storage and allocator reserves. A fixed memory pool may yield more capacity with little change in reported HBM.

The [CPU layout rehearsal](scripts/mini_kv_layout.py) uses selected functions from the hash-checked vLLM 0.35.0 source with simplified layer descriptors and simulated block hashes. It exercised 96 tensor views across 12 groups in both `LBHNC` and `LBNHC` order, the staged view splitter, misalignment and dtype rejection, page copying, reassignment to BF16, changed suffixes and untouched neighbour blocks. It used eight-token hashes and a retention interval of 16,384.

| Lookup on a 262,656-token prompt | Expected cached tokens |
|---|---:|
| Branch at 262,144, both sites | 262,144 |
| Exact repeat, BF16 with 32-token alignment | 262,624 |
| Exact repeat, INT8 with 64-token alignment | 262,592 |
| INT8 branch one token early, or loss of the last sliding or conv block | 245,760 |
| INT8 full page missing immediately after 65,536 | 65,536 |
| Reset | 0 |

Exact repeats leave at least one token for evaluation and round down to a complete block. Use **changed branches** to compare equal amounts of warm work.

## CPU numerical evidence on 15 December 2026

The [replay](scripts/mini_kv_replay.py) compares the original wheel's cold 32-token BF16 pages to split writes into 64-token INT8 pages. Four synthetic cases have lengths 5, 9, 65 and 129. The masked case tests stores only. Eight more cases use the checked Mini checkpoint's K/V projections and dynamic convolution weights with synthetic hidden inputs, one case per full visit. The harness executes the K/V programs of the combined prologue. Query inputs, biases and gates are synthetic. These are component checks with a CPU rounding shim, without a full model forward pass.

- **Stores.** All 634,880 codes and 4,960 FP32 scales across 310 live token rows agreed byte for byte with independent NumPy encoding of the BF16 stores. The split and cold convolution states matched. Guard pages, padding, skipped slots and already written prefixes survived. Fixtures include zero, tiny and halfway inputs. The interpreter can warn about the unselected inverse-square-root branch on zeros. The selected values must be finite.
- **Reads.** FP32 partials, log masses and 101,376 gated BF16 outputs matched explicit decoding bit for bit. The alternate token-major layout, nonzero head slice and swapped-scale negative control exercise scale addressing. The raw prefill test uses 17 and one query in both request orders, query tiles 4 and 16, and an untouched padding row.
- **Loss against uncompressed BF16.** 81,303 of those gated elements changed, with maximum absolute difference 0.015625. The eight checkpoint-weight cases changed 58,393 of 73,728 elements with maximum 0.013671875. Only forced model scores, retrieval and continuation checks can establish whether this is acceptable.

## CPU findings for GPU tests

**16 December 2026. Test BF16 against fused INT8 keys and values first.** These are the two staged GPU configurations. INT8 offers the largest practical capacity saving among them. If key quantisation hurts retrieval, the first follow-up to implement is BF16 keys with INT8 values. That combination changed the fewest successful synthetic lookups, though page padding erased its projected saving at 256K. Keep BF16 as the serving default pending the [MI210 checks](TASKS.md#fused-int8-kv-cache).

### Long synthetic retrieval and projected capacity

At each length, 64 fresh seeds supplied 4,096 difficult and 4,096 easy lookups on one synthetic 128-dimensional head. Every policy passed the easy set. BF16 solved 3,030 difficult cases at 262,144 rows and 2,166 at 524,288. **Lost / gained** counts BF16 successes that became failures and BF16 failures that became successes on the same queries. No policy showed a clear net change at both lengths. These tests omit model routing, relative bias, gates and downstream layers. Full-model accuracy at both lengths remains unmeasured.

| Keys / values | 256K lost / gained | 512K lost / gained | 256K cache GiB | 512K cache GiB |
|---|---:|---:|---:|---:|
| BF16 / BF16 | 0 / 0 | 0 / 0 | 11.82 | 19.82 |
| BF16 / INT8 | 1 / 1 | 1 / 2 | 11.84 | 17.90 |
| INT8 / INT8 | 18 / 20 | 29 / 43 | 8.05 | 12.18 |
| BF16 / grouped INT4 | 7 / 8 | 19 / 17 | 10.25 | 15.50 |
| BF16 / grouped INT4 with four BF16 outliers | 5 / 7 | 17 / 12 | 10.62 | 16.05 |
| INT8 / grouped INT4 | 19 / 23 | 32 / 43 | 7.81 | 11.81 |

Cache figures project single-request admission with a 512-token turn, 256 output tokens, a 4,096-token scheduler budget, sliding and convolution groups, padding and one null block. Full pages hold 32 tokens for BF16 and 64 for compressed formats. Measure actual HBM and usable capacity separately. With INT8 keys, switching values from INT8 to grouped INT4 saved only 0.24 / 0.37 GiB after padding.

### Short model follow-up · 17 December 2026

The [new CPU comparison](runs/mini-sampling-1217/cache_scores.json) fills the missing INT8 keys and values row in the [15-case study](runs/kv-cpu-pilot/FIVE.md#5-expanded-real-mini-score-test). It emulates the staged format by rounding new keys and values at each full visit and decoding them to BF16. It uses the real Mini weights and a fixed continuation per example. The new BF16 run reproduced all 230 previous position records and the same answer margins.

| Full-attention KV | Exact spans | Correct answer tokens | Changed top choices on answer tokens | Mean answer NLL change | Answer score differences above 0.10 nats |
|---|---:|---:|---:|---:|---:|
| BF16 | 10/15 | 34/39 | 0 | — | — |
| BF16 keys, INT8 values, earlier simulation | 10/15 | 34/39 | 0 | +0.02794 | 9 |
| INT8 keys and values, new simulation | 10/15 | 34/39 | 0 | +0.01540 | 7 |

**The staged format preserved every answer choice in this sample.** Seven answer scores moved by more than 0.10 nats, with a maximum absolute gap of 0.5874. Recheck the label, day and room corrections, JSON object and ID cases on the GPU. Across all 230 positions, mean NLL fell by 0.01464 nats per token. Twelve top choices changed outside the answer spans, including five with BF16 margins above 0.10. The short answers alone do not establish free generation quality, GPU parity or long retrieval.

### What to check on the GPU

- **Layer sensitivity.** On 78 fixed positions from three short Mini texts, quantising only one full visit's values to grouped INT4 changed target log probabilities most at layer 5 and the first pass of layer 11 (mean absolute change 0.0607 and 0.0473 nats). Layer 23 was least sensitive (0.0093). Inspect these zero-based visits first if scores diverge. Grouped INT4 uses an FP16 minimum and step per 32 channels per token and head.
- **Short answer regression.** Repeat the 15 fixed-prefix completions above on both GPU sites and inspect all flagged rows under the [quality rules](TESTING.md#test-levels). The earlier grouped INT4 values experiment matched nine expected spans. Keeping INT8 values at the two sensitive visits restored ten, but the widest visit set the page size, eliminating any extra saving over uniform INT8 values.
- **Replay this raw prompt** with no added special tokens, interpreting `\n` as a newline. `Choose the first colour only. Blue, red, gold.\nAnswer:` BF16 began with ` Blue` and answered “Blue.” With BF16 keys and grouped INT4 values, Mini began a new line and continued “Choose the second colour only.”
- **Defer extra formats.** Preserving four outliers per 128 values cut relative L2 error from 8.94% to 6.18% on 4,992 real vectors. Keeping the latest 16K values in INT8 and converting older ones to INT4 lost 13 and gained 13 at 512K. Neither result established a retrieval advantage. In a separate per-vector scaling test, INT8 gave lower attention score RMSE than FP8 E4M3FN (0.0239 versus 0.0580).

For the [paired GPU run](TESTING.md#mini-kv-precision), start at 4K, then test 256K with matched cold and warm prefixes, early, middle and late targets, plausible distractors and corrections. Record losses and gains separately alongside forced scores and the first greedy divergence. Consider 512K only after 256K passes and capacity is verified.

Local evidence under `runs/kv-cpu-pilot/` includes `README.md`, `INT4.md`, `FIVE.md`, `policy_confirm.json`, `policy_layout.json` and `policy_verify.py`. These files are outside version control.

## Offline gfx90a compilation

The [compiler harness](scripts/mini_kv_fused.py) emitted 13 wave64 objects for the staged candidate and eight for the original control with Triton 3.9.0. The eight comparable BF16 machine-code sections matched exactly, including the sliding path. All three candidate prologue variants report 54 vector registers, no spills and estimated occupancy 6. Both attention matrix products still use BF16. These are compiler estimates for the tested specialisations.

| Query tile | Warps | KV | Vector registers | Scalar / vector spills | Private bytes | Estimated occupancy |
|---:|---:|---|---:|---:|---:|---:|
| 16 | 4 | BF16 | 235 | 22 / 0 | 0 | 2 |
| 16 | 4 | INT8 | 282 | 20 / 0 | 0 | 1 |
| 16 | 8 | BF16 | 193 | 13 / 0 | 0 | 2 |
| 16 | 8 | INT8 | 256 | 14 / 15 | 64 | 2 |
| 4 | 4 | BF16 | 160 | 114 / 0 | 0 | 3 |
| 4 | 4 | INT8 | 315 | 162 / 0 | 0 | 1 |
| 4 | 8 | BF16 | 165 | 44 / 0 | 0 | 3 |
| 4 | 8 | INT8 | 256 | 46 / 47 | 192 | 2 |

The site retains the control's 16-query tile and four warps. Eight warps raise estimated INT8 occupancy but introduce vector spills. The other launch configurations are offline variants for the device comparison. The [earlier separate-plane reader](scripts/mini_kv_probe.py) used different strides and cannot predict these costs.

## Reproduce offline

Use fresh paths, cached dependencies, the pinned vLLM source at `staging/vllm-0.35.0` and the local Mini snapshot. From the checkout with the project build environment and CPU PyTorch available, run the following. The layout step alone needs CPU PyTorch.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
b=runs/mini-kv/rebuild
python -B -m cdna2.stage --offline --profile mini-parity --output "$b/control"
python -B -m scripts.mini_kv_stage "$b" --create
python -B -m scripts.mini_kv_layout "$b" "$b/layout.json"
python -B -m pytest --tier cpu -q tests/tiers/cpu/test_mini_kv*.py
```

From Linux or WSL with the same checkout and environment variables, run the following. Omit `--checkpoint` for the four synthetic cases only.

```bash
TRITON_INTERPRET=0 uv run --offline --no-project --with triton==3.9.0 --with numpy \
  python -B scripts/mini_kv_fused.py "$b" "$b/compile"
TRITON_INTERPRET=1 uv run --offline --no-project --with triton==3.9.0 --with numpy \
  python -B scripts/mini_kv_fused.py "$b" "$b/weights" --checkpoint staging/mini-fcd43a4
python -B -m scripts.mini_kv_stage "$b" --review "$b/compile" "$b/weights" "$b/layout.json"
```

The review requires the checkpoint cases and checks both wheel identities, the staged sources, the harness hashes, all 21 code objects and the eight BF16 comparisons. Rebuild both sites together if the checkout changes. To recheck this run's local evidence from the checkout, use the following.

```bash
b=runs/mini-kv-1215/fused
python -B -m scripts.mini_kv_stage "$b" --review "$b/compile2" "$b/weights2" "$b/layout2.json"
```

## Packed DSpark and sampled decoding

**17 December 2026.** The [joint builder](scripts/mini_dspark_stage.py) creates a BF16 reference and a mixed target from one fresh parity wheel. Both use the packed NVFP4 W13 and W2 projections for full DSpark decode graphs. Capture 8, 16, 24 and 32 verifier rows so that a group of four can shrink. Time only one and four clients. MXFP8 and prefill keep their original dispatch.

The [worker checks](cdna2/mini_kv_dspark.py) require the bundled seven-token draft, standard rejection and the requested sampler. In the mixed wheel only the eight full target visits use INT8. The draft's two sliding caches and one full cache remain BF16. The global KV setting stays BF16 for both wheels. With probabilistic proposals, vLLM allocates a separate BF16 buffer of shape `[4, 7, 200058]` for pre-temperature draft logits. Greedy proposals use no such buffer. Both sample the target at temperature 1 with unrestricted top-p and top-k.

### CPU evidence

The [real-weight replay](scripts/mini_dspark_cpu.py) exercised counting, prose, code and a 61-token prefix straddling both page boundaries. Each cell below covers four 24-token continuations with seed 1217, including the first target sample in each. Counts include only proposals reached by the serial verifier. A rejection contributes a recovered token. A fully accepted block can contribute one bonus token.

| Target KV | Draft sampler | Accepted | Recovered | Bonus | Emitted |
|---|---|---:|---:|---:|---:|
| BF16 | Greedy | 60 | 29 | 3 | 96 |
| Mixed | Greedy | 67 | 22 | 3 | 96 |
| BF16 | Probabilistic | 71 | 17 | 4 | 96 |
| Mixed | Probabilistic | 72 | 16 | 4 | 96 |

Two of four probabilistic continuations changed between caches. This small sample cannot establish accuracy or speed. The CPU target emulates quantisation at each full KV write and stores the restored BF16 vectors. The staged draft uses vLLM's pinned sequential Markov and logit sampling methods with a PyTorch Gumbel draw. An independent verifier checks the full acceptance-plus-residual distribution and advances only committed state. At each initial anchor, all seven proposals matched between one and four lanes. Reordering the four lanes and changing the other anchors preserved the selected lane exactly.

- The [Triton sampling check](scripts/mini_dspark_sample.py) separately exercised the pinned Gumbel cache writer, rejection and resampling kernels on a 29-token vocabulary. Four reordered slots covered 28 forced recoveries and four bonuses at all depths. The CPU interpreter normalises binary memory masks and uses `log(1+x)` for the HIP `log1p` call on widely separated logits. This checks indexing and control flow. Real device random draws and close probability ratios still need validation.
- The [layout probe](scripts/mini_dspark_layout.py) constructed 99 owner views in both layer-major orders. At 256K the full target and draft history including padding took **9 GiB BF16 or 5.15625 GiB mixed**. The latter includes 4.125 GiB for the target and 1.03125 GiB for the padded draft. The mixed planner produced **99 groups versus 12**, since the draft alone needs 32-token full pages. Measure scheduling overhead and total HBM separately. Synthetic lookups hit 262,144 tokens, dropped to 245,760 after a lost local page, and reset to zero. Another 32 input-kernel cases checked slot remapping, rejection masks, positions and seeds. No 256K model forward ran on CPU.
- The [offline compiler and replay](scripts/mini_dspark_kernels.py) produced 23 gfx90a objects with Triton 3.9.0. Both packed projections compiled without spills. All eight corresponding BF16 cache code sections matched. INT8 readers still showed register spills. Twelve CPU replay cases checked the actual staged cache kernels, including projection weights from all eight full visits. All 4,960 scale words and 101,376 gated BF16 output words agreed with explicit encoding and dequantisation.

### Reproduce the combined checks

Use a fresh build directory. Run the first three commands in the controller environment, then the layout and weight checks in the CPU draft environment. The local replay used the optional verified AVX2 library at `runs/dspark-policy-1215/projection.dll` via `--library`. Omit it for the slower portable reference.

```bash
b=runs/mini-dspark-check
python -B -m cdna2.stage --offline --profile mini-parity --output "$b/control"
python -B -m scripts.mini_dspark_stage "$b" --create
python -B -m scripts.mini_dspark_bench "$b" int8 probabilistic --length 262912
python -B -m scripts.mini_dspark_layout "$b" "$b/pages.json"
python -B -m scripts.mini_dspark_cpu "$b" "$b/replay.json" --tokens 24 --seed 1217
```

On Linux with cached Triton 3.9.0 and NumPy, run the following from the repository root. These checks neither start a server nor open a GPU.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
TRITON_INTERPRET=0 uv run --offline --no-project --with triton==3.9.0 --with numpy \
  python -B scripts/mini_dspark_kernels.py "$b" "$b/compile"
TRITON_INTERPRET=1 uv run --offline --no-project --with triton==3.9.0 --with numpy \
  python -B scripts/mini_dspark_kernels.py "$b" "$b/weights" --checkpoint staging/mini-fcd43a4
TRITON_INTERPRET=1 uv run --offline --no-project --with triton==3.9.0 --with numpy \
  python -B scripts/mini_dspark_sample.py "$b/sampling.json"
```

The [benchmark adapter](scripts/mini_dspark_bench.py) prints one verified configuration per invocation. Select `bf16` or `int8`, then `greedy` or `probabilistic`, with length 4096 or 262912. For a separately authorised start, use `--initialize DIR` to create fresh evidence markers. Mount that directory at `/results`, the chosen site at `/opt/cdna2`, Mini at `/model` and the dedicated bundled draft at `/mtp`. Keep all three inputs read-only. Use the printed environment and command. The checkout must stay off the server import path.

The [sampled controller](MINI-STUDY.md) calls `cohorts` and `measure` to bind native streams to observed scheduler phases. Its separate probes cover recovery, shrinking graph batches, target FULL counts, cold and reused scores, TTFT and memory. The BF16-only package verifies its own packed site without opening the mixed build. Both packages have CPU rehearsal evidence only.

## Next MI210 run

**The next run is BF16-only.** The mixed-cache procedure below is retained for a future study. When quantisation testing resumes, start with the ordinary 4K safety check. Preview the ordinary pair offline.

```bash
python -B -m scripts.mini_kv_plan runs/mini-kv-1215/fused 4k-graph
```

Check both sites on the [15 fixed prefixes](#short-model-follow-up--17-december-2026) and verify the live pages, reads, writes and graph replay. A passing mixed cache can challenge BF16 on packed Mini with greedy drafting. Compare samplers only on the short winner. At 256K, compare valid formats directly with the selected sampler on packed DSpark. Use one fresh prefill per format, then reuse it across single and shared turns. Report usable capacity separately from speed.

### Individual phases and release checks

Use the [ordered checklist](TASKS.md#fused-int8-kv-cache) and [quality and timing rules](TESTING.md#mini-kv-precision). The [plan tool](scripts/mini_kv_plan.py) prints paired server arguments and environments without starting a server. Its `early` preview covers the separate ordinary 4K and 256K comparison. Reserve that longer path for diagnosis or qualification. The 256K phase requires an explicit tested scheduler budget.

```bash
python -B -m scripts.mini_kv_plan "$b" early --budget "${TESTED_BUDGET:?}"
python -B -m scripts.mini_kv_plan "$b" 4k-eager
python -B -m scripts.mini_kv_plan "$b" 4k-graph
python -B -m scripts.mini_kv_plan "$b" 256k --budget "${TESTED_BUDGET:?}"
```

For each authorised start use a clean pinned container with the chosen site mounted read-only at `/opt/cdna2`, the verified checkpoint read-only at `/model` and fresh evidence at `/results`. Keep only the selected site on `PYTHONPATH`. The usual checkout-first launcher can shadow the experimental adapter. The ordinary worker checker deliberately requires BF16. Use this separate check on the corresponding captured record, substituting the phase, budget if needed, build and paths.

```bash
python -B -m scripts.mini_kv_plan "$b" 4k-eager --kind int8 \
  --worker "$RESULTS/worker-0.json" --checkpoint staging/mini-fcd43a4
```

The record checks model, passes, precision and installed site identity. Confirm physical allocation, actual launches, graph replay and cache hits independently on hardware. Nothing here enables an unattended GPU start.
