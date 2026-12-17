# Mini fused INT8 KV cache on CDNA 2

**An isolated ordinary Mini TP1 wheel now writes and reads INT8 full-attention pages.** The CPU checks cover the staged kernels, physical page views and prefix lookup. [MI210 validation](TASKS.md#fused-int8-kv-cache) is still required for actual allocation, model quality and speed. The normal [cache adapter](cdna2/cache.py), DSpark queue and serving defaults remain unchanged.

## How it works

The [builder](scripts/mini_kv_stage.py) derives a second wheel from a verified `mini-parity` control. The [admission check](cdna2/mini_kv.py) requires an explicit `CDNA2_MINI_INT8_KV=1`, the Mini loop geometry, BF16 model, TP1, a 32-token base block and hybrid cache management. Speculation, cache transfer and per-layer precision overrides are excluded.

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

### What to check on the GPU

- **Layer sensitivity.** On 78 fixed positions from three short Mini texts, quantising only one full visit's values to grouped INT4 changed target log probabilities most at layer 5 and the first pass of layer 11 (mean absolute change 0.0607 and 0.0473 nats). Layer 23 was least sensitive (0.0093). Inspect these zero-based visits first if scores diverge. Grouped INT4 uses an FP16 minimum and step per 32 channels per token and head.
- **Short answer regression.** On 15 separate fixed-prefix completions, BF16 and BF16 keys with INT8 values each matched 10 expected spans. With BF16 keys, grouped INT4 values matched 9. Keeping INT8 values at the two sensitive visits restored 10, but the widest visit set the page size, eliminating any extra saving over uniform INT8 values. Every compressed variant tested had some answer score gaps above 0.10 nats. All-INT8 was absent from this set. Apply the [quality gates](TESTING.md#test-levels) to the staged pair.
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

## Next MI210 run

Use the [ordered checklist](TASKS.md#fused-int8-kv-cache) and [quality and timing rules](TESTING.md#mini-kv-precision). The [plan tool](scripts/mini_kv_plan.py) prints paired server arguments and environments without starting a server. The 256K phase requires an explicit tested scheduler budget.

```bash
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
