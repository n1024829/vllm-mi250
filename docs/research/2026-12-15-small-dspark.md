# Inkling 2 Small DSpark on CPU

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

**Both corrected CPU paths matched the unsharded calculation on 42 of 42 proposals and every recorded tensor value.** The [numerical investigation](2026-12-15-small-dspark.md#numerical-investigation) retains the original disagreements. Its ordered reduction is a diagnostic for the tested CPU, with a serial dependency between simulated ranks.

On 14 December 2026 the [weighted replay](../../src/vllm_cdna2/models/inkling2_small/small_dspark_cpu.py) consumed all 84 BF16 tensors from the [Small draft](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c). The 3,423,429,800-byte file passed SHA-256, header, dtype, shape, extent and finite-value checks. The [downloader](../../src/vllm_cdna2/models/inkling2/cpu_drafts.py) keeps the draft separate from the 24 target shards.

## Seven proposals over eight ranks

The draft uses the target's features, normalised anchor embedding and language model head. This experiment substitutes deterministic synthetic values for those three inputs, including a dense BF16 readout with all 201,024 rows. The pinned non-looped forward ran with in-place marker updates to check that it clones the partial blocks at visits 5, 11, 17, 23, 29, 35 and 41 and appends the final norm at 48. Five draft layers mix these eight features independently. The eight-position query block contains the anchor and seven mask positions.

Three paths evaluated the same operands. The first uses the [unmerged PyTorch equations](../../src/vllm_cdna2/models/inkling2/dspark_cpu.py). The second uses the [stock plugin classes with CPU primitives](../../src/vllm_cdna2/models/inkling2/dspark_emulate.py). The third splits weights over eight simulated ranks, each with one KV head and six query heads. It casts each attention and MLP partial to BF16, sums the eight partials in FP32 and casts again. All paths use the folded Markov head from the CPU emulator. An independent FP64 calculation checked 24 folded rows covering both ends of every shard.

| Context rows | Stock versus unmerged IDs | Simulated TP8 versus unmerged IDs | Largest TP8 hidden difference versus unmerged |
|---:|---:|---:|---:|
| 9 | 7/7 | 7/7 | 0.375 |
| 33 | 7/7 | 7/7 | 0.53125 |
| 1,025 | 7/7 | 7/7 | 0.46875 |

The [reduced five-layer test](../../tests/draft_cpu/test_small_dspark_cpu.py) is a counterexample to generalising the ID agreement. At the fifth proposal, the TP8 path tied tokens 5 and 10 at 4.9375. The unsharded calculation gave token 10 a score of 4.96875 and chose it. Confining each output row to one contributing rank restored exact hidden values and seven matching IDs. The tests also exercise all eight accepted-prefix lengths, corrections and the all-accepted bonus over three steps with synthetic target decisions. Real acceptance rates require the complete target.

## Numerical investigation

The [controlled replay](../../src/vllm_cdna2/models/inkling2_small/small_dspark_numerics.py) uses the unmodified [unsharded equations](../../src/vllm_cdna2/models/inkling2/dspark_cpu.py) as the comparison. It first checks the original proposal IDs and every original per-stage maximum against the saved three-case report. A second feature seed, 20261214, keeps the same seed-815 synthetic embedding and readout. All cases consume the same verified draft. No target model or GPU was used.

| Feature seed | Context rows | Original staged IDs matching | Original TP8 IDs matching | Original TP8 max hidden error | Corrected IDs on each path | Corrected max trace error |
|---|---:|---:|---:|---:|---:|---:|
| 815 | 9 | 7 | 7 | 0.375 | 7 | 0 |
| 815 | 33 | 7 | 7 | 0.53125 | 7 | 0 |
| 815 | 1,025 | 7 | 7 | 0.46875 | 7 | 0 |
| 20261214 | 17 | 7 | 7 | 0.1875 | 7 | 0 |
| 20261214 | 1,024 | 6 | 6 | 0.203125 | 7 | 0 |
| 20261214 | 1,026 | 7 | 5 | 0.25 | 7 | 0 |

At 1,024 rows both original paths chose 168865 at step seven, where the unsharded calculation chose 123041. At 1,026 the original TP8 path chose 19300 and 199090 for the last two tokens, where the reference chose 8020 and 45491. The second step also depends on the first choice. All 88,952,320 values compared per corrected path matched exactly. The trace covers the input embedding, five feature mixtures, five rotated key arrays, final hidden rows, recurrent features and all seven states. It does not include every intermediate or every vocabulary score.

### Which operations matter

1. **Partial projection sums.** On the reduced seed-911 case, keeping either attention output or MLP down partials in FP32 restored the fifth ID. Keeping both in FP32 also restored all traced values there. On the three original full-width cases the same change left maximum hidden errors of 0.25, 0.375 and 0.15625. On fresh inputs it still missed one ID at 1,024 and one at 1,026. One FP32 sum per rank still changes the addition order.
2. **CPU dot order.** At the 6,144 and 18,432 input widths, the TP8 diagnostic carries 64 unfinished FP32 sums across contiguous rank boundaries. After the last rank it adds halves at distances 32, 16 and 8 and sums lanes 0 through 7 in order before casting to BF16. The cancellation probe placed two large opposite terms and a unit at 2,588 arrangements per width. The new order matched the local BF16 linear operation for all 5,176. This needs 64 FP32 words per output across each boundary and serialises the ranks. It is unsuitable as a drop-in replacement for an all-reduce.
3. **Rotary angles and attention.** The staged emulator computed a reciprocal of a positive power. The reference and TP8 use a negative exponent. Even rounded keys differed before the first attention at 33 and 1,025 rows. Aligning the table and evaluating masked FP32 batched products and softmax over the complete axis removed the staged hidden differences. The TP8 calculation used the same masked attention independently on each rank with the carried sums. The stock CPU primitive uses cropped SDPA. Keeping the original table or the original attention in isolation still left hidden differences.
4. **Markov projection.** With hidden states aligned, splitting the FP32 regression into a precomputed context and a recurrent projection still changed 16 state values at length 9 and 17 at length 1,025. Their maximum error was 0.00390625. Applying the full projection once per step before the BF16 gate removed those differences. The staged diagnostic reruns its own recurrent head from its own corrected hidden states.

The separate reduced sweep used 128 fresh weight and input seeds from 2000 through 2127 across lengths 1, 4, 5, 6, 15, 16, 17 and 33. Original TP8 changed eight of 896 decisions and at least one trace value on all 128 cases. FP32 partials alone recovered every decision but left five differing traces. The aligned calculation had zero differing decisions or traces. The reduced cases, like the full-width runs, establish CPU agreement only. The summation order is specific to the observed Windows PyTorch 2.15.0 AVX2 implementation. The original plugin, serving settings and device collectives are unchanged.

## Compact greedy selection

The [experimental kernels](../../src/vllm_cdna2/models/inkling2_small/small_dspark_ops.py) keep the original BF16 softcap. Each rank reduces its 25,128 scores to an FP32 score and a global int32 ID. The last rank has 24,162 valid scores. NaNs count as negative infinity and the lowest valid ID wins ties, including all-invalid-score rows. The all-gather result per request per proposal falls from **402,048 to 64 bytes**. This is a logical size calculation. The number of collectives, transport costs and extra kernel launches still matter. Restrict the experiment to greedy selection without stored draft logits.

The compact selection agreed with the full gather on 144 synthetic rows and all 21 weighted proposals. Triton interpretation covered 16 rows in two rank orders, with ties, NaNs and poisoned vocabulary padding. The Small-specific offline probe checked the eight-tap mixture and 16 local and global attention cases on shuffled pages. Maximum absolute errors were 7.34 × 10⁻⁷ for mixing and 4.77 × 10⁻⁷ for attention. Empty masked splits produced a log2(0) warning. All combined outputs were finite. Interpreter buffers were FP32.

Offline Triton 3.9.0 compilation produced 31 gfx90a objects. The three selection kernels used 10, 7 and 6 vector registers with no reported spills. For attention, moving from 64-key tiles at four warps to 32-key tiles at eight warps reduced reported scalar register spills from 149–166 to 44–52. Combining 16 splits per iteration at two warps reported zero spills compared with 113 for 64 at one warp. Recheck device rounding and actual performance before changing any launch settings. The deployed plugin remains unchanged.

## 256K cache and rollback

The [cache study](../../src/vllm_cdna2/models/inkling2_small/small_dspark_cache.py) reuses the [ordinary Small layout](2026-12-13-small-256k.md). Two independent TP8 replicas divide 4, 6 or 8 clients evenly. Each request reserves 262,144 prompt positions and 8,192 output positions. Prefix sharing is disabled. The pinned vLLM grouping function ran on mock policies assuming compatible 128 KiB layer pages. Adding the draft changes the counts to nine full, 44 sliding and 48 convolution layers. The largest group grows from eight to nine layers, increasing each pool block from 1 MiB to 1.125 MiB.

The estimates include 45.48 GiB of text weights, 546,202,128 bytes for the draft and derived head, one capture buffer and a null block per die. The conservative simulation adds eight lookahead slots to the ordinary in-flight allowance for recycling windows. This adds 17 blocks per request. The report keeps the original stock cap separately. Synchronous scheduling has one in-flight chunk and asynchronous scheduling has two.

| Total clients | Sync 256 total GiB | Sync 512 total GiB | Async 512 total GiB | Sync 512 spare GiB | Async 512 spare GiB |
|---:|---:|---:|---:|---:|---:|
| 4 | 49.30 | 50.17 | 51.88 | 8.71 | 7.00 |
| 6 | 50.95 | 52.25 | 54.81 | 6.63 | 4.07 |
| 8 | 52.59 | 54.32 | 57.74 | 4.56 | 1.14 |

Spare capacity uses 92% of 64 GiB per die. It must still absorb temporary copies, extra buffers, collectives, workspaces, allocator overhead and fragmentation. Start any future device study with four total clients, synchronous 512 and the ordinary baseline first. The eight-client asynchronous case has little margin.

All twelve simulations completed. They rotated prompt chunks, cycled through zero to seven accepted proposals and checked every rejected position was rewritten before reuse. At four clients per replica this covered 25,490 rejected positions and 433,330 rewrites across target and draft group tags per simulation. The simulated admission rule rejected one block below its allowance. The model tracks block ownership and recent synthetic row tags. Its asynchronous setting changes the reclamation lag. It cannot establish live scheduling, inter-rank synchronisation or throughput.

## Reproduce

Use the repository root and fresh paths. The controller needs the test dependencies. The weighted replay uses the draft dependencies. This PC used CPU PyTorch 2.15.0 with four threads in `staging/dflash-cpu`. Only the first command requests network access. Omit `--download` to require a verified local draft. See [Small preparation](2026-12-13-small-256k.md) for the pinned headers and stock site.

```sh
export PYTHONPATH=.
r=runs/small-dspark-recheck
python -m cdna2.cpu_drafts small staging/small-dspark-885d78b --download
python -m cdna2.small_dspark_cpu staging/small-dspark-885d78b staging/small-tp8-ready/site "$r/weighted.json"
python -m cdna2.small_dspark_numerics staging/small-dspark-885d78b staging/small-tp8-ready/site "$r/verified.json" --baseline "$r/weighted.json"
python scripts/small_dspark_orders.py "$r/orders.json"
python -m cdna2.small_dspark_cache runs/small-256k-prep/headers "$r/cache.json"
python -m pytest --tier cpu -q tests/tiers/cpu/test_small_dspark_cache.py
python -m pytest --tier draft_cpu -q tests/tiers/draft_cpu/test_small_dspark_cpu.py
```

For Linux or WSL with cached Triton and NumPy, keep the same working directory and variables.

```sh
TRITON_INTERPRET=0 uv run --offline --no-project --with triton==3.9.0 --with numpy python scripts/small_dspark_triton.py staging/vllm-0.35.0 staging/small-tp8-ready/site "$r/gfx90a-final"
TRITON_INTERPRET=1 uv run --offline --no-project --with triton==3.9.0 --with numpy python scripts/small_dspark_triton.py staging/vllm-0.35.0 staging/small-tp8-ready/site "$r/interpret-final"
```

Local evidence is under `runs/small-dspark-cpu-20261214` and `runs/small-dspark-numerics-20261214`. The [expert fusion experiment](2026-12-15-small-fusion.md) uses its own isolated source and test fixtures. Neither experiment registers a Small serving profile.
