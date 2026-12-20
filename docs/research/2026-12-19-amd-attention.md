# Mini and Nano attention on gfx90a

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

These experiments use the [pinned vLLM 0.35.0 image](../../src/vllm_cdna2/data/runtime.lock.json). The offline checks exercise Triton 3.9.0 through CPU interpretation and compilation for gfx90a wave64. They establish neither device parity nor speed. Keep the standard Mini parity wheel and Nano scalar scorer as controls.

## Mini mixed batches and relative projection

The wheel builder adapts two changes from [vLLM #71396 at fa0ceafc](https://github.com/vllm-project/vllm/pull/71396/commits/fa0ceafc48214565eaa104add9bc73254f79f9d1). The original patch targets first-generation Inkling. Mini already bounds the visible KV interval, divides verification work among splits and runs 16-query tiles at TP1. MFMA16 and KQ are local experiments. All five candidate wheels keep the locked 64-key partials and their merge order, the sheared bias layout and the original draft path.

| Wheel | Selection and behaviour |
|---|---|
| `control` | Unchanged `mini-parity` build. |
| `flat` | For 2–256 requests, 16-query tiles, three query heads per KV head and head dimension 128, choose a flat grid only if its upper bound is smaller than the rectangular launch. A device prefix sum counts query tiles. Each program searches the offsets to recover the request and tile, skipping empty requests. Physical split indices are unchanged. |
| `projection` | For Mini's 24 query and eight KV heads, use 16×16 BF16 MFMA in the fused prologue from 8,192 token-head rows. Cover 128 output columns at a time below 32,768 rows, then 256. Both divide the shifted 1,280 columns exactly. The 512-token case qualifies and the 256-token case keeps the original launch. |
| `combined` | Enable both selections independently. |
| `mfma16` | Use the same grid policy as `flat` with the original prologue. On both dense and flat Mini target launches, specialize the query and bias strides and force 16×16 BF16 MFMA. Other group sizes and head dimensions keep the original reader. |
| `kq` | Keep the grid and projection policy of `mfma16`. Group rows by head and compute the scores as (K × Qᵀ)ᵀ. Fit short requests in four or eight queries. For longer requests keep 16 queries and also compute the value product as (Vᵀ × Pᵀ)ᵀ, where P holds the BF16 tile probabilities. |

In the 512-row replay, 495 prefill tokens shared the step with 15 single-token decodes and two padding rows. Per KV head the rectangular grid launched 496 programs. The flat grid launched 47, of which 46 had work, plus one metadata launch shared across heads. This counts workgroups only. Near-uniform batches can lose time to the extra launch and search.

### Reproduce Mini offline

Use a fresh directory from the repository root. The stage and compatibility commands use the controller environment. Run the final shell script under Linux or WSL with the cached uv dependencies. Each wheel has a separate `site` directory and manifest.

```bash
set -eu
r=$(mktemp -d runs/mini-attn.XXXXXXXX)
python -B -m cdna2.stage --offline --profile mini-parity --output "$r/control"
python -B -m scripts.mini_attn_stage "$r"
python -B -m scripts.mini_attn_stage "$r" --verify
for arm in control flat projection combined mfma16 kq; do
    python -B -m cdna2.compat staging/vllm-0.35.0 --site "$r/$arm/site"
done
python -B -m pytest --tier cpu -q tests/tiers/cpu/test_mini_attn.py
bash scripts/mini-attn-offline.sh "$r"
```

The offline check compiled 214 gfx90a wave64 objects. These include four prefix sums, six prologues, 60 original readers, 60 MFMA16 readers and 84 KQ readers. The checks cover dense and flat grids, local and global attention, 16/32/64-token pages and two stride layouts. The flat cases cover one, two, four and eight search iterations. See `compile/summary.json` for individual counts and code hashes.

| Reader layout | Scalar spills, original → MFMA16 | VGPRs, original → MFMA16 |
|---|---:|---:|
| Generic dynamic strides | 288–349 → 0 | 257–268 → 157–159 |
| Aligned dynamic strides | 23–24 → 0 | 235–237 → 144–146 |

The specialization takes the actual token and head strides of the clipped queries and sheared bias as compile-time arguments. The offline TP1 fixture uses 3,072 and 128 for queries and 30,720 and 1,280 for bias. Both layouts use aligned base pointers. The aligned case also marks KV and partial-output strides as multiples of 16. Mass and page-table strides stay dynamic. No reader used private scratch or spilled vector registers. The candidate fails the offline check for any scalar spill as well. Static MFMA instructions rose from 48 to 64.

KQ also specializes the key and partial-output strides. The fixture uses interleaved K/V storage with eight KV heads. Shorter query tiles apply only when one tile still holds the whole request. Longer and mixed launches keep the original grid. All 84 KQ objects retained four waves and two dot products with zero scalar or vector spills and zero private scratch.

| Maximum query length | KQ tile | BF16 MFMA shape | Static instructions, MFMA16 → KQ | KQ VGPRs | KQ shared memory |
|---|---:|---|---:|---:|---:|
| 1–4 | 4 | 16×16×16 | 64 → 16 | 102–110 | 16 KiB |
| 5–8 | 8 | 32×32×8 | 64 → 24 | 150–154 | 16 KiB |
| 9 or more | 16 | 32×32×8 | 64 → 32 | 196–210 | 32 KiB |

The KQ labels in this offline report identify the **query tile**. The separate [packed 256K study](2026-12-19-mini-readers.md#reader-instruction-and-spill-comparison) names its two eight-query builds by **matrix shape**. A 32×32×8 MFMA covers twice the multiply-adds of a 16×16×16 MFMA. The 16-query KQ reader also doubles shared memory from 16 to 32 KiB. Check residency and elapsed time on device.

The projection checks verified the generated 16×16 instructions and matched 184,320 BF16 outputs across the two column tiles. Ten reader replays matched FP32 partials, log masses and gated BF16 outputs byte for byte. They include lengths 1, 4, 5, 8 and 9, five mixed batches, empty requests, stale lengths, physical splits and padding. The interpreter emulates dot products in a fixed FP32 order.

### Mini reader device comparison

1. For F8, run `flat` against `mfma16`, then `mfma16` against `kq` in fresh processes from one verified set. Disable projection tuning. Keep 64 keys, four waves and identical grid sizes and splits. Test lengths 1, 4, 5, 8, 9, 16 and 17, uniform 512-token batches and the 495+15 mixed batch with two padding rows. Cover local and full attention, shuffled pages and changed-input graph replay with private tails and empty requests.
2. Capture the actual pinned-runtime code objects and launch parameters. Check `_mfma16_rel_attention_kernel` and `_kq_rel_attention_kernel` on dense requests. For the shared flat kernel name identify the build by site and object hash. Check the tile, MFMA shape and count against the table. Require zero SGPR spills, VGPR spills and private scratch on both tuned readers. Compare partials, log masses and gated outputs before timing. Investigate any difference in rounding or ownership.
3. Hold prompts, seeds and cache state fixed. Apply the [model gates](../guides/testing.md) and stop on changed greedy output or dispatch. Time unprofiled prefill, TTFT and decode, then profile the prefix and reader separately. Record occupancy, shared memory, HBM and compilation cost for each stride specialization. Repeat promising pairs in reverse order. Run the [256K shared-prefix comparison](2026-12-19-mini-readers.md#reader-instruction-and-spill-comparison) in its own packed build.

For the original grid and projection experiments, test `flat` and `projection` independently against `control` with the [architecture and model gates](../guides/testing.md). Include uneven 512-token batches, uniform batches, short and long prefills, and changed-input graph replay. Confirm actual kernel selection. Compare greedy tokens and stops, log probabilities, time to first token, decode throughput and peak HBM. Profile the prefix launch separately. Check projection rounding on device before using the combined wheel.

## Nano sparse scoring

The [Nano scorer](../../src/vllm_cdna2/models/mistral5_nano/ops.py) adapts the paged logits and exact finite E4M3FN widening from [vLLM #71374 at 176048b7](https://github.com/vllm-project/vllm/pull/71374/commits/176048b79377385d6e00b48bc82db33e6f100b9a). Nano has four index heads. The new kernel pads the remaining twelve MFMA lanes with zeros and restores the FP16 scale before the dot product. It uses an FP32 accumulator, per-query causal bounds, 64-bit page offsets and a masked tail. The [existing selection code](../../src/vllm_cdna2/models/mistral5_nano/sparse.py) keeps the 4,096-position workspace and stable chronological top-2,048 tie break.

Follow the [Nano offline instructions](2026-12-19-nano-implementation.md#reproduce-offline) to rebuild a probe from this source. The older archived probe predates the new kernel. The new probe reports the selected index implementation. In the unpacked probe, after the usual ROCm setup, compare the two commands in fresh processes.

```bash
CDNA2_NANO_INDEX=scalar python -B probe.py --rocm
CDNA2_NANO_INDEX=mfma python -B probe.py --rocm
```

The default is `scalar`. Both GPU paths are bypassed for contexts up to 2,048 positions. CPU replay always uses the reference. The offline compiler emitted FP16 matrix instructions for all six page sizes with 32 positions per program and eight waves. All 39 compiled variants passed the spill and scratch checks. The interpreter checked 254 finite FP8 patterns, shuffled pages, ragged and padded requests, nonzero offsets, tail guards and both 2,054-position projections. Both scorers matched the reference order for all 2,048 selected IDs in both fixtures.

Measure index scoring and end-to-end selection separately. Include sort and merge overhead, near-ties around the cutoff, changed suffixes and long contexts. The [MI250 collective plan](2026-12-19-review-runbook.md#mi200-custom-all-reduce-after-the-stock-comparison) remains a separate experiment.
