# Reusing Mini’s CDNA2 expert kernels in Small and Ergo

> Historical study. Commands and paths refer to the frozen pre-migration-2026-12-19 checkout.

15 December 2026 · Review of the local checkout through `a4c4126` and the in-progress Mini verifier

The follow-up [shared backend and desktop test report](2026-12-18-packed-experts.md) covers the standalone kernel, CPU model checks and first MI210 comparison.

**Start with Inkling 2 Small on one gfx90a device, testing one expert projection at a time.** Its 40 NVFP4 and eight MXFP8 layers exercise both Mini formats. The new offline replay also shows a way to reuse parts of both loaders for native Ergo MXFP4. Keep Ergo at component level until its device arithmetic matches the reference. No serving defaults, plugin sources or model locks changed in this review.

## What transfers today

| Area | Evidence | Remaining gap |
|---|---|---|
| Mini | The fixed MI210 profile attributed 21.9% of ordinary and 43.9% of DSpark kernel time to grouped expert multiplication. On two fixed prompts [Fusion A](2026-12-15-mini-fusion.md#combined-dspark-diagnostic) raised paired decode speed by 7.38% ordinary and 4.43% with DSpark. | The 12-prompt DSpark result compares against ordinary Mini. It does not measure the incremental gain from fusion. These timings cannot predict Small or Ergo speed. |
| Small | Both Inkling models use [the same grouped projection](../../src/vllm_cdna2/models/inkling2/backend/ops/cdna2.py) and [activation recipes](../../src/vllm_cdna2/models/inkling2/precision.py). The [Small experiment](2026-12-15-small-fusion.md) reused Mini’s activation and sum logic across 96 simulated rank cases. A prior MI210 run passed 35 synthetic checks per format. | Staging selects the tuned loader only for 128 local experts and 2,304 outputs. Small has 48 local experts and 4,608 outputs at TP8. Its standalone fusion still uses stock W2. No live eight-rank comparison has passed. |
| Native Ergo | The [locked layout](../../src/vllm_cdna2/layouts.py) uses E2M1 values like NVFP4, with one E8M0 scale per 32 values like MXFP8. A synthetic MI210 screen passed 65 checks. | [Tiny Ergo on MI210](2026-12-13-tiny-ergo.md#mi210-replay-on-13-december-2026) had 120 differing final MLP values. Substituting the CPU shared branch left three. The [corrected interpreter](2026-12-15-ergo-exact.md) matched 676,096 BF16 words on 139 selected rows at width 128. Full width is 8,192. The pinned runtime has no Ergo target. |
| Draft models | [Small](2026-12-15-small-dspark.md) recovered 42/42 proposals with ordered CPU arithmetic. [Ergo](2026-12-15-ergo-dspark.md) recovered both synthetic fixtures with compensated attention. | Real draft weights used synthetic target inputs. Acceptance, collective rounding and end-to-end gains remain unknown. Measure ordinary decoding first. |

## New test on checkpoint samples

The CPU replay runs the measured Mini Triton loader directly at each projection’s dimensions. It compares the raw 16-bit matrix inputs against [independent scalar decoding](../../src/vllm_cdna2/kernels/common/reference/reference.py), then checks eight one-hot probes per row and untouched output slots. The MXFP4 experiment combines Mini’s nibble decoder with MXFP8 scale handling, retaining BF16 matrix inputs. The [new packed verifier](2026-12-17-mini-verifier.md) runs separately on Small NVFP4.

| Checkpoint and sample | Complete rows | Decoded values | Result |
|---|---:|---:|---|
| Small layer 0 NVFP4 | 84 | 258,048 | Exact with control, Mini lookup and packed verifier |
| Small layer 40 MXFP8 | 42 | 129,024 | Exact with control and Mini lookup |
| Ergo layer 1 MXFP4 | 48 | 262,144 | Exact with direct and lookup decoders in the experimental path |
| Small-MXFP8 layer 0, archived | 42 | 129,024 | Exact with control and Mini lookup |
| Ergo-mxfp8 layer 1, archived | 24 | 131,072 | Exact with control and Mini lookup |

The active sample set accounts for **649,216 values on 174 rows**. The five-source archive includes those same samples. Counting each row once gives **909,312 values and 1,920 output probes on 240 rows**. The two MXFP8-only variants were removed from the active locks in `948da96`. Their archived samples are useful independent layout checks. They have no current serving profile here.

All rows belong to expert zero. The replay neutralises NVFP4 outer scaling to isolate unpacking, uses an emulated dot and BF16 conversion, and forces each loader explicitly. It cannot validate dense device accumulation, production dispatch, real activation quantisation, multi-rank reduction or throughput.

### Offline compilation

Triton 3.9.0 compiled 22 cases with 18 distinct executable hashes for gfx90a wave64. All used matrix instructions and reported zero register spills and scratch operations. Both arms used two warps and 16-byte pointer alignment. Small’s stock launch uses four warps. These counts describe the compiled code only.

| Projection | Control → Mini lookup, vector registers | Further candidate |
|---|---:|---|
| Small NVFP4 | 149 → 79 | Packed verifier used 78. Static vector instructions fell from 636 to 361 for W13 and 624 to 349 for W2 versus lookup at the same K tile of 128. |
| Small and archived Ergo MXFP8 | 77 → 60 | Keep the 64-wide K tile as a separate baseline. |
| Native Ergo MXFP4 | 91 → 60 | Both arms use the experimental grouped path. Compare against Ergo’s existing routed kernel on device. |

## Recommended test order

1. **One MI210, component checks.** Repeat the [existing architecture screen](2026-12-19-review-runbook.md#small-and-ergo) as a control. Add a separate device comparison for Small stock, Mini lookup and NVFP4 packed. Check W13 and W2 independently for ordinary decode, 8/16 verification positions and prefill. Exercise first and last local experts, skewed and empty ranks, real scales, alignment, denormals, padding and fallback. Compare dense operands, maxima and BF16 results before timing. Record actual dispatch and useful rows per expert. The existing screen alone never selects these new candidates.
2. **Small fusion and Ergo correctness.** Test Small Fusion A alone against the same loader. Measure its local sum separately. For Ergo, replay the corrected shared projection and RMS merge on the original seven cases and held-out rows, recording first differing coordinates. Then test full widths with 64-bit expert offsets. Keep squared ReLU, shared experts and per-branch RMS in the Ergo adapter.
3. **Small TP8, one replica first.** The 24 verified headers describe 390,056,654,720 target bytes. Estimated text weights are 45.48 GiB per die before cache and runtime costs. The [4K test](../../tests/model/test_small_checkpoint.py) checks headers and extents only. Run `python -m cdna2.small_weights --verify "$INKLING2_CHECKPOINT"` on the complete snapshot before that test. The long-context launcher already performs this check. Confirm placement, transport, all eight ranks, peak memory, exact solo/mixed token IDs and log-probability differences below 0.10. Verify local results and the real all-reduce before trying [two replicas or 256K](2026-12-13-small-256k.md).
4. **Broader reuse.** Share packed reads, value decoding, block scales, grouped multiplication and the test oracle. Select tuned launches using verified format, layout, alignment, dimensions and local routing counts. Keep activation recipes, outer scales, routing, merge order and collectives explicit for each model. Retain a known-good fallback for unsupported shapes. Use a verified weight sample and independent full-layer reference before adding any new model to dispatch.

## Reproduce offline

The local runs passed 982 CPU tests plus three subtests and 126 draft CPU tests. All nine tiny Inkling files and 24 Small headers verified. The full Small payload was unavailable. The commands below use Linux or WSL, cached Triton and NumPy, an existing [verified sample pack](2026-12-17-readiness.md#small-and-ergo-before-rental) and fresh output paths.

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
r=runs/expert-review-recheck
export TRITON_CACHE_DIR="$PWD/$r/cache"
runner=(uv run --offline --no-project --with triton==3.9.0 --with numpy python -B scripts/expert_loader_replay.py)
TRITON_INTERPRET=1 "${runner[@]}" staging/official-prefixes "$r/native.json"
TRITON_INTERPRET=0 "${runner[@]}" staging/official-prefixes "$r/native-gfx90a.json" --compile
```

For the extended run, use the archived pack and Git object `199135c` for its three JSON locks. The optional `--verifier` switch also needs the local `cdna2/verifier.py` experiment.

```bash
pack=staging/official-prefixes-53ce4efc
TRITON_INTERPRET=1 "${runner[@]}" "$pack" "$r/extended.json" --historical --verifier
TRITON_INTERPRET=0 "${runner[@]}" "$pack" "$r/extended-gfx90a.json" --historical --verifier --compile
```

Local reports are in `runs/expert-review-1215/` under `native-final.json`, `with-verifier.json` and `with-verifier-gfx90a.json`. Historical device evidence is in `runs/wiline-mi210-20261213T1415Z-dev/ledger.md` and `runs/wiline-mi210-20261214T200755Z-native/b0/study-final.json`. These files stay outside Git.
