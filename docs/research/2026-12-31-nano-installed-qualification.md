# Combined Nano short graph qualification on MI210

31 December 2026 UTC · [Issue #315](https://github.com/n1024829/vllm-mi250/issues/315)

**Hold qualification.** In job 13201 the installed worker took 3.99 ms longer on English and 2.60 ms longer on code in the first order. Both elapsed medians improved in the reverse order. The gate requires every elapsed median to be no higher than its matched experimental control. Stop after the first failed pass. Keep the 27.94 tokens/s result experimental and the [original short graph](2026-12-29-nano-target-baseline.md) available for rollback.

## Measurements

These are failed qualification data. Do not pool orders or infer a repeatable slowdown. Use one MI210 at TP1, four logical CPUs and one active request. No visible allocation overlapped on the node. Follow the [short benchmark](2026-12-29-nano-target-baseline.md) with six English and seven code input tokens, 64 greedy outputs and EOS enabled. Exclude one scored warm-up then run three unscored trials per input. Divide 63 by time from first to last token. Report medians (minimum–maximum) and maximum allocated and reserved MiB.

| Input | Worker | Decode tokens/s | TTFT ms | Elapsed ms | Peak MiB | Reserved MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| english | H1 | 28.017 (28.015–28.019) | 198.638 (198.459–199.001) | 2447.487 (2447.155–2447.532) | 57668.050 | 57816.000 |
| english | I1 | 27.967 (27.964–27.973) | 198.785 (198.723–198.830) | 2451.473 (2451.034–2451.660) | 57667.986 | 57816.000 |
| english | I2 | 28.027 (28.026–28.028) | 198.479 (198.283–198.572) | 2446.459 (2446.088–2446.492) | 57667.986 | 57816.000 |
| english | H2 | 27.996 (27.994–28.000) | 198.707 (198.606–198.824) | 2449.209 (2448.622–2449.216) | 57668.050 | 57816.000 |
| code | H1 | 28.021 (28.018–28.024) | 230.201 (230.140–230.385) | 2478.711 (2478.268–2478.769) | 57668.056 | 57816.000 |
| code | I1 | 27.987 (27.985–27.988) | 230.135 (230.102–230.325) | 2481.310 (2481.193–2481.395) | 57667.992 | 57816.000 |
| code | I2 | 28.044 (28.039–28.048) | 229.886 (229.680–229.919) | 2476.215 (2476.126–2476.772) | 57667.992 | 57816.000 |
| code | H2 | 27.990 (27.988–27.992) | 230.241 (230.233–230.568) | 2481.228 (2481.049–2481.251) | 57668.056 | 57816.000 |

All four comparisons met the other gates of at least 99% of matched decode, at most 5% longer median TTFT and at most 1 MiB extra peak allocation. The installed peak was 66,560 bytes lower throughout.

## Correctness and recovery

Start fresh H1, I1, I2, H2 and rollback workers. H reproduces [job 12943](2026-12-30-nano-router-fold.md) with the signed panels, residual pairing, ordered expert stream and folded router. Verify binary and weight identity, ordered route IDs and gains, expert words, recurrent state and the two 139-step histories before timing. I runs the [installed fold profile](2026-12-31-nano-installed-fold.md) without script imports or model patches. Verify 80 panels, 72 paired writes, 101 reads, 28 routed layers and 56 expert projections. The scored token, chosen-score, top-two and length-stop records matched. Run the five short controls before and after each worker.

In each installed worker run both isolated prompts. Cancel each prompt after three outputs, immediately refill with the other input without clearing state, then compare against its isolated run. The two-batch asynchronous scheduler had already executed three head replays when three tokens were delivered. Counters did not advance on abort. Both directions preserved graph identity, output and all 88 live state slices, including recurrent and sparse storage. The reserved neighbors were unchanged. A fresh worker with short graph mode `1` passed the same checks and restored the original dispatch.

## Reproduction limits

Use checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` and runtime image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`. Build separately from the experimental integration `7eb80b69fb6d8d3aebf5b0eab5eebd60edbc33e7` and installed revision `fd262e0c651bb5890f8b7864efc8dd059209c8f1`. Wheel SHA-256 values follow.

- Experimental `5f5e2db6cc531ade7df5de8737cce3c1bbcc1f54b3d4a115b7c1fe8ae7a7dc14`
- Installed `87156dc6de257b7d1cdfc4643a9900cfedc5799c7cacd0a5cedc99e059a29129`

Use the benchmark settings above and the pinned image dependencies. From each clean checkout build its wheel separately. Set the profile before creating each worker.

```bash
export SOURCE_DATE_EPOCH=1782900000 HSA_OVERRIDE_CPU_AFFINITY_DEBUG=0
python -m pip wheel --no-deps --no-cache-dir --no-build-isolation -w dist .
export VLLM_CDNA2_NANO_4K=1 VLLM_CDNA2_NANO_GRAPH_4K=1 VLLM_CDNA2_NANO_PREFILL_4K=1
export VLLM_CDNA2_NANO_CONV_SILU=1 VLLM_CDNA2_NANO_GATED_RMS=1
export VLLM_CDNA2_NANO_FUSED_ROUTER=1 VLLM_CDNA2_NANO_VOCAB_HEAD=cached_fp32
export VLLM_CDNA2_NANO_SHORT_GRAPH=fold
```

H and rollback start from mode `1`. Only H adds the experimental wrappers from 12943. The exact paired launcher and raw receipts remain private. The commands reproduce the build and flags only.

Job 13199 stopped before model loading because the affinity variable was missing. Job 13200 failed the historical assembly digest check and exposed a synchronous replay assumption in the rollback observer. Restoring the historical build and import paths reproduced the original hashes. The revised observer requires the queued replay before cancellation and none during cancellation. The numerical, dispatch and performance limits stayed fixed.
