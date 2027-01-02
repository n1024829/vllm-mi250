# Packed KV reads for installed Nano 4K decode

1 January 2027 · [Registered comparison](https://github.com/n1024829/vllm-mi250/issues/520#issuecomment-8283161929) · MI210 qualification pending

[Job 12833](2026-12-29-nano-packed-decode.md) saved 1.164–1.219 seconds on 3,968 + 128 and 44–57 ms on 4,088 + 8. That private worker also used signed panels. This comparison tests whether the decode gain survives with the installed plugin and ordinary QKV prefill. Keep the 128-key rejection. Report short target-only speed and prompt throughput separately under [#104](https://github.com/n1024829/vllm-mi250/issues/104) and [#391](https://github.com/n1024829/vllm-mi250/issues/391).

## Matched workers

Use one MI210, TP1, one scheduler slot, 4,096 context, 512-token chunked prefill, no prefix caching, transfer or MTP. Use the same installed wheel and locked checkpoint in fresh processes. Record the revision, image and wheel hashes, checkpoint and tokenizer, Slurm ID, hardware and contention. Start with only these Nano settings in A.

```sh
export VLLM_CDNA2_NANO_4K=1
export VLLM_CDNA2_NANO_GRAPH_4K=1
export VLLM_CDNA2_NANO_PREFILL_4K=1
export VLLM_CDNA2_NANO_PREFILL_KERNEL=wide16_expert128_qkv
export VLLM_CDNA2_NANO_INDEX=scalar
unset VLLM_CDNA2_NANO_PACKED_DECODE
```

Set only `VLLM_CDNA2_NANO_PACKED_DECODE=1` for B before model construction. No private substitutions. For a one-row decode in the 4,096 bucket, write the new row and select the same 2,048 positions. Read keys from the existing 1,408-token pages and reuse the 2 MiB FP32 scratch for values after the ordered softmax. Keep the original scales, reduction order and BF16 output. Warmup executes a real step. Expect eight packed calls in warmup and eight in capture, followed by graph replay. Narrower buckets, one-row prefill, multi-row work and eager fallback retain their previous dispatch. Unset the switch and rebuild the worker, pages and graphs for rollback.

## Stop conditions and measurements

1. Run [device tests](../../tests/gpu/test_nano_packed_decode_device.py) in the pinned plugin. Require exact live scores, masks, probability bits and BF16 words across lengths, poisoned padding and page remapping. Check captured selections, written bytes and replay through the third page. Retain the 128-key component test only as a control.
2. Check five short controls and both [#377 fixtures](2026-12-31-nano-prefill-benchmark.md) in both arms. Audit actual launch order and scratch, correct first decode, exact residuals, routes, state, selected IDs, attention outputs, top two, generated IDs and stops. Require finite values and chosen-score differences at most 0.10 nat. Exercise width changes, reuse, reset, cancellation, refill and cold rollback. Stop on any broken invariant or unexplained difference.
3. Only then run fresh A1 B1 B2 A2, boundary first, one warmup and three uninstrumented trials per fixture. Require 7 or 127 decode replays in each timed request. Report median and min–max TTFT, prompt and steady decode rates, elapsed time and allocated and reserved peaks.
4. For diagnostic retention require at least 2% higher median steady decode with disjoint faster ranges, no median elapsed regression, at most 5% median TTFT increase and at most 4 MiB more peak allocation in each fixture and order. Remove a losing path. Qualification still requires [#105](https://github.com/n1024829/vllm-mi250/issues/105), [ADR 0002](../decisions/0002-numerical-qualification.md), two fresh clean passes and rollback.
