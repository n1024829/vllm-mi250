# Ordered masked softmax in Nano 4K prefill

1 January 2027 · [Registered comparison](https://github.com/n1024829/vllm-mi250/issues/524#issuecomment-8283627885) · MI210 checks pending

The [profile](2026-12-31-nano-conv-profile.md) measured 2.064–2.145 seconds in attention, including selection. Softmax accounts for only part of that interval. [Job 13051](2026-12-31-nano-packed-softmax.md) tested one-row decode. Its improvement cannot predict prefill savings. Keep the failed short-prompt result from 12711.

## Experiment

Follow the [4K benchmark](2026-12-31-nano-prefill-benchmark.md) on one MI210, TP1, one request, 4096 context and 512 scheduled tokens. Record the revision, image and installed wheel hashes, runtime, hardware, contention, checkpoint, tokenizer and fixture hashes. Use scalar selection, chunked prefill, no prefix reuse, transfer or MTP. Keep other experiments and private substitutions off.

```sh
export VLLM_CDNA2_NANO_4K=1
export VLLM_CDNA2_NANO_GRAPH_4K=1
export VLLM_CDNA2_NANO_PREFILL_4K=1
export VLLM_CDNA2_NANO_PREFILL_KERNEL=wide16_expert128_qkv
unset VLLM_CDNA2_NANO_PREFILL_SOFTMAX
```

A uses the vector implementation. For B set only `VLLM_CDNA2_NANO_PREFILL_SOFTMAX=1` before model construction. Replace masked normalization between the existing score and value products only for uncaptured 17–512 row batches at the 2048-key bucket. A one-row remainder of a 64-row slice still belongs to prefill. Keep shorter buckets, batches through 16 rows, graph calls and decode unchanged. For rollback unset the switch and restart with fresh caches and graphs.

## Stop conditions

1. Run the [device tests](../../tests/gpu/test_nano_prefill_softmax.py). Require finite, bitwise identical FP32 probabilities and BF16 outputs. Exercise distinct causal lengths, cutoff ties, masked poison, subnormals, remapped pages, scratch reuse and re-entry. Check zero spills, one wave and one stage per query head, gradual underflow and FP contraction disabled. Record registers, shared and private memory. A full slice allocates 8 MiB for probability output, reused as exponential scratch. The 128 MiB KV buffer and 8 MiB score buffer stay unchanged.
2. In an untimed installed audit record actual bucket widths and every launch. For the standard cumulative lengths the first two chunks use 512 and 1024 keys. Expect eight attention layers times six remaining chunks. Boundary has 376 full slices plus eight 56-row tails. Natural has 368 full slices. Require 16 programs per query and no candidate calls in A, capture, first decode or rollback. Stop on any unexpected dispatch. Check all benchmark controls, selection order, routes, cache, recurrent state through first decode, residuals, IDs, top two, chosen scores within 0.10 nat and exact length stops. Retain all stricter controls. Verify reset, graph reuse, 7 or 127 decode replays and cold rollback. Stop on unexplained differences.
3. For diagnostic timing launch fresh A1 B1 B2 A2 workers. Run boundary first then natural. Reset each request, warm once per cell and take three clean unscored trials without observers or captures. Report medians and ranges for TTFT, prompt rate, decode and elapsed time plus allocated and reserved peaks. For each fixture and order require at least 1% lower median TTFT, maximum B below minimum A, no median elapsed or peak allocation increase and at least 95% of the control median decode rate.
4. Remove a losing path. Before qualification require [ADR 0002](../decisions/0002-numerical-qualification.md) and [#105](https://github.com/n1024829/vllm-mi250/issues/105), then two clean passes with rollback. Judge the [500 prompt tokens/s target](https://github.com/n1024829/vllm-mi250/issues/391) separately.
