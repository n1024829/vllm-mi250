# Ordered convolution for single-request Nano prefill

1 January 2027 · [Registered comparison](https://github.com/n1024829/vllm-mi250/issues/516#issuecomment-8282719703) · Hardware checks pending

[Job 13149](2026-12-31-nano-combined-prefill-conv.md) saved 11.27–11.62% in median time to first token and 355,432,448 allocated bytes on a private build. The installed comparison tests whether avoiding the four FP32 product planes and intermediate SiLU tensors still helps with ordinary ordered experts and attention. Neither arm uses the private signed panel, grouped repair, packed attention, packed softmax, residual or decode fusion overrides. The [later profile](2026-12-31-nano-conv-profile.md) already includes this convolution. Its measured gap to 500 prompt tokens/s remains open.

## Fixed controls

Start from the same clean installed wheel in each worker. Record the revision, image and wheel digests, pinned runtime, device, job, contention and locked checkpoint and tokenizer identities. Follow the [4K benchmark](2026-12-31-nano-prefill-benchmark.md) on one MI210 at TP1. Use one live request, 4,096 context, chunked prefill at 512, no prefix reuse, transfer or MTP. Enable only the existing ordered profile in A.

```sh
export VLLM_CDNA2_NANO_4K=1
export VLLM_CDNA2_NANO_GRAPH_4K=1
export VLLM_CDNA2_NANO_PREFILL_4K=1
export VLLM_CDNA2_NANO_PREFILL_KERNEL=wide16_expert128_qkv
unset VLLM_CDNA2_NANO_PREFILL_CONV
```

For B set only `VLLM_CDNA2_NANO_PREFILL_CONV=1` before model construction. Reuse the ordered four-tap kernel and vector SiLU on uncaptured 17–512 row recurrent chunks. Retain all history rows after the oldest and commit the last three. Short tails through 16 use the existing serial execution. Leave the first decode and all graph calls unchanged. To roll back, unset the switch, discard the worker and rebuild caches and graphs from scratch.

## Stop conditions and timing

1. Run [device tests](../../tests/gpu/test_nano_prefill_memory_device.py). In a separate untimed model audit, compare every B call with `Tables._mix` on identical operands. Require finite, bitwise equal BF16 outputs and full histories, intact input and exact three-row carry. Observe the actual Triton grid of 132 by the window length, one wave, one stage, FP contraction off, no spills or shared scratch. Per fixture expect 224 launches at 512 followed by 32 at 504 or 384. Expect zero in A and fresh rollback.
2. Check both pinned fixtures, boundaries, first decode, exact recurrent state, ordered routes, attention indices, IDs, length stops and chosen scores within 0.10 nat. Verify cache reset, graph identity and reuse across requests, 7 or 127 warm decode replays, and a fresh control rollback. Stop on any broken invariant or unexplained difference.
3. For diagnostic timing use fresh A1 B1 B2 A2 workers. Run boundary first then natural in each worker. Reset between requests. Exclude one warm-up per cell, scoring, tracing and captures. Record three clean trials per cell with the benchmark host clock. Report medians and ranges for TTFT, prompt tokens/s, decode tokens/s and elapsed time, plus peak allocation and reservation.
4. Require the largest B TTFT below the smallest A TTFT, no peak allocation increase, median decode rate at least 95% of A and median elapsed at most 105% of A, separately for both fixtures and both orders. Remove a losing path. Before qualification require [ADR 0002](../decisions/0002-numerical-qualification.md) and [#105](https://github.com/n1024829/vllm-mi250/issues/105), then two clean passes against the strongest qualified control and fresh rollback. Keep the [500 tokens/s target](https://github.com/n1024829/vllm-mi250/issues/391) separate from this comparison.
