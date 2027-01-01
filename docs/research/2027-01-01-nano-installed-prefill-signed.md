# Signed projections in installed Nano 4K prefill

1 January 2027 · [Registered comparison](https://github.com/n1024829/vllm-mi250/issues/518#issuecomment-8282947184) · Pending MI210

[Job 12742](2026-12-28-nano-cold-panels.md#full-model-comparison-at-4k) saved 4.822–4.968 seconds to first token with a private projection replacement. Test whether the installed plugin retains the benefit of reusing weights across 16 tokens and inputs across 16 outputs. The [later profile](2026-12-31-nano-conv-profile.md) already includes this tile. Its 4.224–4.296 second gap to 500 prompt tokens/s remains open.

Use the same installed wheel and locked model for both arms on one MI210. Record commit, runtime and wheel digests, checkpoint, tokenizer, job and contention. Follow the [4K benchmark](2026-12-31-nano-prefill-benchmark.md) with one TP1 target request, 4,096 context, 512-token chunks, scalar index and streamed experts. Disable prefix reuse, transfer and MTP. Start A with only these Nano settings.

```sh
export VLLM_CDNA2_NANO_4K=1
export VLLM_CDNA2_NANO_GRAPH_4K=1
export VLLM_CDNA2_NANO_PREFILL_4K=1
export VLLM_CDNA2_NANO_PREFILL_KERNEL=wide16_expert128_qkv
unset VLLM_CDNA2_NANO_PREFILL_SIGNED
```

Set only `VLLM_CDNA2_NANO_PREFILL_SIGNED=1` for B before model construction. Bind sparse Q and O, shared and dense W1 and W2 by name to the original signed weight and scale addresses. Keep activation and MX input preparation. For 384–512 dense rows at repeat one, temporarily pack BF16 weights and rearrange prepared inputs. These two buffers cost `2 × K × (N + rows)` bytes, at most 84 MiB per call. Preserve panel boundaries, ordered FP32 products and additions and final BF16 storage. Decode, smaller tails, narrow projections, routed experts and convolution keep their original paths.

## Gates

1. Run [device tests](../../tests/gpu/test_nano_cold_panels.py) for all four shapes. Require exact FP32 and stored BF16 words, masked tails, intact guards and inputs, no spills or contracted arithmetic. Audit actual launches separately from timing. In each fixture require 80 distinct signed pairs per chunk (36, 36, 4, 4 in [shape order](2026-12-28-nano-cold-panels.md)), seven chunks of 512 and one of 504 or 384. Compare all 640 calls against the original ordered panels on the same prepared operands. Verify bytes, addresses and release of temporary storage. Expect zero candidate launches in A, first decode and rollback.
2. Require finite values, exact initial and carried state, residuals, routes, gains, sparse selections, attention and first decode. Check five short controls, both fixtures, exact top two and IDs, length stops, chosen scores within 0.10 nat, reuse and reset. Unset the switch and rebuild the worker, caches and graphs for rollback. Stop on any broken invariant or unexplained difference.
3. Only then run fresh A1 B1 B2 A2 workers. Run 4,088 + 8 then 3,968 + 128, resetting between requests. Exclude one warm-up per cell and measure three clean uninstrumented trials with 7 or 127 decode replays. Report medians and ranges for TTFT, prompt and steady decode rates, elapsed time and allocated and reserved peaks.
4. For diagnostic retention in each fixture and order require maximum B TTFT below minimum A, no allocation peak increase, median elapsed at most 105% of A and median decode at least 95% of A. Remove a losing path. Before qualification require [ADR 0002](../decisions/0002-numerical-qualification.md) and [#105](https://github.com/n1024829/vllm-mi250/issues/105), then two fresh clean passes and rollback.
