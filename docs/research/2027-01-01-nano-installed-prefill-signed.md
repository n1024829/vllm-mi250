# Signed projections in installed Nano 4K prefill

1 January 2027 · [Registered comparison](https://github.com/n1024829/vllm-mi250/issues/518#issuecomment-8282947184) · [MI210 diagnostic](#installed-diagnostic-on-mi210--2-january-2027)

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

## Installed diagnostic on MI210 · 2 January 2027

Keep the signed tile opt-in for further evaluation. Median time to first
token (TTFT) fell 22.41–22.43% in all four comparisons. Prompt rates
rose from 184.5–184.8 to 237.8–238.2 tokens/s, below the
[#391 target](https://github.com/n1024829/vllm-mi250/issues/391) of 500.
Median elapsed time fell 14.52–21.82%. Median decode changed by −0.60%
to +0.35%. These rates apply to a single 4K request. The original
[#105](https://github.com/n1024829/vllm-mi250/issues/105) and ADR 0002
quality gates, two qualification passes and fresh rollback remain open.

[Job 13488](https://github.com/n1024829/vllm-mi250/pull/519#issuecomment-8310232957)
ran A1, B1, B2, A2 in fresh workers from 15:31:50 to 16:02:34 UTC.
The installed control and rollback had zero signed bindings. Each B
worker had 80. The separate correctness runs 13364 and 13367 covered
the four device shapes and checked the 640 projection calls per input.
All warmups and trials in 13488 matched the expected IDs and length
stops. Each trial used eight prefill chunks and 7 or 127 decode replays.
The earlier stopped run 13380 remains excluded.

One warmup was excluded per row. Values are the median and range of
three trials. Prompt rate divides input length by TTFT. Decode divides
tokens after the first by the interval from first to last token.

### 4,088 input and 8 output tokens

| Worker | TTFT (s) | Prompt tokens/s | Decode tokens/s | Elapsed (s) |
| --- | ---: | ---: | ---: | ---: |
| A1 | 22.132 (22.125–22.145) | 184.710 (184.598–184.767) | 11.236 (11.228–11.242) | 22.755 (22.748–22.768) |
| B1 | 17.172 (17.169–17.176) | 238.067 (238.011–238.102) | 11.169 (11.163–11.169) | 17.798 (17.796–17.803) |
| B2 | 17.161 (17.153–17.163) | 238.214 (238.182–238.320) | 11.185 (11.184–11.187) | 17.787 (17.779–17.789) |
| A2 | 22.123 (22.116–22.131) | 184.789 (184.716–184.845) | 11.146 (11.142–11.147) | 22.751 (22.744–22.760) |

- A1 then B1 · B versus A changed median TTFT by -22.41%, decode by -0.60% and elapsed by -21.78%.
- B2 then A2 · B versus A changed median TTFT by -22.43%, decode by +0.35% and elapsed by -21.82%.

### 3,968 input and 128 output tokens

| Worker | TTFT (s) | Prompt tokens/s | Decode tokens/s | Elapsed (s) |
| --- | ---: | ---: | ---: | ---: |
| A1 | 21.507 (21.500–21.509) | 184.499 (184.477–184.556) | 11.191 (11.190–11.191) | 32.856 (32.849–32.859) |
| B1 | 16.683 (16.682–16.686) | 237.848 (237.800–237.857) | 11.139 (11.139–11.144) | 28.085 (28.079–28.087) |
| B2 | 16.676 (16.674–16.679) | 237.953 (237.909–237.968) | 11.157 (11.155–11.158) | 28.060 (28.058–28.060) |
| A2 | 21.495 (21.495–21.500) | 184.600 (184.559–184.603) | 11.122 (11.119–11.123) | 32.916 (32.913–32.919) |

- A1 then B1 · B versus A changed median TTFT by -22.43%, decode by -0.46% and elapsed by -14.52%.
- B2 then A2 · B versus A changed median TTFT by -22.42%, decode by +0.32% and elapsed by -14.76%.

### Memory, isolation and build

Every measured trial peaked at 57,899,312,640 bytes allocated and
58,181,287,936 bytes reserved. The measured ranges were constant.
The [merged verifier](https://github.com/n1024829/vllm-mi250/pull/539)
and the independent audit found zero overlap on the exclusive MI210.
All four cluster-wide captures retained the attributed cancellation on
another partition. Each contained 12 allocation records.

One gfx90a MI210, TP1, 4,096 context, 512-token chunk limit, scalar
indexing and the ordered QKV graph. vLLM 0.35.0+rocm101, PyTorch
2.13.0+rocm10.1.0, ROCm 7.16.26385 and Triton 3.8.0. Disable the signed
switch and rebuild the worker and graphs for rollback as in A2.

| Artifact | Revision or SHA-256 |
| --- | --- |
| Tested commit | `21ab5ad51ea49cc96793bf972e5de17062083c2c` |
| Publisher checkpoint | `734979ee6f2e51b194a223139ce58b00f7a6dde2` |
| Tekken tokenizer | `27aeaa4a09f008272de4fb4636d39e11822ac0fe6b6c7431344a191d8f1bb70c` |
| Runtime | `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96` |
| Installed wheel | `e82d70f60f2612ec581881ea3968dab075d3ddb95097465d89bb680aac1bb2b6` |
| Manifest | `64db50bbeebeba5228461d1c63bd40c5935b20dcf08aff1f380bee24567f1563` |
| Receipt | `0646df51a757766813cbcfea7100eea5f1838cd86f1e369d135079d51efa2fcd` |
| Independent audit | `d0b140030e245d50dfdae367c6e5af9938cf91d3aca5d07fb05aea0835d5a1ca` |
