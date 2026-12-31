# Screen the packed BF16 vocabulary head on the Nano narrow graph

31 December 2026 UTC · [#430](https://github.com/n1024829/vllm-mi250/issues/430) · MI210 job 13244

**Retain for quality evaluation.** Across both launch orders and prompts, median decode improved 7.08–7.38% and elapsed time fell 6.07–6.42%. The slowest candidate beat the fastest matched control. All four passed the 3% decode, lower elapsed, 5% TTFT and 1 GiB peak allocation gates. The >50 tokens/s goal remains open. This is a single diagnostic pass before held-out quality evaluation.

Use the [narrow graph](2026-12-31-nano-narrow-two-pass.md) for all four fresh workers. Set `VLLM_CDNA2_NANO_VOCAB_HEAD` to `cached_fp32`, `packed_bf16`, `packed_bf16`, then `cached_fp32` for fresh rollback. Keep the 1.5 GiB BF16 publisher head. Only change the derived head buffer and reduction. Check the transposed packed copy in 4,096-row slices as in [13238](https://github.com/n1024829/vllm-mi250/pull/429). Each lane handles two outputs and reads 32 columns per iteration in increasing FP32 FMA order. Multi-row inputs retain the original split projection. No default change.

- Source `50435f265796187259aedf693e674ad6af84a236`, checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`
- Image SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`
- Wheel SHA-256 `5284a9bfab0bb5eb480f33c5e5f8ab6cba099ad0dd5b2538120b6721cf23ea2d`
- One MI210, TP1, one active request, 4,096 context, 512 rows per chunk, scalar index, MTP and prefix reuse disabled. No visible overlapping allocation on this node.

## Correctness

Nine device tests passed, including the 12 cancellation triples and replacing input on replay. The five reference controls passed before and after each arm. Both scored 64-output fixtures matched hidden-state hashes, token IDs, top-two IDs and length stops across modes. Independent CPU serial accumulation reproduced every output word on the second row of each fixture in both packed workers. The prior [exact rejection](2026-12-31-nano-head-layout.md) and [capacity failure](https://github.com/n1024829/vllm-mi250/pull/425) stand.

Absolute top-two log probability drift in nats against the first cached worker was identical in the two packed workers. English p99 was 0.00004996 with maximum 0.00006295. Code p99 was 0.00003573 with maximum 0.00004149. Limits were 0.01 and 0.10. Fresh cached rollback reproduced the original scores. Within-mode replay, abort after three outputs, immediate refill in both directions and all 88 state slices and protected neighbors matched. Each packed worker recorded three head captures, 34 host launches including captures and eight fallback calls. Timed trials reused the graphs without capture.

## Short single-request diagnostic

Use [#104](https://github.com/n1024829/vllm-mi250/issues/104) with one scored warm-up then three uninstrumented generations for each prompt in each worker. Measure 63 decode intervals. Show median (minimum–maximum). Prompt rate divides six English or seven code tokens by TTFT. This does not measure 4K prefill.

| Order | Head | Input | Prompt tokens/s | TTFT ms | Decode tokens/s | Elapsed s | Peak GiB | Reserved peak GiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Cached | english | 34.974 (34.958–34.994) | 171.558 (171.460–171.634) | 31.993 (31.989–32.004) | 2.141 (2.140–2.141) | 56.316 (56.316–56.316) | 56.461 (56.461–56.461) |
| 1 | Cached | code | 35.237 (35.233–35.273) | 198.655 (198.451–198.677) | 32.011 (32.006–32.014) | 2.167 (2.167–2.167) | 56.316 (56.316–56.316) | 56.461 (56.461–56.461) |
| 1 | Packed | english | 35.233 (35.203–35.260) | 170.297 (170.167–170.440) | 34.262 (34.259–34.268) | 2.009 (2.009–2.009) | 54.660 (54.660–54.660) | 54.785 (54.785–54.785) |
| 1 | Packed | code | 35.478 (35.467–35.488) | 197.308 (197.249–197.364) | 34.277 (34.262–34.286) | 2.035 (2.035–2.036) | 54.660 (54.660–54.660) | 54.785 (54.785–54.785) |
| 2 | Packed | english | 35.286 (35.243–35.303) | 170.041 (169.955–170.248) | 34.265 (34.264–34.267) | 2.009 (2.009–2.009) | 54.660 (54.660–54.660) | 54.785 (54.785–54.785) |
| 2 | Packed | code | 35.528 (35.520–35.536) | 197.028 (196.986–197.073) | 34.275 (34.268–34.276) | 2.035 (2.035–2.036) | 54.660 (54.660–54.660) | 54.785 (54.785–54.785) |
| 2 | Cached | english | 34.868 (34.842–34.874) | 172.079 (172.047–172.205) | 31.909 (31.905–31.914) | 2.146 (2.146–2.147) | 56.316 (56.316–56.316) | 56.461 (56.461–56.461) |
| 2 | Cached | code | 35.178 (35.158–35.190) | 198.990 (198.923–199.100) | 31.937 (31.927–31.945) | 2.172 (2.171–2.172) | 56.316 (56.316–56.316) | 56.461 (56.461–56.461) |

Peak PyTorch allocation fell 1.656 GiB. The runtime budget for KV cache rose from 3.71 to 5.21 GiB and allocated blocks rose from 330 to 563. Free device memory sampled after measurement was 4.295 GiB cached and 4.389 GiB packed. These are different measures. No extra context length or concurrency was tested.

Keep this opt-in path experimental pending a fresh [#105](https://github.com/n1024829/vllm-mi250/issues/105) evaluation and two subsequent clean qualification passes. No serving or speculation claim.
