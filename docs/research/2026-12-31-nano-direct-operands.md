# Direct BF16 inputs at Nano software MXFP8 sites

31 December 2026 UTC · [#404](https://github.com/n1024829/vllm-mi250/issues/404) · calibration

**Retain MX preparation everywhere.** No direct input qualifies as a control for INT8. All 11 isolated families on both histories changed expert membership, order, gains, mixtures and recurrent state. Across 132 sampled family–position pairs there were zero top-token flips, including zero high-margin flips. Worst KL was 0.000181 nat, yet top-ten overlap fell to seven and 58–186 state checkpoints changed per trial. Indexer query drift first appeared after the first 2,048 tokens. More precise operands can move a routing boundary without changing the sampled winner.

All 960 local input comparisons (160 sites × three windows × two histories) changed at least one output word. The largest preparation interval at 512 rows was routed W2. Across its 28 layers, omitting the cast saved about 1.38 ms of 4.81 ms in about 484 ms of total expert work. Across the 22 comparisons the changes in median instrumented TTFT ranged from −0.106% to +0.061%, elapsed from −0.106% to +0.061%, and one-step delivery rate from −0.50% to +1.96%. Peak allocated and reserved bytes were unchanged within every pair. No phase gain is qualified.

MI210 job 13256 completed in 19 min 9 s. The activation table matched CPU on the device screen at all four widths. Both repeated direct summaries agreed for every comparison and all 44 surrounding controls and both local-profile controls recovered the original decisions on the forced histories, routes, gains, mixtures, states and logits. Stop before a combined arm or fresh #401 evaluation. Neither the calibration data nor the forced length stops establish answer quality. Preserve the existing graph for subsequent work. The branch removes the experimental hooks and retains read-only checks.

## What changes

The [loader](../../src/vllm_cdna2/models/mistral5_nano/weights.py) supplies BF16 tensors to both paths. Precision at the dot depends on the preceding operation. In CPU replay, scaled dense matrices use the packed linear path with MX input preparation. Routed W1 takes the prepared latent row and W2 takes a separately prepared activation. The stable serial oracle has its own equivalents. The [GPU launcher](../../src/vllm_cdna2/models/mistral5/mistral5_launch.py) normally writes groups of 32 rounded values into BF16 scratch at all three locations. See the [independent scale, rounding and dispatch controls](https://github.com/n1024829/vllm-mi250/blob/9b6f765/docs/research/2026-12-31-nano-format.md) for software versus publisher formats and the extreme-input failure.

- For each of 104 scaled dense and 56 routed sites, compare the ordinary preparation against a direct view of the same BF16 row, or the unchanged activation table with MX rounding disabled. Routed W1 reuses a 768-wide latent row ten times. W2 consumes 4,096 entries per selected slot. Keep the clamp at 16, routed BF16 cast before rectification and square, and shared/dense FP32 square before the BF16 store. Keep gains, original weight codes and scales, arithmetic and cache format.
- Leave unscaled GDP Q/K/V/O, decay, gates, index key and weights, latent adapters, normalization, router and vocabulary head alone. Scaled attention Q/K/V/O occur in the eight sparse layers. The indexer query is separate. No conversion of stored weights or change to panel scheduling.
- [Before testing](https://github.com/n1024829/vllm-mi250/issues/404#issuecomment-8264314261) require 1% complete TTFT or decode benefit with no more than 2% regression elsewhere, including elapsed and peak memory. Reject for any membership, ordering, gain, mixed or recurrent change, high-margin flip (0.05 nat) or maximum KL over 0.001 nat. Keep [ADR 0002](../decisions/0002-numerical-qualification.md), prior failures and the stricter prospective controls. A quiet calibration is insufficient for selection.

## Replay

1. Build the wheel at `40de956b64adc6b8c278db6dc79af46c7960b423` in the pinned ROCm vLLM 0.35.0 image (SHA-256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`) with checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` and matching tokenizer. Use one MI210, TP1, one request, speculative decoding off, scalar index, 4,096 context, 512 maximum batched tokens, no prefix sharing. Use the same model installation and environment as [#406](https://github.com/n1024829/vllm-mi250/blob/dc68bec/docs/research/2026-12-31-nano-conv-profile.md).
2. Stage [the diagnostic](https://github.com/n1024829/vllm-mi250/blob/cf3e21680cd51803d97e891418e3cefc1c98da6e/scripts/nano_operand_probe.py) as `nano_operand_probe.py` on the Python path. Run the corresponding draft CPU tests and `screen("cuda")` before loading the model. Enable `VLLM_CDNA2_NANO_4K`, `VLLM_CDNA2_NANO_GRAPH_4K` and `VLLM_CDNA2_NANO_PREFILL_4K`, set `VLLM_CDNA2_NANO_PREFILL_KERNEL=wide16_expert128_qkv` and `VLLM_ENABLE_V1_MULTIPROCESSING=0`. Use `qualification.settings(model, 0)` with the limits above and call `run(llm, llm.apply_model(lambda m: m)[0], output_directory)` under Torch inference mode.
3. Use tag D404 and 2,048 + 504 then 2,048 + 384 prompt tokens. Verify actual token IDs and positions, two forced decisions, one consumed decode row and a length stop. Reserve these synthetic prompts permanently for calibration. Observe full vocabulary logits at each chunk end and the first decode step **before** forcing the sampler. Use the #105 distribution calculation against the next source tokens. Compare the selected top ten, separate membership from permutations, check gains and mixtures and compare FP32 state words at all 192 layer boundaries. This does not measure natural termination, free responses or answer quality.
4. Keep signed panels, grouped repaired 512-row experts, ordered tails, wide ordered GDP and fused prefill convolution. Verify 400 fast panels, 224 grouped projections, 56 tail/decode blocks and 960 operand preparations or bypasses per ordinary request. Temporarily disable captured decode to observe every call. This excludes capture-only decode fusions and packed softmax. Report diagnostic eager intervals only. For each family run MX, direct, direct, MX with caches cleared and all 72 logical stores checked for zero before each request. Require repeatable candidate summaries and control restoration against a separately initialized request. Remove the hooks, restore graph bindings and clear again.

## Reading the counters

Membership and order-only count token–layer rows, disjointly. Gain counts rows with any changed slot value, including permutations. Mixtures and states count layer–chunk tensors with any changed word. Peak state error is absolute. Distribution columns cover six checkpoint predictions per input, in nats. The last column gives the minimum number of shared top-ten logits. The first changed row is ordered by chunk, then model layer, then row within that layer. Chunks 0–3 are full, 4 is the tail and 5 is decode. Gaps are biased router scores at ranks ten and eleven. First state gives chunk and layer.

| Tail | Operand | Members | Order only | Gain | Mixtures | States | Peak Δ state | Mean KL | Max KL | High / near | Min top ten |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 504 | attention.indexer.wq_b | 7118 | 4335 | 13527 | 54 | 58 | 0.625 | 2.13e-05 | 0.000102 | 0 / 0 | 9 |
| 504 | attention.wk | 40591 | 20289 | 68904 | 162 | 174 | 2.44 | 2.26e-05 | 6.54e-05 | 0 / 0 | 7 |
| 504 | attention.wo | 40837 | 20241 | 68904 | 162 | 174 | 2.93 | 3.62e-05 | 0.000181 | 0 / 0 | 9 |
| 504 | attention.wq | 40510 | 20065 | 68904 | 162 | 174 | 2.2 | 1.21e-05 | 3.2e-05 | 0 / 0 | 7 |
| 504 | attention.wv | 40968 | 20066 | 68931 | 162 | 174 | 1.97 | 3.57e-05 | 0.000149 | 0 / 0 | 8 |
| 504 | experts.w1 | 40209 | 20343 | 68931 | 168 | 174 | 2.25 | 7.38e-06 | 2.11e-05 | 0 / 0 | 8 |
| 504 | experts.w2 | 39766 | 19658 | 68931 | 168 | 174 | 3.44 | 9.96e-06 | 3.94e-05 | 0 / 0 | 8 |
| 504 | ffn.ffn.w1 | 42509 | 21588 | 71484 | 168 | 186 | 2.07 | 1.9e-05 | 4.42e-05 | 0 / 0 | 7 |
| 504 | ffn.ffn.w2 | 42565 | 21420 | 71484 | 168 | 186 | 1.89 | 1.04e-05 | 2.13e-05 | 0 / 0 | 8 |
| 504 | shared_experts.w1 | 40099 | 19616 | 68931 | 162 | 174 | 3.19 | 1.73e-05 | 6.7e-05 | 0 / 0 | 8 |
| 504 | shared_experts.w2 | 39172 | 19905 | 68931 | 162 | 174 | 2.03 | 3.99e-05 | 0.000158 | 0 / 0 | 8 |
| 384 | attention.indexer.wq_b | 5264 | 3445 | 10306 | 54 | 58 | 0.514 | 3.81e-07 | 2.26e-06 | 0 / 0 | 9 |
| 384 | attention.wk | 39105 | 19198 | 65664 | 162 | 174 | 1.94 | 2.17e-06 | 7.91e-06 | 0 / 0 | 8 |
| 384 | attention.wo | 38656 | 19787 | 65664 | 162 | 174 | 1.54 | 3.02e-06 | 1.28e-05 | 0 / 0 | 8 |
| 384 | attention.wq | 38929 | 19002 | 65664 | 162 | 174 | 1.6 | 2.28e-06 | 9.67e-06 | 0 / 0 | 8 |
| 384 | attention.wv | 39154 | 19155 | 65691 | 162 | 174 | 1.89 | 3.48e-06 | 1.17e-05 | 0 / 0 | 7 |
| 384 | experts.w1 | 38609 | 19369 | 65691 | 168 | 174 | 1.4 | 3.55e-06 | 1.13e-05 | 0 / 0 | 7 |
| 384 | experts.w2 | 38205 | 18612 | 65691 | 168 | 174 | 1.91 | 3.43e-06 | 1.62e-05 | 0 / 0 | 8 |
| 384 | ffn.ffn.w1 | 40528 | 20531 | 68124 | 168 | 186 | 1.46 | 2.63e-06 | 9.55e-06 | 0 / 0 | 8 |
| 384 | ffn.ffn.w2 | 40735 | 20223 | 68124 | 168 | 186 | 2.03 | 4.06e-06 | 1.09e-05 | 0 / 0 | 8 |
| 384 | shared_experts.w1 | 37969 | 19020 | 65691 | 162 | 174 | 1.39 | 2.84e-06 | 8.92e-06 | 0 / 0 | 7 |
| 384 | shared_experts.w2 | 37548 | 19021 | 65691 | 162 | 174 | 1.88 | 3.1e-06 | 9.53e-06 | 0 / 0 | 7 |

| Tail | Operand | First changed row | Control gap | Direct gap | First state | Decode KL |
|---|---|---|---|---|---|---|
| 504 | attention.indexer.wq_b | 4/7/22 | 0.00349897 | 0.00387815 | 4/7 | 2.59e-05 |
| 504 | attention.wk | 0/7/1 | 2.28807e-05 | 0.000218943 | 0/7 | 6.54e-05 |
| 504 | attention.wo | 0/7/1 | 2.28807e-05 | 0.000409074 | 0/7 | 2.41e-05 |
| 504 | attention.wq | 0/7/1 | 2.28807e-05 | 4.50686e-05 | 0/7 | 2.31e-05 |
| 504 | attention.wv | 0/7/1 | 2.28807e-05 | 0.000611905 | 0/7 | 3.33e-05 |
| 504 | experts.w1 | 0/7/1 | 2.28807e-05 | 0.000107385 | 0/7 | 2.11e-05 |
| 504 | experts.w2 | 0/7/1 | 2.28807e-05 | 0.000206601 | 0/7 | 3.94e-05 |
| 504 | ffn.ffn.w1 | 0/5/0 | 2.41771e-05 | 4.22075e-05 | 0/2 | 3.48e-05 |
| 504 | ffn.ffn.w2 | 0/5/0 | 2.41771e-05 | 4.77284e-05 | 0/2 | 2.13e-05 |
| 504 | shared_experts.w1 | 0/7/9 | 0.00401346 | 0.00391402 | 0/7 | 2.16e-05 |
| 504 | shared_experts.w2 | 0/7/1 | 2.28807e-05 | 0.000249654 | 0/7 | 5.42e-05 |
| 384 | attention.indexer.wq_b | 4/7/29 | 0.000546306 | 0.000827461 | 4/7 | 2.77e-08 |
| 384 | attention.wk | 0/7/1 | 2.28807e-05 | 0.000218943 | 0/7 | 3.49e-07 |
| 384 | attention.wo | 0/7/1 | 2.28807e-05 | 0.000409074 | 0/7 | 9.96e-08 |
| 384 | attention.wq | 0/7/1 | 2.28807e-05 | 4.50686e-05 | 0/7 | 5.58e-08 |
| 384 | attention.wv | 0/7/1 | 2.28807e-05 | 0.000611905 | 0/7 | 9.37e-08 |
| 384 | experts.w1 | 0/7/1 | 2.28807e-05 | 0.000107385 | 0/7 | 1.9e-07 |
| 384 | experts.w2 | 0/7/1 | 2.28807e-05 | 0.000206601 | 0/7 | 8.22e-08 |
| 384 | ffn.ffn.w1 | 0/5/0 | 2.41771e-05 | 4.22075e-05 | 0/2 | 5.36e-08 |
| 384 | ffn.ffn.w2 | 0/5/0 | 2.41771e-05 | 4.77284e-05 | 0/2 | 1.51e-07 |
| 384 | shared_experts.w1 | 0/7/32 | 0.00663856 | 0.00649813 | 0/7 | 3.5e-08 |
| 384 | shared_experts.w2 | 0/7/1 | 2.28807e-05 | 0.000249654 | 0/7 | 1.46e-07 |

## Identical-input costs

Replay MX, direct, direct, MX on the first full chunk, tail and decode inside a separate reference request. Aggregate the same site across layers before taking the median (minimum–maximum) across the two orders. Use the first fixture for the 512 and one-row examples. Device event intervals include host enqueue gaps and marker costs. A bypass without activation launches **zero** preparation kernels. Its nonzero measured interval is observer overhead. The MX arm launches once per call. W2 retains one table kernel in both arms. MiB is logical prepared output size, one write plus a subsequent projector read of that size for MX, excluding cache effects. Direct aliasing skips the scratch write and reread but the projection still reads the source. It leaves the scratch allocation in place. W2 still materializes its activated buffer.

Op includes preparation and projection. Both routed rows measure the **whole** ten-slot block, including allocation, grouping if applicable, both projections, repair where applicable and combine. Do not sum those rows. Local error counts BF16 output words after each dense operator or after the routed mixture, with only the named input changed. Both MX launches agreed, and the two direct launches gave the same disagreement counts and maximum errors. The test does not establish exact grouped arithmetic. The previous empirical repair failures remain failures.

| Rows | Operand | Calls | MiB | MX prep ms | Direct prep ms | MX op ms | Direct op ms | Layers changed | Changed words | Max Δ |
|---|---|---|---|---|---|---|---|---|---|---|
| 512 | attention.indexer.wq_b | 8 | 24.0000 | 0.188 (0.188–0.188) | 0.048 (0.048–0.048) | 8.568 (8.566–8.570) | 8.454 (8.453–8.455) | 8 | 1858410 | 0.2031 |
| 504 | attention.indexer.wq_b | 8 | 23.6250 | 0.188 (0.187–0.189) | 0.049 (0.049–0.049) | 8.374 (8.371–8.376) | 8.254 (8.253–8.254) | 8 | 1821420 | 0.2031 |
| 1 | attention.indexer.wq_b | 8 | 0.0469 | 0.499 (0.490–0.507) | 0.125 (0.117–0.133) | 1.880 (1.853–1.907) | 1.555 (1.522–1.588) | 8 | 3597 | 0.1094 |
| 512 | attention.wk | 8 | 24.0000 | 0.189 (0.188–0.190) | 0.049 (0.048–0.050) | 4.547 (4.545–4.550) | 4.415 (4.414–4.417) | 8 | 916382 | 0.1719 |
| 504 | attention.wk | 8 | 23.6250 | 0.188 (0.188–0.189) | 0.049 (0.048–0.049) | 4.543 (4.539–4.546) | 4.410 (4.409–4.410) | 8 | 895967 | 0.1562 |
| 1 | attention.wk | 8 | 0.0469 | 0.510 (0.491–0.528) | 0.126 (0.123–0.128) | 1.715 (1.548–1.881) | 1.538 (1.532–1.544) | 8 | 1778 | 0.1094 |
| 512 | attention.wo | 8 | 32.0000 | 0.216 (0.214–0.218) | 0.048 (0.048–0.048) | 17.802 (17.789–17.815) | 17.711 (17.705–17.717) | 8 | 12053286 | 0.6875 |
| 504 | attention.wo | 8 | 31.5000 | 0.217 (0.216–0.219) | 0.048 (0.048–0.048) | 17.789 (17.747–17.830) | 17.683 (17.679–17.688) | 8 | 11880385 | 0.8711 |
| 1 | attention.wo | 8 | 0.0625 | 0.318 (0.107–0.529) | 0.118 (0.118–0.119) | 1.478 (0.961–1.996) | 1.648 (1.622–1.674) | 8 | 23601 | 0.2578 |
| 512 | attention.wq | 8 | 24.0000 | 0.194 (0.192–0.196) | 0.048 (0.048–0.048) | 17.429 (17.416–17.442) | 17.345 (17.345–17.345) | 8 | 15335713 | 0.125 |
| 504 | attention.wq | 8 | 23.6250 | 0.191 (0.189–0.193) | 0.049 (0.048–0.049) | 17.422 (17.392–17.451) | 17.328 (17.318–17.338) | 8 | 15068649 | 0.1309 |
| 1 | attention.wq | 8 | 0.0469 | 0.561 (0.507–0.615) | 0.119 (0.118–0.119) | 2.030 (2.001–2.059) | 1.704 (1.694–1.715) | 8 | 30011 | 0.08594 |
| 512 | attention.wv | 8 | 24.0000 | 0.189 (0.188–0.190) | 0.048 (0.048–0.048) | 4.545 (4.545–4.546) | 4.421 (4.421–4.421) | 8 | 951867 | 0.4141 |
| 504 | attention.wv | 8 | 23.6250 | 0.188 (0.187–0.189) | 0.048 (0.048–0.049) | 4.536 (4.535–4.536) | 4.414 (4.413–4.415) | 8 | 940078 | 0.4062 |
| 1 | attention.wv | 8 | 0.0469 | 0.483 (0.472–0.493) | 0.118 (0.117–0.120) | 1.686 (1.555–1.817) | 1.523 (1.515–1.532) | 8 | 1862 | 0.3008 |
| 512 | experts.w1 | 28 | 21.0000 | 0.431 (0.430–0.432) | 0.167 (0.167–0.167) | 484.470 (484.183–484.757) | 484.761 (484.735–484.786) | 28 | 10443521 | 2.5 |
| 504 | experts.w1 | 28 | 20.6719 | 0.438 (0.437–0.439) | 0.169 (0.169–0.169) | 852.885 (852.806–852.963) | 853.326 (853.212–853.441) | 28 | 10183269 | 4 |
| 1 | experts.w1 | 28 | 0.0410 | 1.821 (1.766–1.876) | 0.450 (0.444–0.456) | 10.836 (10.593–11.080) | 9.636 (9.570–9.702) | 28 | 20410 | 0.5 |
| 512 | experts.w2 | 28 | 1120.0000 | 4.807 (4.804–4.810) | 3.432 (3.432–3.432) | 484.147 (484.120–484.174) | 482.786 (482.660–482.912) | 28 | 9676049 | 1.25 |
| 504 | experts.w2 | 28 | 1102.5000 | 4.810 (4.758–4.862) | 3.414 (3.413–3.415) | 853.015 (852.887–853.142) | 851.817 (851.786–851.847) | 28 | 9366458 | 2 |
| 1 | experts.w2 | 28 | 2.1875 | 0.708 (0.642–0.774) | 0.686 (0.674–0.699) | 10.801 (10.680–10.922) | 10.785 (10.779–10.792) | 28 | 18895 | 0.25 |
| 512 | ffn.ffn.w1 | 4 | 12.0000 | 0.097 (0.096–0.099) | 0.024 (0.024–0.024) | 24.794 (24.787–24.801) | 24.839 (24.824–24.855) | 4 | 22501543 | 0.75 |
| 504 | ffn.ffn.w1 | 4 | 11.8125 | 0.096 (0.096–0.096) | 0.024 (0.024–0.024) | 24.796 (24.780–24.811) | 24.841 (24.838–24.844) | 4 | 22186552 | 0.75 |
| 1 | ffn.ffn.w1 | 4 | 0.0234 | 0.190 (0.122–0.258) | 0.038 (0.023–0.054) | 1.160 (1.074–1.245) | 0.979 (0.822–1.135) | 4 | 44076 | 0.5 |
| 512 | ffn.ffn.w2 | 4 | 48.0000 | 0.245 (0.243–0.248) | 0.179 (0.177–0.181) | 26.141 (26.128–26.154) | 26.128 (26.119–26.137) | 4 | 5740176 | 64 |
| 504 | ffn.ffn.w2 | 4 | 47.2500 | 0.242 (0.240–0.244) | 0.177 (0.176–0.178) | 26.260 (26.255–26.265) | 26.228 (26.227–26.228) | 4 | 5630342 | 50 |
| 1 | ffn.ffn.w2 | 4 | 0.0938 | 0.058 (0.057–0.058) | 0.052 (0.052–0.052) | 1.137 (1.133–1.141) | 1.132 (1.131–1.133) | 4 | 11316 | 22 |
| 512 | shared_experts.w1 | 28 | 84.0000 | 0.675 (0.666–0.684) | 0.168 (0.168–0.169) | 60.947 (60.899–60.995) | 60.756 (60.747–60.766) | 28 | 53436631 | 0.3125 |
| 504 | shared_experts.w1 | 28 | 82.6875 | 0.669 (0.661–0.676) | 0.170 (0.169–0.170) | 60.924 (60.863–60.985) | 60.673 (60.652–60.695) | 28 | 52638027 | 0.375 |
| 1 | shared_experts.w1 | 28 | 0.1641 | 1.854 (1.784–1.925) | 0.421 (0.417–0.426) | 6.961 (6.774–7.147) | 5.649 (5.454–5.845) | 28 | 104893 | 0.2188 |
| 512 | shared_experts.w2 | 28 | 112.0000 | 0.840 (0.836–0.845) | 0.679 (0.676–0.681) | 62.344 (62.325–62.363) | 62.354 (62.317–62.390) | 28 | 41546710 | 7 |
| 504 | shared_experts.w2 | 28 | 110.2500 | 0.839 (0.831–0.846) | 0.676 (0.672–0.679) | 62.289 (62.270–62.309) | 62.372 (62.366–62.378) | 28 | 40900008 | 7 |
| 1 | shared_experts.w2 | 28 | 0.2188 | 1.615 (1.446–1.784) | 1.804 (1.772–1.836) | 6.552 (5.800–7.304) | 7.167 (7.148–7.185) | 28 | 81170 | 3.5 |
| 384 | attention.indexer.wq_b | 8 | 18.0000 | 0.167 (0.166–0.168) | 0.048 (0.048–0.048) | 6.549 (6.549–6.550) | 6.449 (6.445–6.453) | 8 | 1387950 | 0.1875 |
| 384 | attention.wk | 8 | 18.0000 | 0.168 (0.168–0.169) | 0.048 (0.048–0.048) | 3.530 (3.529–3.532) | 3.417 (3.413–3.420) | 8 | 682389 | 0.1602 |
| 384 | attention.wo | 8 | 24.0000 | 0.190 (0.187–0.194) | 0.048 (0.048–0.048) | 14.423 (14.395–14.452) | 14.315 (14.312–14.318) | 8 | 9051362 | 0.668 |
| 384 | attention.wq | 8 | 18.0000 | 0.174 (0.172–0.175) | 0.048 (0.048–0.049) | 13.535 (13.525–13.544) | 13.459 (13.457–13.461) | 8 | 11485546 | 0.1406 |
| 384 | attention.wv | 8 | 18.0000 | 0.169 (0.169–0.170) | 0.048 (0.048–0.048) | 3.529 (3.527–3.531) | 3.409 (3.406–3.412) | 8 | 716296 | 0.375 |
| 384 | experts.w1 | 28 | 15.7500 | 0.416 (0.414–0.417) | 0.168 (0.168–0.169) | 651.166 (651.141–651.191) | 651.298 (651.264–651.331) | 28 | 7756519 | 3 |
| 384 | experts.w2 | 28 | 840.0000 | 3.675 (3.674–3.676) | 2.571 (2.569–2.572) | 651.104 (651.097–651.112) | 650.187 (650.184–650.191) | 28 | 7135650 | 2 |
| 384 | ffn.ffn.w1 | 4 | 9.0000 | 0.087 (0.087–0.088) | 0.024 (0.023–0.024) | 18.975 (18.966–18.983) | 18.998 (18.995–19.000) | 4 | 16900534 | 0.75 |
| 384 | ffn.ffn.w2 | 4 | 36.0000 | 0.197 (0.196–0.199) | 0.149 (0.148–0.149) | 21.366 (21.340–21.393) | 21.358 (21.350–21.366) | 4 | 4289203 | 36 |
| 384 | shared_experts.w1 | 28 | 63.0000 | 0.693 (0.591–0.795) | 0.168 (0.167–0.168) | 47.433 (47.312–47.553) | 47.116 (47.108–47.125) | 28 | 40110471 | 0.3125 |
| 384 | shared_experts.w2 | 28 | 84.0000 | 0.733 (0.728–0.738) | 0.611 (0.611–0.611) | 50.526 (50.525–50.527) | 50.495 (50.491–50.499) | 28 | 31156411 | 8 |

## Instrumented requests

Median (minimum–maximum) of MX–direct and direct–MX for each family. TTFT and elapsed use the first and last sampler deliveries. Decode is the reciprocal of one delivery interval. The engine can overlap decode with first delivery. This is **not** sustained decode throughput or isolated device latency. Observers compute additional heads, margins and snapshots and retain a control in device memory. The allocator includes those observations. No uninstrumented graph timings or model speedups are inferred.

| Tail | Operand | Arm | TTFT s | Prompt tokens/s | Decode tokens/s | Elapsed s | Peak GiB | Reserved GiB |
|---|---|---|---|---|---|---|---|---|
| 504 | attention.indexer.wq_b | MX | 8.227 (8.225–8.228) | 310.209 (310.144–310.274) | 89.593 (89.247–89.939) | 8.238 (8.236–8.240) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | attention.indexer.wq_b | BF16 | 8.227 (8.226–8.227) | 310.215 (310.189–310.242) | 91.349 (89.206–93.492) | 8.237 (8.237–8.238) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | attention.wk | MX | 8.230 (8.228–8.232) | 310.078 (310.008–310.148) | 89.773 (89.185–90.362) | 8.241 (8.240–8.243) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | attention.wk | BF16 | 8.230 (8.230–8.230) | 310.080 (310.077–310.084) | 89.785 (89.171–90.399) | 8.241 (8.241–8.241) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | attention.wo | MX | 8.230 (8.229–8.231) | 310.076 (310.031–310.122) | 89.668 (89.183–90.153) | 8.241 (8.240–8.243) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | attention.wo | BF16 | 8.230 (8.230–8.230) | 310.100 (310.097–310.103) | 89.424 (89.081–89.768) | 8.241 (8.241–8.241) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | attention.wq | MX | 8.232 (8.232–8.232) | 310.009 (310.001–310.017) | 89.673 (89.102–90.244) | 8.243 (8.243–8.243) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | attention.wq | BF16 | 8.234 (8.233–8.235) | 309.948 (309.911–309.985) | 89.646 (89.103–90.189) | 8.245 (8.244–8.246) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | attention.wv | MX | 8.233 (8.232–8.234) | 309.978 (309.953–310.004) | 89.602 (89.089–90.116) | 8.244 (8.243–8.245) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | attention.wv | BF16 | 8.231 (8.230–8.231) | 310.060 (310.047–310.073) | 89.713 (89.163–90.263) | 8.242 (8.241–8.242) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | experts.w1 | MX | 8.232 (8.232–8.232) | 310.008 (310.001–310.016) | 89.652 (89.090–90.214) | 8.243 (8.243–8.243) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | experts.w1 | BF16 | 8.237 (8.237–8.237) | 309.818 (309.803–309.833) | 89.568 (89.145–89.992) | 8.248 (8.248–8.249) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | experts.w2 | MX | 8.231 (8.230–8.232) | 310.045 (310.016–310.073) | 89.526 (89.251–89.802) | 8.242 (8.241–8.243) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | experts.w2 | BF16 | 8.226 (8.225–8.227) | 310.227 (310.191–310.263) | 89.432 (88.940–89.924) | 8.237 (8.237–8.238) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | ffn.ffn.w1 | MX | 8.231 (8.231–8.231) | 310.041 (310.038–310.045) | 89.744 (89.100–90.388) | 8.242 (8.242–8.242) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | ffn.ffn.w1 | BF16 | 8.228 (8.227–8.229) | 310.154 (310.111–310.197) | 89.768 (89.317–90.218) | 8.239 (8.238–8.241) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | ffn.ffn.w2 | MX | 8.231 (8.231–8.232) | 310.036 (310.026–310.045) | 89.581 (89.144–90.018) | 8.242 (8.242–8.243) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | ffn.ffn.w2 | BF16 | 8.231 (8.231–8.231) | 310.057 (310.051–310.062) | 89.577 (89.182–89.971) | 8.242 (8.242–8.242) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | shared_experts.w1 | MX | 8.233 (8.231–8.234) | 309.988 (309.943–310.032) | 89.539 (89.064–90.015) | 8.244 (8.243–8.245) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | shared_experts.w1 | BF16 | 8.229 (8.229–8.230) | 310.111 (310.087–310.135) | 89.390 (89.068–89.713) | 8.240 (8.240–8.241) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | shared_experts.w2 | MX | 8.231 (8.230–8.232) | 310.046 (310.002–310.090) | 89.849 (89.372–90.326) | 8.242 (8.241–8.243) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 504 | shared_experts.w2 | BF16 | 8.232 (8.232–8.232) | 309.999 (309.994–310.005) | 89.656 (89.000–90.312) | 8.243 (8.243–8.244) | 53.990 (53.990–53.990) | 54.332 (54.332–54.332) |
| 384 | attention.indexer.wq_b | MX | 7.770 (7.769–7.770) | 313.005 (312.987–313.023) | 90.015 (89.431–90.599) | 7.781 (7.780–7.781) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | attention.indexer.wq_b | BF16 | 7.769 (7.769–7.769) | 313.038 (313.036–313.040) | 89.873 (89.414–90.332) | 7.780 (7.780–7.780) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | attention.wk | MX | 7.769 (7.768–7.769) | 313.053 (313.041–313.064) | 89.698 (89.415–89.980) | 7.780 (7.780–7.780) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | attention.wk | BF16 | 7.767 (7.767–7.768) | 313.106 (313.084–313.128) | 90.014 (89.514–90.514) | 7.778 (7.778–7.779) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | attention.wo | MX | 7.768 (7.766–7.770) | 313.071 (312.994–313.148) | 90.206 (89.660–90.752) | 7.779 (7.777–7.781) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | attention.wo | BF16 | 7.770 (7.769–7.771) | 312.984 (312.944–313.023) | 89.755 (89.267–90.243) | 7.782 (7.781–7.782) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | attention.wq | MX | 7.769 (7.768–7.771) | 313.019 (312.974–313.064) | 89.819 (89.288–90.351) | 7.781 (7.780–7.782) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | attention.wq | BF16 | 7.772 (7.771–7.772) | 312.937 (312.928–312.946) | 89.993 (89.296–90.691) | 7.783 (7.783–7.783) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | attention.wv | MX | 7.768 (7.768–7.769) | 313.064 (313.059–313.069) | 90.018 (89.390–90.646) | 7.779 (7.779–7.780) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | attention.wv | BF16 | 7.769 (7.768–7.769) | 313.049 (313.036–313.062) | 90.025 (89.817–90.233) | 7.780 (7.780–7.780) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | experts.w1 | MX | 7.770 (7.770–7.770) | 312.985 (312.980–312.990) | 90.608 (90.212–91.003) | 7.781 (7.781–7.781) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | experts.w1 | BF16 | 7.771 (7.770–7.772) | 312.945 (312.900–312.989) | 90.851 (90.634–91.067) | 7.782 (7.781–7.783) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | experts.w2 | MX | 7.770 (7.768–7.771) | 313.010 (312.946–313.073) | 90.563 (89.969–91.157) | 7.781 (7.779–7.782) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | experts.w2 | BF16 | 7.761 (7.761–7.761) | 313.343 (313.342–313.345) | 90.608 (89.989–91.228) | 7.772 (7.772–7.773) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | ffn.ffn.w1 | MX | 7.769 (7.768–7.769) | 313.047 (313.029–313.066) | 90.686 (90.144–91.227) | 7.780 (7.779–7.780) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | ffn.ffn.w1 | BF16 | 7.768 (7.768–7.769) | 313.059 (313.059–313.059) | 90.667 (90.286–91.048) | 7.780 (7.779–7.780) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | ffn.ffn.w2 | MX | 7.769 (7.768–7.770) | 313.046 (313.013–313.078) | 90.657 (90.244–91.070) | 7.780 (7.779–7.781) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | ffn.ffn.w2 | BF16 | 7.770 (7.770–7.771) | 312.979 (312.940–313.019) | 90.513 (90.313–90.714) | 7.782 (7.781–7.783) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | shared_experts.w1 | MX | 7.769 (7.769–7.770) | 313.023 (313.009–313.038) | 90.427 (89.926–90.928) | 7.780 (7.780–7.781) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | shared_experts.w1 | BF16 | 7.769 (7.768–7.770) | 313.044 (313.008–313.079) | 90.604 (89.851–91.357) | 7.780 (7.779–7.781) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | shared_experts.w2 | MX | 7.771 (7.770–7.771) | 312.973 (312.957–312.990) | 90.631 (89.910–91.353) | 7.782 (7.781–7.782) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |
| 384 | shared_experts.w2 | BF16 | 7.769 (7.769–7.769) | 313.042 (313.035–313.048) | 90.550 (90.112–90.988) | 7.780 (7.780–7.780) | 53.974 (53.974–53.974) | 54.332 (54.332–54.332) |

## Evidence and exclusions

Wheel SHA-256 `1745dab79d4de7810666f6ca232179ffc24d29c4afd61c8aece501d06692c950`. SHA-256 of the 24 private JSON files concatenated in filename order `68ba11ec106c1d7d3cbdfd3dc8758952a2b8d3326f994cdc31dfff1d293789af`. Exclude the following prompt digests from future draws.

- 2,552 tokens `8acb9dac17adbb458db5b07a52fe0b79b291182fffe165f4ba90e4ff28a8677c`
- 2,432 tokens `67c81e1a716590037d6007f2144119eeff2cf2d225c31ea4d38cff7b7ebe2f31`

<details>
<summary>Local changed words by layer on both prompts</summary>

Columns give the first 512 rows, the named residual width and one decode row. IDs are the checkpoint layer indices. Output widths differ, so use normalized rates to compare across sites.

| Tail | Layer | Operand | 512 | Residual | Decode |
|---|---|---|---|---|---|
| 504 | 1 | ffn.ffn.w1 | 5789624 | 5702146 | 11323 |
| 504 | 1 | ffn.ffn.w2 | 1426773 | 1404858 | 2853 |
| 504 | 3 | ffn.ffn.w1 | 5652546 | 5580571 | 10978 |
| 504 | 3 | ffn.ffn.w2 | 1427469 | 1400216 | 2775 |
| 504 | 5 | attention.indexer.wq_b | 230836 | 225858 | 451 |
| 504 | 5 | attention.wk | 119092 | 116819 | 231 |
| 504 | 5 | attention.wo | 1497620 | 1467548 | 2934 |
| 504 | 5 | attention.wq | 1913285 | 1880418 | 3766 |
| 504 | 5 | attention.wv | 117090 | 115915 | 227 |
| 504 | 5 | experts.w1 | 376431 | 370242 | 738 |
| 504 | 5 | experts.w2 | 347109 | 336931 | 688 |
| 504 | 5 | shared_experts.w1 | 1921888 | 1896515 | 3740 |
| 504 | 5 | shared_experts.w2 | 1464577 | 1439632 | 2885 |
| 504 | 7 | experts.w1 | 344286 | 338953 | 713 |
| 504 | 7 | experts.w2 | 333355 | 326908 | 682 |
| 504 | 7 | shared_experts.w1 | 1914163 | 1887518 | 3755 |
| 504 | 7 | shared_experts.w2 | 1460521 | 1436241 | 2846 |
| 504 | 9 | experts.w1 | 363518 | 353890 | 737 |
| 504 | 9 | experts.w2 | 325352 | 312755 | 696 |
| 504 | 9 | shared_experts.w1 | 1923196 | 1897006 | 3773 |
| 504 | 9 | shared_experts.w2 | 1464275 | 1441552 | 2909 |
| 504 | 12 | attention.indexer.wq_b | 236281 | 231623 | 452 |
| 504 | 12 | attention.wk | 117449 | 115349 | 227 |
| 504 | 12 | attention.wo | 1495815 | 1475843 | 2941 |
| 504 | 12 | attention.wq | 1916214 | 1880116 | 3728 |
| 504 | 12 | attention.wv | 116623 | 114997 | 231 |
| 504 | 12 | experts.w1 | 369975 | 360418 | 731 |
| 504 | 12 | experts.w2 | 334443 | 322073 | 699 |
| 504 | 12 | shared_experts.w1 | 1926111 | 1898370 | 3734 |
| 504 | 12 | shared_experts.w2 | 1467013 | 1443365 | 2868 |
| 504 | 14 | experts.w1 | 360151 | 349586 | 741 |
| 504 | 14 | experts.w2 | 323833 | 311082 | 680 |
| 504 | 14 | shared_experts.w1 | 1912625 | 1883188 | 3775 |
| 504 | 14 | shared_experts.w2 | 1465091 | 1442370 | 2902 |
| 504 | 16 | experts.w1 | 365548 | 356311 | 718 |
| 504 | 16 | experts.w2 | 334425 | 326292 | 674 |
| 504 | 16 | shared_experts.w1 | 1920466 | 1893181 | 3764 |
| 504 | 16 | shared_experts.w2 | 1469477 | 1443544 | 2891 |
| 504 | 18 | experts.w1 | 369217 | 356926 | 723 |
| 504 | 18 | experts.w2 | 331887 | 316861 | 660 |
| 504 | 18 | shared_experts.w1 | 1905679 | 1876407 | 3783 |
| 504 | 18 | shared_experts.w2 | 1473820 | 1451617 | 2865 |
| 504 | 21 | attention.indexer.wq_b | 230154 | 226502 | 440 |
| 504 | 21 | attention.wk | 115135 | 112959 | 220 |
| 504 | 21 | attention.wo | 1512097 | 1492386 | 2978 |
| 504 | 21 | attention.wq | 1911224 | 1876383 | 3738 |
| 504 | 21 | attention.wv | 118504 | 116094 | 228 |
| 504 | 21 | experts.w1 | 376402 | 364594 | 731 |
| 504 | 21 | experts.w2 | 344920 | 327596 | 664 |
| 504 | 21 | shared_experts.w1 | 1916495 | 1885161 | 3781 |
| 504 | 21 | shared_experts.w2 | 1476651 | 1456601 | 2853 |
| 504 | 23 | experts.w1 | 368939 | 356552 | 731 |
| 504 | 23 | experts.w2 | 326143 | 308984 | 666 |
| 504 | 23 | shared_experts.w1 | 1918121 | 1886172 | 3761 |
| 504 | 23 | shared_experts.w2 | 1476927 | 1454727 | 2895 |
| 504 | 25 | experts.w1 | 376619 | 356679 | 722 |
| 504 | 25 | experts.w2 | 337468 | 306239 | 595 |
| 504 | 25 | shared_experts.w1 | 1914919 | 1881920 | 3737 |
| 504 | 25 | shared_experts.w2 | 1488573 | 1464369 | 2908 |
| 504 | 27 | experts.w1 | 375155 | 362753 | 726 |
| 504 | 27 | experts.w2 | 343580 | 327061 | 680 |
| 504 | 27 | shared_experts.w1 | 1904626 | 1875404 | 3756 |
| 504 | 27 | shared_experts.w2 | 1491746 | 1471284 | 2943 |
| 504 | 30 | attention.indexer.wq_b | 231616 | 226559 | 450 |
| 504 | 30 | attention.wk | 113769 | 111419 | 220 |
| 504 | 30 | attention.wo | 1525065 | 1504939 | 3003 |
| 504 | 30 | attention.wq | 1923103 | 1883235 | 3729 |
| 504 | 30 | attention.wv | 116882 | 115092 | 229 |
| 504 | 30 | experts.w1 | 375174 | 362985 | 738 |
| 504 | 30 | experts.w2 | 346169 | 329592 | 657 |
| 504 | 30 | shared_experts.w1 | 1919717 | 1885698 | 3727 |
| 504 | 30 | shared_experts.w2 | 1489437 | 1469531 | 2934 |
| 504 | 32 | experts.w1 | 374836 | 369153 | 725 |
| 504 | 32 | experts.w2 | 348188 | 343607 | 682 |
| 504 | 32 | shared_experts.w1 | 1908393 | 1884092 | 3758 |
| 504 | 32 | shared_experts.w2 | 1495000 | 1471130 | 2898 |
| 504 | 34 | experts.w1 | 372496 | 355584 | 702 |
| 504 | 34 | experts.w2 | 338474 | 310311 | 591 |
| 504 | 34 | shared_experts.w1 | 1918417 | 1890669 | 3757 |
| 504 | 34 | shared_experts.w2 | 1490528 | 1466600 | 2856 |
| 504 | 36 | experts.w1 | 377461 | 371688 | 736 |
| 504 | 36 | experts.w2 | 356326 | 349967 | 691 |
| 504 | 36 | shared_experts.w1 | 1886091 | 1859226 | 3747 |
| 504 | 36 | shared_experts.w2 | 1492593 | 1469877 | 2926 |
| 504 | 39 | attention.indexer.wq_b | 235878 | 229805 | 462 |
| 504 | 39 | attention.wk | 112600 | 110789 | 218 |
| 504 | 39 | attention.wo | 1521662 | 1499422 | 2983 |
| 504 | 39 | attention.wq | 1918753 | 1880346 | 3781 |
| 504 | 39 | attention.wv | 118396 | 117123 | 227 |
| 504 | 39 | experts.w1 | 372337 | 358203 | 718 |
| 504 | 39 | experts.w2 | 335880 | 313676 | 624 |
| 504 | 39 | shared_experts.w1 | 1923077 | 1888071 | 3732 |
| 504 | 39 | shared_experts.w2 | 1493585 | 1474531 | 2937 |
| 504 | 41 | experts.w1 | 373726 | 369939 | 732 |
| 504 | 41 | experts.w2 | 346086 | 345404 | 690 |
| 504 | 41 | shared_experts.w1 | 1922629 | 1894292 | 3766 |
| 504 | 41 | shared_experts.w2 | 1492039 | 1469821 | 2889 |
| 504 | 43 | experts.w1 | 374523 | 363922 | 692 |
| 504 | 43 | experts.w2 | 344767 | 332130 | 627 |
| 504 | 43 | shared_experts.w1 | 1907494 | 1883891 | 3765 |
| 504 | 43 | shared_experts.w2 | 1486380 | 1461673 | 2903 |
| 504 | 45 | experts.w1 | 377065 | 371531 | 740 |
| 504 | 45 | experts.w2 | 355669 | 350456 | 696 |
| 504 | 45 | shared_experts.w1 | 1849562 | 1823946 | 3636 |
| 504 | 45 | shared_experts.w2 | 1485223 | 1460906 | 2915 |
| 504 | 48 | attention.indexer.wq_b | 226202 | 221478 | 442 |
| 504 | 48 | attention.wk | 112942 | 110203 | 217 |
| 504 | 48 | attention.wo | 1509992 | 1489772 | 2961 |
| 504 | 48 | attention.wq | 1917891 | 1888728 | 3774 |
| 504 | 48 | attention.wv | 120929 | 119892 | 242 |
| 504 | 48 | experts.w1 | 377604 | 372110 | 744 |
| 504 | 48 | experts.w2 | 356402 | 351163 | 711 |
| 504 | 48 | shared_experts.w1 | 1910502 | 1878910 | 3759 |
| 504 | 48 | shared_experts.w2 | 1494952 | 1472178 | 2909 |
| 504 | 50 | experts.w1 | 377793 | 371403 | 742 |
| 504 | 50 | experts.w2 | 360044 | 353567 | 700 |
| 504 | 50 | shared_experts.w1 | 1914017 | 1888112 | 3752 |
| 504 | 50 | shared_experts.w2 | 1492552 | 1469010 | 2900 |
| 504 | 52 | experts.w1 | 378625 | 369951 | 727 |
| 504 | 52 | experts.w2 | 358016 | 351597 | 679 |
| 504 | 52 | shared_experts.w1 | 1906376 | 1880673 | 3745 |
| 504 | 52 | shared_experts.w2 | 1491529 | 1467758 | 2906 |
| 504 | 54 | experts.w1 | 377768 | 369267 | 737 |
| 504 | 54 | experts.w2 | 356175 | 351203 | 693 |
| 504 | 54 | shared_experts.w1 | 1910616 | 1881266 | 3702 |
| 504 | 54 | shared_experts.w2 | 1496030 | 1474009 | 2942 |
| 504 | 57 | attention.indexer.wq_b | 235926 | 232183 | 457 |
| 504 | 57 | attention.wk | 113074 | 109785 | 219 |
| 504 | 57 | attention.wo | 1492898 | 1473229 | 2899 |
| 504 | 57 | attention.wq | 1929970 | 1900997 | 3794 |
| 504 | 57 | attention.wv | 120394 | 119205 | 238 |
| 504 | 57 | experts.w1 | 378696 | 369456 | 741 |
| 504 | 57 | experts.w2 | 359478 | 352415 | 712 |
| 504 | 57 | shared_experts.w1 | 1896169 | 1865739 | 3721 |
| 504 | 57 | shared_experts.w2 | 1496925 | 1473163 | 2923 |
| 504 | 59 | experts.w1 | 378655 | 370328 | 727 |
| 504 | 59 | experts.w2 | 361831 | 355705 | 715 |
| 504 | 59 | shared_experts.w1 | 1914718 | 1885508 | 3793 |
| 504 | 59 | shared_experts.w2 | 1493872 | 1470746 | 2897 |
| 504 | 61 | experts.w1 | 378445 | 370199 | 732 |
| 504 | 61 | experts.w2 | 360085 | 353707 | 703 |
| 504 | 61 | shared_experts.w1 | 1921502 | 1886712 | 3783 |
| 504 | 61 | shared_experts.w2 | 1486635 | 1463711 | 2918 |
| 504 | 64 | attention.indexer.wq_b | 231517 | 227412 | 443 |
| 504 | 64 | attention.wk | 112321 | 108644 | 226 |
| 504 | 64 | attention.wo | 1498137 | 1477246 | 2902 |
| 504 | 64 | attention.wq | 1905273 | 1878426 | 3701 |
| 504 | 64 | attention.wv | 123049 | 121760 | 240 |
| 504 | 64 | experts.w1 | 376643 | 370794 | 738 |
| 504 | 64 | experts.w2 | 354400 | 348444 | 672 |
| 504 | 64 | shared_experts.w1 | 1882289 | 1856440 | 3710 |
| 504 | 64 | shared_experts.w2 | 1489167 | 1463314 | 2860 |
| 504 | 66 | experts.w1 | 375433 | 369852 | 728 |
| 504 | 66 | experts.w2 | 355544 | 350732 | 668 |
| 504 | 66 | shared_experts.w1 | 1866773 | 1843940 | 3681 |
| 504 | 66 | shared_experts.w2 | 1481592 | 1456748 | 2892 |
| 504 | 69 | ffn.ffn.w1 | 5531347 | 5463343 | 10902 |
| 504 | 69 | ffn.ffn.w2 | 1447278 | 1407924 | 2880 |
| 504 | 71 | ffn.ffn.w1 | 5528026 | 5440492 | 10873 |
| 504 | 71 | ffn.ffn.w2 | 1438656 | 1417344 | 2808 |
| 384 | 1 | ffn.ffn.w1 | 5784248 | 4338785 | 11281 |
| 384 | 1 | ffn.ffn.w2 | 1426410 | 1070700 | 2802 |
| 384 | 3 | ffn.ffn.w1 | 5651932 | 4255116 | 11102 |
| 384 | 3 | ffn.ffn.w2 | 1426151 | 1066711 | 2770 |
| 384 | 5 | attention.indexer.wq_b | 230747 | 172011 | 451 |
| 384 | 5 | attention.wk | 118808 | 89221 | 231 |
| 384 | 5 | attention.wo | 1496705 | 1118240 | 2911 |
| 384 | 5 | attention.wq | 1913427 | 1432707 | 3755 |
| 384 | 5 | attention.wv | 117268 | 88309 | 220 |
| 384 | 5 | experts.w1 | 376412 | 282226 | 739 |
| 384 | 5 | experts.w2 | 348003 | 257681 | 646 |
| 384 | 5 | shared_experts.w1 | 1921599 | 1444969 | 3763 |
| 384 | 5 | shared_experts.w2 | 1464029 | 1096967 | 2857 |
| 384 | 7 | experts.w1 | 343459 | 255320 | 687 |
| 384 | 7 | experts.w2 | 334222 | 248837 | 695 |
| 384 | 7 | shared_experts.w1 | 1913997 | 1437821 | 3745 |
| 384 | 7 | shared_experts.w2 | 1458432 | 1092853 | 2900 |
| 384 | 9 | experts.w1 | 362831 | 269998 | 681 |
| 384 | 9 | experts.w2 | 325210 | 238963 | 599 |
| 384 | 9 | shared_experts.w1 | 1923332 | 1445449 | 3768 |
| 384 | 9 | shared_experts.w2 | 1464739 | 1098877 | 2890 |
| 384 | 12 | attention.indexer.wq_b | 236696 | 176426 | 453 |
| 384 | 12 | attention.wk | 117448 | 87896 | 217 |
| 384 | 12 | attention.wo | 1495674 | 1124294 | 2932 |
| 384 | 12 | attention.wq | 1916618 | 1433803 | 3729 |
| 384 | 12 | attention.wv | 116732 | 87609 | 222 |
| 384 | 12 | experts.w1 | 369915 | 274538 | 723 |
| 384 | 12 | experts.w2 | 334695 | 245368 | 639 |
| 384 | 12 | shared_experts.w1 | 1926248 | 1446699 | 3773 |
| 384 | 12 | shared_experts.w2 | 1467187 | 1100465 | 2873 |
| 384 | 14 | experts.w1 | 361202 | 266826 | 760 |
| 384 | 14 | experts.w2 | 324034 | 237547 | 640 |
| 384 | 14 | shared_experts.w1 | 1912399 | 1433848 | 3705 |
| 384 | 14 | shared_experts.w2 | 1465236 | 1097771 | 2855 |
| 384 | 16 | experts.w1 | 365544 | 271489 | 718 |
| 384 | 16 | experts.w2 | 335312 | 248175 | 650 |
| 384 | 16 | shared_experts.w1 | 1920881 | 1442185 | 3742 |
| 384 | 16 | shared_experts.w2 | 1469224 | 1099766 | 2841 |
| 384 | 18 | experts.w1 | 369969 | 272428 | 683 |
| 384 | 18 | experts.w2 | 333313 | 241521 | 600 |
| 384 | 18 | shared_experts.w1 | 1905246 | 1429950 | 3730 |
| 384 | 18 | shared_experts.w2 | 1473083 | 1105745 | 2858 |
| 384 | 21 | attention.indexer.wq_b | 230314 | 172449 | 469 |
| 384 | 21 | attention.wk | 115039 | 86117 | 226 |
| 384 | 21 | attention.wo | 1512384 | 1137332 | 2954 |
| 384 | 21 | attention.wq | 1910929 | 1430533 | 3739 |
| 384 | 21 | attention.wv | 118342 | 88614 | 230 |
| 384 | 21 | experts.w1 | 376506 | 277736 | 732 |
| 384 | 21 | experts.w2 | 345948 | 249715 | 655 |
| 384 | 21 | shared_experts.w1 | 1915685 | 1435257 | 3760 |
| 384 | 21 | shared_experts.w2 | 1476393 | 1110158 | 2872 |
| 384 | 23 | experts.w1 | 368902 | 271628 | 712 |
| 384 | 23 | experts.w2 | 326485 | 236320 | 653 |
| 384 | 23 | shared_experts.w1 | 1918652 | 1436424 | 3716 |
| 384 | 23 | shared_experts.w2 | 1476531 | 1108502 | 2879 |
| 384 | 25 | experts.w1 | 376934 | 271550 | 660 |
| 384 | 25 | experts.w2 | 338033 | 233742 | 553 |
| 384 | 25 | shared_experts.w1 | 1913831 | 1435032 | 3765 |
| 384 | 25 | shared_experts.w2 | 1488219 | 1115670 | 2917 |
| 384 | 27 | experts.w1 | 375562 | 276415 | 721 |
| 384 | 27 | experts.w2 | 343713 | 248785 | 677 |
| 384 | 27 | shared_experts.w1 | 1905203 | 1428662 | 3763 |
| 384 | 27 | shared_experts.w2 | 1492132 | 1121065 | 2920 |
| 384 | 30 | attention.indexer.wq_b | 232007 | 172112 | 448 |
| 384 | 30 | attention.wk | 113222 | 84973 | 231 |
| 384 | 30 | attention.wo | 1525557 | 1146308 | 3003 |
| 384 | 30 | attention.wq | 1923999 | 1434355 | 3710 |
| 384 | 30 | attention.wv | 116784 | 87613 | 222 |
| 384 | 30 | experts.w1 | 375643 | 276680 | 701 |
| 384 | 30 | experts.w2 | 346455 | 251126 | 659 |
| 384 | 30 | shared_experts.w1 | 1919788 | 1436943 | 3720 |
| 384 | 30 | shared_experts.w2 | 1489019 | 1119809 | 2916 |
| 384 | 32 | experts.w1 | 374598 | 281462 | 730 |
| 384 | 32 | experts.w2 | 347804 | 262025 | 682 |
| 384 | 32 | shared_experts.w1 | 1909504 | 1435105 | 3755 |
| 384 | 32 | shared_experts.w2 | 1495087 | 1121166 | 2920 |
| 384 | 34 | experts.w1 | 372387 | 270706 | 687 |
| 384 | 34 | experts.w2 | 338937 | 235697 | 605 |
| 384 | 34 | shared_experts.w1 | 1918663 | 1441047 | 3730 |
| 384 | 34 | shared_experts.w2 | 1490253 | 1116429 | 2896 |
| 384 | 36 | experts.w1 | 377893 | 283353 | 742 |
| 384 | 36 | experts.w2 | 356465 | 266395 | 697 |
| 384 | 36 | shared_experts.w1 | 1886997 | 1416610 | 3723 |
| 384 | 36 | shared_experts.w2 | 1492552 | 1120236 | 2932 |
| 384 | 39 | attention.indexer.wq_b | 236139 | 175381 | 449 |
| 384 | 39 | attention.wk | 112602 | 84072 | 224 |
| 384 | 39 | attention.wo | 1521566 | 1142709 | 2986 |
| 384 | 39 | attention.wq | 1919385 | 1434219 | 3674 |
| 384 | 39 | attention.wv | 118560 | 89288 | 227 |
| 384 | 39 | experts.w1 | 373611 | 272435 | 688 |
| 384 | 39 | experts.w2 | 337123 | 238037 | 591 |
| 384 | 39 | shared_experts.w1 | 1924494 | 1439491 | 3750 |
| 384 | 39 | shared_experts.w2 | 1493525 | 1122511 | 2904 |
| 384 | 41 | experts.w1 | 374162 | 281599 | 730 |
| 384 | 41 | experts.w2 | 346043 | 262855 | 692 |
| 384 | 41 | shared_experts.w1 | 1921966 | 1443393 | 3739 |
| 384 | 41 | shared_experts.w2 | 1492155 | 1120212 | 2934 |
| 384 | 43 | experts.w1 | 374469 | 276760 | 728 |
| 384 | 43 | experts.w2 | 344166 | 252559 | 653 |
| 384 | 43 | shared_experts.w1 | 1907470 | 1435356 | 3724 |
| 384 | 43 | shared_experts.w2 | 1486436 | 1112744 | 2900 |
| 384 | 45 | experts.w1 | 377020 | 283068 | 745 |
| 384 | 45 | experts.w2 | 356231 | 266658 | 701 |
| 384 | 45 | shared_experts.w1 | 1849016 | 1389799 | 3490 |
| 384 | 45 | shared_experts.w2 | 1485668 | 1112711 | 2894 |
| 384 | 48 | attention.indexer.wq_b | 226451 | 168875 | 437 |
| 384 | 48 | attention.wk | 112983 | 83755 | 209 |
| 384 | 48 | attention.wo | 1509829 | 1134845 | 2976 |
| 384 | 48 | attention.wq | 1919255 | 1438985 | 3770 |
| 384 | 48 | attention.wv | 121053 | 91455 | 242 |
| 384 | 48 | experts.w1 | 377789 | 283492 | 725 |
| 384 | 48 | experts.w2 | 356801 | 267202 | 688 |
| 384 | 48 | shared_experts.w1 | 1910243 | 1432550 | 3705 |
| 384 | 48 | shared_experts.w2 | 1494302 | 1121154 | 2946 |
| 384 | 50 | experts.w1 | 377851 | 283046 | 740 |
| 384 | 50 | experts.w2 | 360542 | 269559 | 690 |
| 384 | 50 | shared_experts.w1 | 1914964 | 1439072 | 3755 |
| 384 | 50 | shared_experts.w2 | 1492789 | 1118685 | 2917 |
| 384 | 52 | experts.w1 | 378297 | 281984 | 739 |
| 384 | 52 | experts.w2 | 357428 | 267684 | 695 |
| 384 | 52 | shared_experts.w1 | 1906064 | 1433490 | 3784 |
| 384 | 52 | shared_experts.w2 | 1491519 | 1118124 | 2944 |
| 384 | 54 | experts.w1 | 377732 | 281328 | 730 |
| 384 | 54 | experts.w2 | 356354 | 267339 | 699 |
| 384 | 54 | shared_experts.w1 | 1909974 | 1433189 | 3732 |
| 384 | 54 | shared_experts.w2 | 1495743 | 1122862 | 2942 |
| 384 | 57 | attention.indexer.wq_b | 235896 | 177083 | 460 |
| 384 | 57 | attention.wk | 112922 | 83541 | 214 |
| 384 | 57 | attention.wo | 1492554 | 1121940 | 2910 |
| 384 | 57 | attention.wq | 1930408 | 1448835 | 3777 |
| 384 | 57 | attention.wv | 120237 | 90749 | 233 |
| 384 | 57 | experts.w1 | 377955 | 281717 | 722 |
| 384 | 57 | experts.w2 | 359101 | 268674 | 661 |
| 384 | 57 | shared_experts.w1 | 1897073 | 1422219 | 3681 |
| 384 | 57 | shared_experts.w2 | 1496978 | 1122788 | 2923 |
| 384 | 59 | experts.w1 | 378452 | 282770 | 742 |
| 384 | 59 | experts.w2 | 361377 | 271543 | 717 |
| 384 | 59 | shared_experts.w1 | 1914852 | 1437186 | 3757 |
| 384 | 59 | shared_experts.w2 | 1492440 | 1120589 | 2912 |
| 384 | 61 | experts.w1 | 378362 | 282026 | 723 |
| 384 | 61 | experts.w2 | 359822 | 268773 | 656 |
| 384 | 61 | shared_experts.w1 | 1923465 | 1437243 | 3785 |
| 384 | 61 | shared_experts.w2 | 1486237 | 1115295 | 2922 |
| 384 | 64 | attention.indexer.wq_b | 231501 | 173613 | 455 |
| 384 | 64 | attention.wk | 111970 | 82814 | 217 |
| 384 | 64 | attention.wo | 1497699 | 1125694 | 2926 |
| 384 | 64 | attention.wq | 1906483 | 1432109 | 3694 |
| 384 | 64 | attention.wv | 123042 | 92659 | 235 |
| 384 | 64 | experts.w1 | 376611 | 282467 | 739 |
| 384 | 64 | experts.w2 | 354450 | 265101 | 620 |
| 384 | 64 | shared_experts.w1 | 1882037 | 1415769 | 3698 |
| 384 | 64 | shared_experts.w2 | 1488623 | 1113602 | 2884 |
| 384 | 66 | experts.w1 | 375365 | 281472 | 742 |
| 384 | 66 | experts.w2 | 355127 | 267769 | 657 |
| 384 | 66 | shared_experts.w1 | 1867475 | 1405713 | 3658 |
| 384 | 66 | shared_experts.w2 | 1481674 | 1109655 | 2888 |
| 384 | 69 | ffn.ffn.w1 | 5533746 | 4159730 | 10889 |
| 384 | 69 | ffn.ffn.w2 | 1444143 | 1071670 | 2732 |
| 384 | 71 | ffn.ffn.w1 | 5528338 | 4146903 | 10925 |
| 384 | 71 | ffn.ffn.w2 | 1438176 | 1080122 | 2820 |

</details>
