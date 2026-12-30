# Nano residual reads and writes in a fused graph

**Retain the combined write and first normalized read.** On one MI210, short single-request decode improved 4.25–4.49% across English and code and both launch orders. Reading and normalizing alone gained 2.36–2.43%. Absolute peak allocation was identical. Both paths saved time, but only the combined change passed the [predeclared screen for #78](https://github.com/n1024829/vllm-mi250/issues/78). The [earlier writer-only rejection](2026-12-25-nano-decode-fusion-round-1.md) stands.

## Scope

Job 12644 ran on 29 December 2026 at [3dae29b](https://github.com/n1024829/vllm-mi250/commit/3dae29ba6281d898aea1e5d85b0c29946e05fa13). All arms used an ordered TP1 target graph with convolution/SiLU and gated RMS enabled, the original router, a 4,096 context and 512-token budget. No speculative decoding, cached FP32 vocabulary head or optimized 4K prefill. The timings are specific to this control. The separate combined short graph test below measures the incremental benefit on a faster baseline.

### Residual work per token

The [retained short graph](https://github.com/n1024829/vllm-mi250/pull/275) in MI210 job 12865 had 4,214 events on both English and code. I matched the 4,131 non-buffer operations in first and steady decode by sequence digest (`912ebed28dd3…`). The graph had 129 ordered RMS scales. Of those, 101 had the same twelve-operation sequence around the scale, including two stream additions and both BF16 rounding boundaries. The other 28 were expert normalizations. Immediately before 72 of the residual reads, 44 writers had six launches and 28 had five because the update was already FP32. These 1,616 occurrences are disjoint. They describe the retained graph with router and cached vocabulary. The isolated screen below holds convolution and gated RMS fixed and leaves routing on the original path.

| Residual chain | Read launches | Separate writer launches | Total | Logical vector traffic per token |
| --- | ---: | ---: | ---: | ---: |
| A · Ordered | 1,212 | 404 | 1,616 | 58.13 MiB |
| B · Fused read | 303 | 404 | 707 | 29.13 MiB |
| C · Write and first read together | 303 | 0 | 303 | 6.59 MiB |

B and C are source estimates. Each uses one preparation, the same ordered RMS scale and one final scale and weight kernel per read. C still commits all 72 BF16 stream updates. It passes the normalized result only to the next reader, checking tensor identity and order. The other 29 reads run independently.

For each of 3,072 hidden coordinates, count one read of each input vector and one write of each result per operation. Count three streams even on expanded input, a broadcast update once, and omit scalar and three-element coefficients. A costs 114 bytes per read. A and B cost 112 bytes per writer plus six for a BF16 update cast. B and C read for 16 bytes per coordinate. C adds six bytes per stream triplet written and two or four to load the update. Actual HBM transactions depend on caching and broadcast reuse. The launch counts and traffic estimates alone do not predict speedup.

## Device checks

All eight synthetic cases passed on the MI210, including one and four rows, contiguous and expanded streams, and FP32 and BF16 updates. Each case compared updated streams and normalized BF16 results bitwise and checked that the input stayed intact.

For A, B and C the model ran English, code, the 4,088 + 8 boundary and English again. Each arm captured three times and replayed 193 times across the four requests. The 196 recorded decode steps per arm matched on residual and recurrent state, sparse indices and attention outputs. Routes, greedy tokens, selected scores and stops matched exactly across arms. Short outputs also passed the frozen reference checks including the 0.10 nat chosen-score limit. The boundary check is a comparison between arms. It does not qualify long-prompt performance.

Each timed graph verified 72 writes. A and B launched 101 reads separately. C served 72 of those from the writer and issued 29 separately. Each warm-up and capture retained the pair of 32 convolution and 32 gated RMS calls. The timed arms ran in A1 B1 C1 C2 B2 A2 order. Each used a fresh graph, a warm-up per input and three uninstrumented trials of 64 tokens per input with no recapture and 503 total replays. The medians and ranges below include all three trials. Decode measures the 63 intervals after the first token.

| Arm | Input | Decode tokens/s | TTFT s | Elapsed s | Peak MiB |
| --- | --- | --- | --- | --- | ---: |
| A1 | english | 15.0952 (15.0948–15.0962) | 0.8723 (0.8721–0.8752) | 5.0459 (5.0454–5.0487) | 54645.853 |
| A1 | code | 15.0954 (15.0937–15.0981) | 1.0084 (1.0060–1.0085) | 5.1811 (5.1795–5.1825) | 54645.853 |
| B1 | english | 15.4521 (15.4512–15.4548) | 0.8686 (0.8674–0.8696) | 4.9457 (4.9448–4.9460) | 54645.853 |
| B1 | code | 15.4520 (15.4486–15.4532) | 1.0020 (1.0017–1.0031) | 5.0800 (5.0785–5.0802) | 54645.853 |
| C1 | english | 15.7727 (15.7678–15.7737) | 0.8628 (0.8603–0.8641) | 4.8581 (4.8546–4.8583) | 54645.853 |
| C1 | code | 15.7705 (15.7693–15.7722) | 0.9971 (0.9948–1.0001) | 4.9919 (4.9899–4.9945) | 54645.853 |
| C2 | english | 15.7617 (15.7593–15.7637) | 0.8665 (0.8644–0.8666) | 4.8631 (4.8615–4.8642) | 54645.853 |
| C2 | code | 15.7638 (15.7633–15.7653) | 1.0033 (1.0011–1.0064) | 4.9998 (4.9972–5.0030) | 54645.853 |
| B2 | english | 15.4847 (15.4809–15.4879) | 0.8610 (0.8610–0.8685) | 4.9305 (4.9287–4.9370) | 54645.853 |
| B2 | code | 15.4844 (15.4811–15.4847) | 1.0037 (0.9987–1.0045) | 5.0723 (5.0681–5.0731) | 54645.853 |
| A2 | english | 15.1191 (15.1186–15.1212) | 0.8682 (0.8631–0.8709) | 5.0351 (5.0295–5.0379) | 54645.853 |
| A2 | code | 15.1178 (15.1143–15.1191) | 1.0044 (0.9983–1.0056) | 5.1713 (5.1656–5.1738) | 54645.853 |

The gate required at least 3% higher median decode for each prompt in each order, no peak allocation increase and at most 5% regression in median TTFT or total elapsed time. C saved 0.17–0.19 s per request. The normalized read kernel remains necessary for the 29 unpaired reads. The standalone B graph option was removed.

## Reproduction and limits

- Slurm recorded 0:0 in 14m59s with no visible overlapping allocations on the node.
- Image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
- Wheel SHA256 `3d1f99e1f8e69bfb2e20ad55d22e1384690691cece19b937f3781ee3d1a5f2cb`.
- Matched trace digest `7001bc0ea6082e55782bdd725fdb64905b27eca40296794588deabefa46b6f74`.

Rollback restored the original reader and writer, checked the five short controls and reran both 64-output requests with the original fusion pair. No runtime switch or default changed. The next test included the four-slot guards.

## Combined short graph

**26.285–26.324 tokens/s on one MI210.** Job 12893 on 29 December 2026 UTC measured the same write/read change on top of the [installed fused graph](https://github.com/n1024829/vllm-mi250/pull/268) and [parallel ordered panels](https://github.com/n1024829/vllm-mi250/pull/286). Both arms used the cached FP32 vocabulary head, convolution/SiLU, gated RMS, fused routing, grouped projections, ordered softmax, cleared prompt reuse and the same 80 signed projection sites. G keeps the original residual operations and H substitutes the combined pair. This comparison stands on its own. Its gain cannot be added to that of job 12644.

Run the [#104 target-only workload](https://github.com/n1024829/vllm-mi250/pull/284) with fixed thread placement, a fresh process for G1 H1 H2 G2, one excluded scored warm-up per prompt and three unscored trials. Decode measures 63 intervals between 64 outputs. The table gives medians and ranges with peak allocation and reservation in MiB.

| Prompt | Arm | Decode (tokens/s) | First (ms) | Elapsed (s) | Peak | Reserved |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| english | G1 | 24.241 (24.240–24.245) | 231.965 (231.727–231.971) | 2.831 (2.830–2.831) | 57668.05 | 57816.00 |
| english | H1 | 26.320 (26.318–26.323) | 212.084 (212.082–212.231) | 2.606 (2.605–2.606) | 57668.05 | 57816.00 |
| english | H2 | 26.286 (26.283–26.287) | 212.288 (212.036–212.380) | 2.609 (2.609–2.609) | 57668.05 | 57816.00 |
| english | G2 | 24.237 (24.235–24.238) | 231.430 (231.311–231.654) | 2.831 (2.831–2.831) | 57668.05 | 57816.00 |
| code | G1 | 24.253 (24.253–24.254) | 268.793 (268.750–269.213) | 2.866 (2.866–2.867) | 57668.06 | 57816.00 |
| code | H1 | 26.324 (26.323–26.328) | 245.961 (245.897–246.347) | 2.639 (2.639–2.640) | 57668.06 | 57816.00 |
| code | H2 | 26.285 (26.283–26.285) | 245.805 (245.751–246.042) | 2.643 (2.643–2.643) | 57668.06 | 57816.00 |
| code | G2 | 24.237 (24.235–24.240) | 268.627 (268.483–268.822) | 2.868 (2.868–2.868) | 57668.06 | 57816.00 |

In both orders on both prompts, H's slowest decode trial exceeded G's fastest. Median decode improved 8.45–8.58%, TTFT fell 8.27–8.57% and elapsed fell 7.83–7.95%. Peak and reservation were unchanged. All four passed the comparison requiring higher median decode and separated ranges, no elapsed regression, at most 5% TTFT regression and at most 4 MiB additional peak allocation.

Compare all 101 normalized read outputs and 72 written BF16 streams at each prompt and decode step. The two stale-state runs produced matching sequences of 139 records each across the four workers. Each candidate body consumed all 72 writes and left 29 standalone reads. Scored tokens, chosen scores, top two, routes, attention and recurrent histories matched the frozen control. Check kernel identity, graph replays and unchanged weights, remove the substitutions and repeat the five controls. G2 independently restores the matched graph.

- [fd46ce4](https://github.com/n1024829/vllm-mi250/commit/fd46ce4) integrated at `71c533b7c71f1e66ddc28670faa7a29441e9595c`. The worker used the image above and wheel SHA256 `bddfa114ff09d98350b4a8757fb688e594d673a88a5df9c291e8e3c1a4cc1e3c`.
- Combined residual digest `1f76561b0576f5960779242e957a4132e34a3be907e629ff92ceee7ac09965c9`. Slurm recorded 0:0 in 19m15s with no visible overlapping allocations.
- Diagnostic only. The separate tests below cover four concurrent requests and the packed 4K graph.

## Four concurrent requests and packed 4K decode · 30 December 2026 UTC

**Retain the combined chain for both graphs.** The short four-request and long one-request studies each change only the residual chain on top of convolution/SiLU and gated RMS. Both use [fd46ce4](https://github.com/n1024829/vllm-mi250/commit/fd46ce4) on one MI210 at TP1. A uses separate operations. B combines the write and first normalized read. Fresh A1 B1 B2 A2 workers include a return to the original graph. Report medians and ranges over three trials after warm-up.

### Four short scored requests

Job 12903 uses [the #277 control and checks](https://github.com/n1024829/vllm-mi250/pull/287) with both fusions enabled. Limit the substitution to the four-row body. Both warm-up and capture executed 72 writes. B consumed all 72 first reads and left 29 standalone reads versus 101 for A. Compare exact state, route, attention and output records. After cancelling three requests, verify replay widths 4, 1, 4 for 4, 4 and 54 steps respectively. Verify refill, cache release, rollback and 63 replays per timed burst.

| Arm | Total tokens/s | Each user tokens/s | Each TTFT (s) | Each completion (s) | Free MiB |
| --- | --- | --- | --- | --- | --- |
| A1 | 16.592 (16.591–16.596) | 4.608 (4.607–4.608) | 1.756 (1.752–1.758) | 15.429 (15.426–15.430) | 4578 |
| B1 | 16.839 (16.833–16.841) | 4.680 (4.679–4.680) | 1.740 (1.739–1.743) | 15.203 (15.201–15.208) | 4564 |
| B2 | 16.833 (16.830–16.834) | 4.685 (4.685–4.686) | 1.764 (1.760–1.764) | 15.208 (15.207–15.211) | 4564 |
| A2 | 16.597 (16.593–16.608) | 4.599 (4.599–4.601) | 1.727 (1.723–1.729) | 15.424 (15.414–15.429) | 4578 |

Aggregate output rose 1.49% and 1.42%. Each user gained 1.56% and 1.86% in steady decode. TTFT changed by −0.92% and +2.15%. The scheduler delivered all four users' tokens together. Aggregate divides 256 outputs by elapsed seconds, including TTFT. Each user's decode rate counts 63 intervals after the first token. Peak allocation was 54,734.33 MiB and mapped memory 4,708 MiB throughout.

Private integration `4799023d4066e67b18be26bd6b2db9b2d4e56ce3`, image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, wheel SHA256 `95eb3a3d81a20774d7cbcd458e572d5f2bb8c532f6994061281573260deff16e`. The default profile uses checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` and scalar indexing. No prefix reuse or speculation. Slurm recorded zero exit status and no visible overlapping allocations on the node.

### One long request

Job 12904 uses the [#280 packed graph](https://github.com/n1024829/vllm-mi250/pull/288), signed prefill panels and streamed experts. Verify replay, residual and normalization words, histories, sparse attention, routes, tokens, chosen scores, top two and stops before unscored trials. Generate eight or 128 outputs up to 4,096 total tokens.

| Input | Arm | TTFT (s) | Prompt tokens/s | Decode tokens/s | Elapsed (s) | Peak MiB | Reserved MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4088 | A1 | 17.202 (17.198–17.206) | 237.651 (237.596–237.699) | 14.423 (14.422–14.439) | 17.687 (17.683–17.691) | 55217.09 | 55486 |
| 4088 | B1 | 17.189 (17.185–17.195) | 237.830 (237.739–237.883) | 15.078 (15.069–15.083) | 17.653 (17.649–17.659) | 55217.09 | 55486 |
| 4088 | B2 | 17.188 (17.183–17.189) | 237.837 (237.830–237.904) | 15.068 (15.062–15.073) | 17.653 (17.648–17.653) | 55217.09 | 55486 |
| 4088 | A2 | 17.204 (17.199–17.207) | 237.626 (237.579–237.694) | 14.433 (14.428–14.449) | 17.689 (17.683–17.692) | 55217.09 | 55486 |
| 3968 | A1 | 16.712 (16.705–16.713) | 237.427 (237.427–237.536) | 14.253 (14.250–14.254) | 25.623 (25.615–25.625) | 55217.09 | 55642 |
| 3968 | B1 | 16.702 (16.699–16.708) | 237.582 (237.489–237.622) | 14.895 (14.877–14.895) | 25.228 (25.225–25.245) | 55217.09 | 55642 |
| 3968 | B2 | 16.709 (16.700–16.713) | 237.478 (237.422–237.601) | 14.870 (14.867–14.884) | 25.250 (25.233–25.256) | 55217.09 | 55642 |
| 3968 | A2 | 16.712 (16.710–16.712) | 237.439 (237.436–237.457) | 14.262 (14.259–14.262) | 25.617 (25.615–25.618) | 55217.09 | 55642 |

Private integration `44f89400ac0ac4290048cf5442995a09c80a208a`, image SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, wheel SHA256 `79029c90539d66ad5cc7af138fcf72d23a470a003566c107d30190f4547f0d48`. The default profile uses checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2` and scalar indexing. No prefix reuse or speculation. Slurm recorded zero exit status and no visible overlapping allocations on the node.

Decode gained 4.40–4.54% at 4,088 inputs and 4.26–4.50% at 3,968. With just eight outputs the elapsed gain was about 0.2%. With 128 it was 1.43–1.54%. TTFT changed by less than 0.1%. All decode ranges separated in the expected direction and peak allocation stayed fixed. These results cover separate graphs and do not establish a combined four-long-request gain or change serving defaults.
