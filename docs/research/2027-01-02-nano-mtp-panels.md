# Two-row Nano verification on MI210 · 2 January 2027

**Diagnostic only.** Pairing the narrow projections reduced median target body
time by 2.58–2.78% against ordinary depth one. Median steady decode rose
2.09–2.37% and median elapsed fell 1.80–1.97%. Ranges separated in both
orders on both #104 inputs. Time to first token rose in the first order
and fell in the reverse order. Keep the candidate opt-in for the next
isolated comparison. The [target-only worker](2026-12-31-nano-narrow-two-pass.md)
remained more than twice as fast on these short prompts.

## Scope and correctness

[Issue #468](https://github.com/n1024829/vllm-mi250/issues/468) tests the
[registered comparison](https://github.com/n1024829/vllm-mi250/issues/468#issuecomment-8280429965)
at `99fe6cd2de1ed576cfdab4f8134f0f97781f92c2` on a single 64 GiB MI210.
All workers used the publisher checkpoint `734979ee6f2e51b194a223139ce58b00f7a6dde2`
and pinned vLLM 0.35.0+rocm101 with PyTorch 2.13.0+rocm10.1.0.
The runtime image SHA-256 was `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
The wheel SHA-256 was `492bd61c747c8488911ba79965e3c23b2154cf38fe6387e459f22eabb84e40c8`
at build epoch 1782900000.

- **M** uses the [ordinary official depth-one head](2026-12-30-nano-native-short.md),
  TP1, 4096 context, 512-token chunks, two slots, one live request,
  scalar indexing, no prefix reuse, verification graph and batched GDP.
- **P** sets only `VLLM_CDNA2_NANO_MTP_PANELS=1`. It dispatches both rows
  together at 24 narrow projections, preserving the original per-row FP32
  order. Keep the ordinary vocabulary projection. Exclude shared GDP,
  cached MTP vocabulary, graph fusions and alternative arithmetic.
- **H** uses the separate narrow target-only graph with cached FP32
  vocabulary. H answers the delivery question. Only M versus P isolates
  the two-row change.

[Job 13463](https://github.com/n1024829/vllm-mi250/pull/487#issuecomment-8306435010)
passed all eight device tests. [Job 13471](https://github.com/n1024829/vllm-mi250/pull/487#issuecomment-8306978115)
ran M1, P1, P2, M2. All five short controls and 64-token English and code
agreed exactly across workers on tokens, scores, top two and stops.
The largest chosen-score gap to the [reference](2026-12-28-nano-quality.md)
was 0.057492 nat within the 0.10 nat bound. Prepared inputs, FP32
partials, outputs, routes, gains, sparse IDs and recurrent state agreed.
After a live cancellation at five outputs, the second refill reused both
slots and all five refills matched. Peak allocated and reserved memory
were 55.922 and 56.900 GiB. Free memory reached a low of 4.980 GiB.
P committed 404 blocks and M 405. Both covered two 4096 slots.

The timing run reproduced the five controls before and after each worker.
M and P shared output and acceptance fingerprints. English accepted
24 of 38 full windows and code 25 of 36. Terminal decisions count toward
round time. Lookahead earns no additional deliveries. P exercised all 24
paired projections and the clean M2 rollback exercised none. The final
H2 control also passed. All three jobs passed the merged interval checks
and fresh independent accounting audits.

## Diagnostic delivery on MI210

Job 13475 used fresh H1, M1, P1, P2, M2 and H2 workers in that order. Each cell gives the median and range of three 64-token generations after one excluded scored warmup. Decode covers the 63 intervals following the first token. H is the separate target-only comparison. Compare M1 with P1 and P2 with M2.

### English

| Worker | Decode tokens/s | TTFT ms | Prompt tokens/s | Elapsed s | Allocated GiB | Reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H1 | 31.915 (31.912–31.915) | 172.25 (172.20–172.50) | 34.83 (34.78–34.84) | 2.146 (2.146–2.147) | 56.316 (56.316–56.316) | 56.461 (56.461–56.461) |
| M1 | 13.281 (13.281–13.282) | 706.25 (706.18–706.26) | 8.50 (8.50–8.50) | 5.451 (5.450–5.451) | 54.967 (54.967–54.967) | 55.189 (55.189–55.189) |
| P1 | 13.596 (13.595–13.596) | 708.66 (708.27–708.82) | 8.47 (8.46–8.47) | 5.343 (5.343–5.344) | 54.967 (54.967–54.967) | 55.189 (55.189–55.189) |
| P2 | 13.575 (13.572–13.576) | 712.95 (704.85–713.84) | 8.42 (8.41–8.51) | 5.356 (5.346–5.356) | 54.967 (54.967–54.967) | 55.189 (55.189–55.189) |
| M2 | 13.292 (13.292–13.294) | 715.26 (714.81–715.39) | 8.39 (8.39–8.39) | 5.456 (5.455–5.456) | 54.967 (54.967–54.967) | 55.189 (55.189–55.189) |
| H2 | 31.939 (31.937–31.946) | 172.26 (172.08–172.56) | 34.83 (34.77–34.87) | 2.145 (2.145–2.145) | 56.316 (56.316–56.316) | 56.461 (56.461–56.461) |

Round time divides measured delivery time by 39 rounds. Other columns use a separate scored trace of 38 full nonterminal rounds, excluding prefill, terminal and lookahead windows. Sampling includes vocabulary work. The columns overlap and should not be added.

| Worker | Round ms | Target ms | Draft ms | Sample ms | Vocabulary ms | Postprocess ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | 121.631 (121.618–121.631) | 103.070 (102.807–103.314) | 9.991 (9.956–10.024) | 9.291 (9.264–9.317) | 8.841 (8.812–8.864) | 0.016 (0.014–0.017) |
| P1 | 118.815 (118.813–118.820) | 100.211 (100.008–100.395) | 10.002 (9.976–10.041) | 9.304 (9.271–9.338) | 8.852 (8.824–8.882) | 0.016 (0.015–0.018) |
| P2 | 118.996 (118.991–119.022) | 100.285 (100.070–100.432) | 10.132 (10.098–10.175) | 9.358 (9.331–9.394) | 8.902 (8.883–8.940) | 0.016 (0.015–0.017) |
| M2 | 121.527 (121.513–121.529) | 102.946 (102.835–103.115) | 9.998 (9.970–10.028) | 9.290 (9.265–9.308) | 8.837 (8.813–8.860) | 0.016 (0.015–0.017) |

- M1 then P1 · P versus M changed median decode by +2.37%, elapsed by -1.97% and target time by -2.77%.
- P2 then M2 · P versus M changed median decode by +2.13%, elapsed by -1.83% and target time by -2.58%.

### Code

| Worker | Decode tokens/s | TTFT ms | Prompt tokens/s | Elapsed s | Allocated GiB | Reserved GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| H1 | 31.918 (31.917–31.928) | 199.43 (199.43–199.66) | 35.10 (35.06–35.10) | 2.173 (2.173–2.174) | 56.316 (56.316–56.316) | 56.461 (56.461–56.461) |
| M1 | 13.953 (13.952–13.954) | 810.62 (810.33–811.07) | 8.64 (8.63–8.64) | 5.433 (5.432–5.433) | 54.967 (54.967–54.967) | 55.189 (55.189–55.189) |
| P1 | 14.279 (14.279–14.283) | 811.87 (811.56–811.90) | 8.62 (8.62–8.63) | 5.328 (5.327–5.328) | 54.967 (54.967–54.967) | 55.189 (55.189–55.189) |
| P2 | 14.255 (14.255–14.259) | 817.07 (816.72–818.34) | 8.57 (8.55–8.57) | 5.341 (5.340–5.341) | 54.967 (54.967–54.967) | 55.189 (55.189–55.189) |
| M2 | 13.963 (13.962–13.966) | 819.58 (819.47–820.25) | 8.54 (8.53–8.54) | 5.439 (5.438–5.439) | 54.967 (54.967–54.967) | 55.189 (55.189–55.189) |
| H2 | 31.941 (31.935–31.942) | 199.32 (199.27–199.36) | 35.12 (35.11–35.13) | 2.172 (2.172–2.172) | 56.316 (56.316–56.316) | 56.461 (56.461–56.461) |

Round time divides measured delivery time by 37 rounds. Other columns use a separate scored trace of 36 full nonterminal rounds, excluding prefill, terminal and lookahead windows. Sampling includes vocabulary work. The columns overlap and should not be added.

| Worker | Round ms | Target ms | Draft ms | Sample ms | Vocabulary ms | Postprocess ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | 122.033 (122.024–122.044) | 103.079 (102.899–103.210) | 9.994 (9.959–10.015) | 9.293 (9.270–9.320) | 8.840 (8.814–8.866) | 0.016 (0.015–0.017) |
| P1 | 119.244 (119.209–119.244) | 100.218 (99.961–100.414) | 10.005 (9.962–10.023) | 9.302 (9.261–9.325) | 8.849 (8.814–8.873) | 0.016 (0.014–0.018) |
| P2 | 119.443 (119.414–119.449) | 100.248 (100.071–100.427) | 10.129 (10.112–10.153) | 9.355 (9.316–9.384) | 8.900 (8.873–8.927) | 0.016 (0.014–0.018) |
| M2 | 121.940 (121.920–121.951) | 102.916 (102.770–103.141) | 10.001 (9.964–10.019) | 9.289 (9.254–9.328) | 8.838 (8.802–8.884) | 0.016 (0.014–0.017) |

- M1 then P1 · P versus M changed median decode by +2.34%, elapsed by -1.94% and target time by -2.78%.
- P2 then M2 · P versus M changed median decode by +2.09%, elapsed by -1.80% and target time by -2.59%.

Job 13475 ran from 12:38:50 to 13:16:58 UTC. Both isolation checks found zero overlap. Receipt SHA-256 `2668c2ac56b78f7a7e5a7df39672d85861eaa70bcdc7cde8dc67b8acf54069a0`. Independent audit SHA-256 `473f05f4462598061c4e9698376a87136a3517126c7267973968f02897fccbcf`.

## Decision and rollback

At the observed acceptance rates the target-only decode intervals allow
about 51 ms per English round and 53 ms per code round for depth one to
break even. Divide 63 by H's decode rate and the corresponding round count.
P still spent about 119 ms per round. Keep H for these requests. A
second improvement in the verifier would need its own matched comparison.

Keep P experimental. Single-request results here cannot establish concurrent
serving capacity, performance on long histories or a qualified speed gain.
Before a speed claim, pass the full applicable #105 checks and two clean
passes on the retained configuration. For rollback, unset
`VLLM_CDNA2_NANO_MTP_PANELS` and rebuild M in a fresh worker. Leave defaults
unchanged.
