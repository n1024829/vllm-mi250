# Nano adaptive depth on one MI210 · 26 December 2026

Job 12343 completed 0:0 in 00:41:33 at `4567891fc2907766ce19bd8b2a851185e4725f27`.
Image `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`.
Wheel `29900e5afdacf4985436a31484f54e2a7db96b3f71fafa8f83e3bf9cf1e41575`.

Both adaptive workers passed 20 short state audits each. An audit-only
switch after the first observation exposed scored transitions after
rejection on code, maths and JSON and after acceptance on English and
French. Unscored terminal frames do not count. The timed policy kept its
12-observation minimum. Calibration medians were 12.797 and 12.794 tokens/s.
All 30 timed adaptive trials replayed single rows after two additional
verification replays beyond the decision. Each request restored the
scheduler setting. Prose stopped after one token in all six warmups.

Zero denotes target only, one fixed depth one, and switch adaptive depth.
Order 1 ran zero, one, switch. Order 2 reversed worker and prompt order.
Each timed case used three 64-token trials after warmup. Cells show
median (minimum–maximum), peak allocation and trials with fallback.

| Arm | Case | Decode t/s | TTFT s | Elapsed s | Peak GiB | Trials with fallback |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| zero-1 | code | 13.199 (13.190–13.202) | 0.492 (0.491–0.492) | 5.265 (5.263–5.268) | 53.363 | 0 |
| zero-1 | continuation | 13.197 (13.192–13.198) | 0.511 (0.507–0.511) | 5.285 (5.281–5.286) | 53.363 | 0 |
| zero-1 | edit | 13.196 (13.187–13.201) | 1.030 (1.028–1.033) | 5.807 (5.801–5.808) | 53.408 | 0 |
| zero-1 | passage | 11.277 (11.274–11.277) | 4.104 (4.099–4.113) | 9.692 (9.686–9.700) | 53.700 | 0 |
| zero-1 | weather | 13.199 (13.196–13.201) | 0.389 (0.389–0.389) | 5.162 (5.161–5.163) | 53.363 | 0 |
| one-1 | code | 14.298 (14.294–14.299) | 0.549 (0.548–0.551) | 4.957 (4.954–4.957) | 54.967 | 0 |
| one-1 | continuation | 12.248 (12.248–12.249) | 0.571 (0.570–0.572) | 5.715 (5.714–5.716) | 54.967 | 0 |
| one-1 | edit | 14.295 (14.293–14.301) | 1.129 (1.128–1.132) | 5.536 (5.534–5.540) | 55.012 | 0 |
| one-1 | passage | 13.493 (13.492–13.505) | 4.420 (4.417–4.422) | 9.089 (9.082–9.091) | 55.304 | 0 |
| one-1 | weather | 12.553 (12.552–12.553) | 0.445 (0.444–0.447) | 5.463 (5.463–5.466) | 54.967 | 0 |
| switch-1 | code | 12.811 (12.809–12.812) | 0.573 (0.572–0.574) | 5.490 (5.490–5.491) | 55.046 | 3 |
| switch-1 | continuation | 12.453 (12.441–12.454) | 0.561 (0.561–0.562) | 5.621 (5.620–5.625) | 55.046 | 3 |
| switch-1 | edit | 12.227 (12.220–12.229) | 1.168 (1.167–1.173) | 6.323 (6.320–6.325) | 55.091 | 3 |
| switch-1 | passage | 11.806 (11.799–11.821) | 4.602 (4.347–4.606) | 9.942 (9.676–9.943) | 55.382 | 3 |
| switch-1 | weather | 11.863 (11.861–11.863) | 0.468 (0.467–0.468) | 5.779 (5.778–5.779) | 55.046 | 3 |
| switch-2 | code | 12.832 (12.829–12.833) | 0.547 (0.545–0.547) | 5.457 (5.455–5.457) | 55.046 | 3 |
| switch-2 | continuation | 12.480 (12.480–12.482) | 0.537 (0.536–0.538) | 5.584 (5.584–5.586) | 55.046 | 3 |
| switch-2 | edit | 12.241 (12.238–12.241) | 1.120 (1.118–1.128) | 6.267 (6.266–6.274) | 55.091 | 3 |
| switch-2 | passage | 11.848 (11.847–11.849) | 4.163 (4.159–4.164) | 9.480 (9.476–9.481) | 55.382 | 3 |
| switch-2 | weather | 11.886 (11.885–11.910) | 0.440 (0.440–0.442) | 5.741 (5.732–5.741) | 55.046 | 3 |
| one-2 | code | 14.251 (14.248–14.255) | 0.554 (0.552–0.554) | 4.975 (4.971–4.976) | 54.967 | 0 |
| one-2 | continuation | 12.206 (12.206–12.207) | 0.570 (0.570–0.572) | 5.731 (5.730–5.733) | 54.967 | 0 |
| one-2 | edit | 14.247 (14.246–14.248) | 1.137 (1.135–1.139) | 5.560 (5.557–5.561) | 55.012 | 0 |
| one-2 | passage | 13.460 (13.457–13.461) | 4.441 (4.439–4.445) | 9.121 (9.119–9.127) | 55.304 | 0 |
| one-2 | weather | 12.514 (12.513–12.515) | 0.447 (0.447–0.448) | 5.482 (5.481–5.482) | 54.967 | 0 |
| zero-2 | code | 13.112 (13.111–13.116) | 0.525 (0.524–0.526) | 5.329 (5.329–5.330) | 53.363 | 0 |
| zero-2 | continuation | 13.112 (13.111–13.114) | 0.546 (0.545–0.546) | 5.350 (5.350–5.350) | 53.363 | 0 |
| zero-2 | edit | 13.112 (13.111–13.113) | 1.101 (1.100–1.103) | 5.906 (5.905–5.907) | 53.408 | 0 |
| zero-2 | passage | 11.224 (11.223–11.227) | 4.396 (4.388–4.397) | 10.008 (10.001–10.009) | 53.700 | 0 |
| zero-2 | weather | 13.112 (13.108–13.113) | 0.420 (0.420–0.421) | 5.225 (5.224–5.226) | 53.363 | 0 |

## Relative changes in medians

| Order | Case | Comparison | Decode change | Elapsed change | TTFT change |
| --- | --- | --- | ---: | ---: | ---: |
| 1 | code | one vs zero | +8.33% | -5.86% | +11.63% |
| 1 | continuation | one vs zero | -7.19% | +8.13% | +11.89% |
| 1 | edit | one vs zero | +8.33% | -4.68% | +9.58% |
| 1 | passage | one vs zero | +19.65% | -6.22% | +7.70% |
| 1 | weather | one vs zero | -4.89% | +5.83% | +14.38% |
| 1 | code | switch vs one | -10.40% | +10.77% | +4.25% |
| 1 | continuation | switch vs one | +1.67% | -1.64% | -1.76% |
| 1 | edit | switch vs one | -14.47% | +14.23% | +3.48% |
| 1 | passage | switch vs one | -12.51% | +9.38% | +4.12% |
| 1 | weather | switch vs one | -5.50% | +5.78% | +5.19% |
| 1 | code | switch vs zero | -2.94% | +4.28% | +16.38% |
| 1 | continuation | switch vs zero | -5.64% | +6.36% | +9.93% |
| 1 | edit | switch vs zero | -7.34% | +8.88% | +13.40% |
| 1 | passage | switch vs zero | +4.69% | +2.58% | +12.14% |
| 1 | weather | switch vs zero | -10.12% | +11.94% | +20.32% |
| 2 | code | one vs zero | +8.69% | -6.64% | +5.51% |
| 2 | continuation | one vs zero | -6.91% | +7.12% | +4.41% |
| 2 | edit | one vs zero | +8.65% | -5.86% | +3.33% |
| 2 | passage | one vs zero | +19.92% | -8.86% | +1.03% |
| 2 | weather | one vs zero | -4.56% | +4.90% | +6.48% |
| 2 | code | switch vs one | -9.96% | +9.68% | -1.36% |
| 2 | continuation | switch vs one | +2.24% | -2.56% | -5.75% |
| 2 | edit | switch vs one | -14.08% | +12.71% | -1.56% |
| 2 | passage | switch vs one | -11.97% | +3.93% | -6.25% |
| 2 | weather | switch vs one | -5.01% | +4.72% | -1.59% |
| 2 | code | switch vs zero | -2.14% | +2.39% | +4.07% |
| 2 | continuation | switch vs zero | -4.82% | +4.38% | -1.59% |
| 2 | edit | switch vs zero | -6.65% | +6.11% | +1.72% |
| 2 | passage | switch vs zero | +5.56% | -5.27% | -5.29% |
| 2 | weather | switch vs zero | -9.35% | +9.86% | +4.79% |

Adaptive elapsed time exceeded target-only time in nine of ten case and
order comparisons. Passage was 5.27% faster in reverse and 2.58% slower
forward. No case beat both fixed controls in both orders.
Only continuation beat fixed depth one on elapsed time in both orders.
Retire the experimental BreakEven policy and its scheduler wrapper.
The tested implementation remains at `4567891`. No in-tree inference
caller used the wrapper. Keep fixed-depth admission and the independently
[measured zero-depth graph](2026-12-25-nano-depth.md) available.
Restore target-only execution as in the final zero-2 worker.
