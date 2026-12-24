# M2.15 · Nano 4K qualification on MI210 · 21 December 2026

PR numbers below refer to the [original repository](2026-12-22-pr-crosswalk.md).

**The frozen and refreshed combined builds passed the paired 4K protocol.** On the refreshed build, warm time to first token (TTFT) fell from 134.638 to 48.070 seconds and decode rose from 2.601 to 11.105 tokens/s. Both orders favoured combined. Prefill alone reduced TTFT in both orders. Its decode change went in opposite directions.

**Keep the switches off by default.** The long prompt is synthetic. Even warm, the first token took about 48 seconds. First use on the refreshed combined build ranged from 48.486 to 103.691 seconds. Each boundary request yields only seven decode intervals. Independent long-context quality, full graph coverage and deployment rollback remain open. No serving or speculative decoding changes.

## Outcomes by pull request

| PR | Evidence and scope |
| --- | --- |
| [historical #25](2026-12-20-nano-4k-combined.md) at `41250a8` and #12 at `b2a4e3f` | **Pass** for the unchanged M2.8 combined comparison on the M2.7 integration. No repeat of the earlier four-way short screen. |
| [historical #28](https://github.com/n1024829/vllm-mi250/commit/d74b5ac7ab61ed4717179e4a362827afadfa331b) at `8e81bb4` | **Pass** for isolated prefill and combined, each with its own controls and HTTP run. Same refreshed wheel for both. |
| #8 at `dfae312` | Combined graph capture and replay passed. Standalone graph, 128/129 and 2,048/2,049 transitions, both slot orders, explicit eviction stress, 4,032 + 64 and sustained memory checks remain open. |
| #9 at `0af751e` | Tested through #28. #25 contains the older `396e2ab`. The updated path passed suffix, 512-token chunking with a final 504, and mixed requests. Separate 256/257 device comparisons, poisoned masks, intermediate cache and route checks remain open. |
| #10 at `eef305e` | Evidence for the overlapping runner behaviour in #25 and #28, including dispatch, restart and HTTP. No standalone test of the branch, Mini worker or all failure paths on device. |
| #15 at `4a3c85f` | **Rejected** on exact parity. No timing or model test. |
| #17 at `6f7a1f3`, #26 at `9446c2c`, #14 at `a529cf3`, #16 at `aa19d09` | **Deferred** after the first failure closed the success-only pack. No three-way wave64, spill, convolution, RMS, tile or expert comparison. No finalist. |
| #21 at `4e96661` | **Incomplete** at the Docker deadline. See the record below. |
| #20 at `3282f22` | **Deferred** along with the independent Inkling 2 Mini boundary study. No new attention, teacher, stream or isolation verdict. |
| #22 at `5e59fd9` | **CPU pass** for the direct Docker build with both the release wheel and a copy named for 0.1.0 present. This tests filename selection. |
| [historical #27](https://github.com/n1024829/vllm-mi250/commit/8b4de34d37e565f90d4f091a6e3977113899b6df) at `fa4a8c6` and [historical #29](https://github.com/n1024829/vllm-mi250/commit/f7ac48942ab8ea6cbb5fdd44780708df7be66607) at `9eb208f` | Rehearsed both fallback paths, used independent Nano after a contained rejection, then closed the booking on a timeout. No repair submitted, no retry, no second boot. |
| #3, #4, #6, #11, #13, #18, #19, #23, #24 | No dedicated device work in this plan. MTP and DSpark stayed out of scope. |

## Parity and rollback

One AMD Instinct MI210 (gfx90a), vLLM 0.35.0+rocm101, PyTorch 2.13.0+rocm10.1.0, Triton 3.8.0, AVX2, BF16 TP1, eager host, two slots, 512 scheduled tokens, chunked prefill, no prefix caching or draft. The target was Nano revision `734979ee6f2e51b194a223139ce58b00f7a6dde2` with `VLLM_CDNA2_NANO_4K=1`. In order, `VLLM_CDNA2_NANO_GRAPH_4K` and `VLLM_CDNA2_NANO_PREFILL_4K` were 00 for eager, 01 for prefill and 11 for combined.

**25 C** is frozen combined. **28 P** and **28 C** are refreshed prefill and combined. Each campaign verified inputs, ran eager-1 → candidate-1, tested the candidate over HTTP, then ran candidate-2 → eager-2. Every direct engine started fresh. Offline replay checked the exported results against the pinned references, counter contracts and recorded schedule for that build.

- All 12 engines passed the 40 original decisions, two identical clean 320-decision passes, both suffixes, isolation, cancellation, recovery, text and chat. Each reset checked 72 cache tensors. All 24 extended pass digests agreed. Worst absolute score gaps were 0.057492 nats on the original cases and 0.000284106 on the extended cases, within 0.10. Greedy IDs and stop reasons matched.
- All 24 solo 4,088 + 8 requests matched the historical token digest, with zero score gap against the respective first eager control. Both second launches also passed the overlapping short and boundary pair. Solo figures below exclude mixed work. The worker did not export standalone mixed latencies or allocator reservation peaks.
- HTTP accepted 4,096 total tokens, returned 400 for 4,097 input tokens and passed the completion and chat checks. Each final eager restart reproduced the known results with zero experimental deltas. Containers exited and the device returned to idle. The existing Mini route stayed in place.

| Run | HTTP 4K (s) | Summed stages (min) |
| --- | ---: | ---: |
| 25 C | 49.623 | 71.56 |
| 28 P | 51.363 | 82.56 |
| 28 C | 49.618 | 70.81 |

## Boundary results

Median (minimum–maximum) across **two** engines per mode and phase. TTFT and total are seconds per request. Prompt rate is 4,088 divided by TTFT. Decode excludes the first token. Compare within a run. The separate builds have different controls and startup histories.

| Run | Phase | Mode | TTFT (s) | Total (s) | Prompt tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 C | first | eager | 134.983 (134.350–135.616) | 137.446 (136.856–138.037) | 30.286 (30.144–30.428) | 2.843 (2.793–2.892) |
| 25 C | first | combined | 72.361 (48.536–96.186) | 73.439 (49.635–97.244) | 63.363 (42.501–84.226) | 6.497 (6.373–6.620) |
| 25 C | warm | eager | 131.039 (130.107–131.971) | 133.502 (132.536–134.469) | 31.198 (30.977–31.420) | 2.842 (2.802–2.883) |
| 25 C | warm | combined | 48.036 (48.012–48.061) | 48.671 (48.646–48.696) | 85.102 (85.058–85.146) | 11.028 (11.022–11.034) |
| 28 P | first | eager | 135.598 (135.051–136.145) | 138.073 (137.530–138.615) | 30.148 (30.027–30.270) | 2.828 (2.823–2.833) |
| 28 P | first | prefill | 73.077 (48.548–97.606) | 75.748 (51.032–100.463) | 63.044 (41.883–84.206) | 2.634 (2.450–2.817) |
| 28 P | warm | eager | 132.965 (132.494–133.436) | 135.523 (135.069–135.976) | 30.745 (30.636–30.854) | 2.737 (2.718–2.755) |
| 28 P | warm | prefill | 48.544 (48.539–48.550) | 51.169 (51.026–51.312) | 84.212 (84.202–84.221) | 2.674 (2.534–2.814) |
| 28 C | first | eager | 138.188 (136.206–140.170) | 140.685 (138.695–142.675) | 29.589 (29.165–30.013) | 2.803 (2.795–2.812) |
| 28 C | first | combined | 76.089 (48.486–103.691) | 77.150 (49.538–104.761) | 61.869 (39.425–84.313) | 6.599 (6.542–6.656) |
| 28 C | warm | eager | 134.638 (132.768–136.508) | 137.349 (135.246–139.453) | 30.369 (29.947–30.790) | 2.601 (2.377–2.825) |
| 28 C | warm | combined | 48.070 (48.049–48.092) | 48.701 (48.682–48.719) | 85.042 (85.005–85.080) | 11.105 (11.054–11.157) |

### Both launch orders

One first and one warm observation per launch. First means the first solo request of this size on that engine. G/P gives the increase in graph replays and prefill calls. Combined captured once and replayed six times on first use, then replayed seven times with no capture. Both prefill-enabled modes made 320 calls per solo request.

| Run | Engine | Phase | TTFT (s) | Total (s) | Prompt tok/s | Decode tok/s | Captures | G/P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 C | eager-1 | first | 135.616 | 138.037 | 30.144 | 2.892 | 0 | 0/0 |
| 25 C | eager-1 | warm | 130.107 | 132.536 | 31.420 | 2.883 | 0 | 0/0 |
| 25 C | combined-1 | first | 96.186 | 97.244 | 42.501 | 6.620 | 1 | 6/320 |
| 25 C | combined-1 | warm | 48.012 | 48.646 | 85.146 | 11.034 | 0 | 7/320 |
| 25 C | combined-2 | first | 48.536 | 49.635 | 84.226 | 6.373 | 1 | 6/320 |
| 25 C | combined-2 | warm | 48.061 | 48.696 | 85.058 | 11.022 | 0 | 7/320 |
| 25 C | eager-2 | first | 134.350 | 136.856 | 30.428 | 2.793 | 0 | 0/0 |
| 25 C | eager-2 | warm | 131.971 | 134.469 | 30.977 | 2.802 | 0 | 0/0 |
| 28 P | eager-1 | first | 136.145 | 138.615 | 30.027 | 2.833 | 0 | 0/0 |
| 28 P | eager-1 | warm | 132.494 | 135.069 | 30.854 | 2.718 | 0 | 0/0 |
| 28 P | prefill-1 | first | 97.606 | 100.463 | 41.883 | 2.450 | 0 | 0/320 |
| 28 P | prefill-1 | warm | 48.550 | 51.312 | 84.202 | 2.534 | 0 | 0/320 |
| 28 P | prefill-2 | first | 48.548 | 51.032 | 84.206 | 2.817 | 0 | 0/320 |
| 28 P | prefill-2 | warm | 48.539 | 51.026 | 84.221 | 2.814 | 0 | 0/320 |
| 28 P | eager-2 | first | 135.051 | 137.530 | 30.270 | 2.823 | 0 | 0/0 |
| 28 P | eager-2 | warm | 133.436 | 135.976 | 30.636 | 2.755 | 0 | 0/0 |
| 28 C | eager-1 | first | 140.170 | 142.675 | 29.165 | 2.795 | 0 | 0/0 |
| 28 C | eager-1 | warm | 136.508 | 139.453 | 29.947 | 2.377 | 0 | 0/0 |
| 28 C | combined-1 | first | 103.691 | 104.761 | 39.425 | 6.542 | 1 | 6/320 |
| 28 C | combined-1 | warm | 48.092 | 48.719 | 85.005 | 11.157 | 0 | 7/320 |
| 28 C | combined-2 | first | 48.486 | 49.538 | 84.313 | 6.656 | 1 | 6/320 |
| 28 C | combined-2 | warm | 48.049 | 48.682 | 85.080 | 11.054 | 0 | 7/320 |
| 28 C | eager-2 | first | 136.206 | 138.695 | 30.013 | 2.812 | 0 | 0/0 |
| 28 C | eager-2 | warm | 132.768 | 135.246 | 30.790 | 2.825 | 0 | 0/0 |

### Resource use and dispatch

Capture time sums all measured graph contexts for the engine. Peak is maximum allocated tensor memory. Free is the final device reading with that engine loaded. Parity, timed short trials and mixed pairs have separate G/P deltas. A dash means the mixed pair was absent by design.

| Run | Engine | Load (s) | Capture (s) | Peak GiB | Free GiB | Parity G/P | Timed G/P | Mixed G/P |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 C | eager-1 | 348.00 | 0.000 | 54.16 | 4.35 | 0/0 | 0/0 | — |
| 25 C | combined-1 | 361.69 | 1.504 | 54.24 | 4.81 | 644/80 | 420/240 | — |
| 25 C | combined-2 | 234.95 | 1.524 | 54.24 | 4.81 | 644/80 | 420/240 | 47/320 |
| 25 C | eager-2 | 326.97 | 0.000 | 54.16 | 4.35 | 0/0 | 0/0 | 0/0 |
| 28 P | eager-1 | 298.43 | 0.000 | 54.16 | 4.35 | 0/0 | 0/0 | — |
| 28 P | prefill-1 | 349.14 | 0.000 | 54.16 | 4.37 | 0/80 | 0/240 | — |
| 28 P | prefill-2 | 247.85 | 0.000 | 54.16 | 4.37 | 0/80 | 0/240 | 0/320 |
| 28 P | eager-2 | 335.30 | 0.000 | 54.16 | 4.35 | 0/0 | 0/0 | 0/0 |
| 28 C | eager-1 | 303.26 | 0.000 | 54.16 | 4.35 | 0/0 | 0/0 | — |
| 28 C | combined-1 | 376.91 | 1.499 | 54.24 | 4.73 | 644/80 | 420/240 | — |
| 28 C | combined-2 | 250.18 | 1.504 | 54.24 | 4.73 | 644/80 | 420/240 | 47/320 |
| 28 C | eager-2 | 317.10 | 0.000 | 54.16 | 4.35 | 0/0 | 0/0 | 0/0 |

## Rejection and shutdown

**Ordered softmax (#15).** With the candidate enabled at width 16, the bitwise parity gate failed after dispatch, finiteness and padding checks. The same error covers FP32 probabilities and the BF16 mixture. The record does not identify the tensor, head or word. The original width-16 fixture (seed 226, live counts 1/7/8/9/16) passed off → on → off in the pinned CPU Triton interpreter, including the 16-head mix. The GPU run never reached the final off call. The worker exited, the GPU was idle and kernel logs showed no reset. The success-only pack ended there. A separate refreshed Nano job had no dependency on this candidate.

Zero repair rounds. Before another device test, record the first differing tensor, index, reference and candidate words separately. Preserve the poisoned padding, subnormal and overflow cases and exact comparison. No cause has been established.

**Weight-free Docker (#21).** All four isolated smoke calls emitted matching model registrations, quantisation and parsed profiles in default → untuned, untuned → default order. Python confirmed the device and selected profile for the first three arms. The fourth confirmation and plugin kernel pytest result are missing. No weights or serving port were exposed. The five-minute budget included both image builds and fresh containers. The last smoke record was visible only in the final export. No clean exit or complete reverse order can be credited.

The supervisor reported its deadline at the next poll. Polls were up to eight seconds apart, so the nominal five minutes did not guarantee process exit at exactly 300 seconds. The operator closed the queue, verified container cleanup, zero GPU clients and idle memory, then confirmed normal provider shutdown. Zero repair rounds. For the next rehearsal, cap waits by remaining time, leave teardown time inside the limit and measure the whole sequence including fresh imports. Keep the timeout fatal. No profile or Mini fallback after that event.

## Three warmed trials per short case

Median (minimum–maximum) per engine, case and order. These untraced measurements followed parity. English and code generate 64 tokens each. Their suffix tests prefill 62 and 63 tokens respectively and generate eight. On #28, prefill alone reduced English suffix median TTFT from 2.344 to 1.135 seconds in the first order and from 2.348 to 1.130 seconds in the second. The 4K boundary had only one warm sample per engine.

| Run | Engine | Case | TTFT (s) | Total (s) | Prompt tok/s | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 25 C | eager-1 | english | 1.943 (1.910–1.952) | 24.209 (23.807–24.295) | 3.087 (3.073–3.142) | 2.829 (2.820–2.877) |
| 25 C | eager-1 | code | 2.240 (2.159–2.370) | 24.484 (24.409–25.788) | 3.125 (2.954–3.242) | 2.832 (2.675–2.849) |
| 25 C | eager-1 | suffix-english | 2.287 (2.268–2.293) | 4.473 (4.444–4.481) | 27.115 (27.037–27.339) | 3.201 (3.199–3.217) |
| 25 C | eager-1 | suffix-code | 2.322 (2.321–2.324) | 4.501 (4.500–4.519) | 27.134 (27.106–27.145) | 3.213 (3.184–3.216) |
| 25 C | combined-1 | english | 1.709 (1.675–1.835) | 6.544 (6.509–6.676) | 3.510 (3.269–3.583) | 13.032 (13.015–13.033) |
| 25 C | combined-1 | code | 1.976 (1.943–1.978) | 6.811 (6.774–6.822) | 3.543 (3.539–3.602) | 13.030 (13.004–13.041) |
| 25 C | combined-1 | suffix-english | 0.769 (0.768–0.770) | 1.302 (1.301–1.303) | 80.641 (80.522–80.765) | 13.135 (13.129–13.136) |
| 25 C | combined-1 | suffix-code | 0.790 (0.789–0.791) | 1.323 (1.322–1.325) | 79.728 (79.601–79.855) | 13.124 (13.123–13.139) |
| 25 C | combined-2 | english | 1.655 (1.625–1.675) | 6.493 (6.461–6.518) | 3.625 (3.581–3.692) | 13.022 (13.010–13.027) |
| 25 C | combined-2 | code | 1.868 (1.855–1.910) | 6.701 (6.685–6.746) | 3.747 (3.665–3.774) | 13.037 (13.028–13.043) |
| 25 C | combined-2 | suffix-english | 0.768 (0.767–0.768) | 1.302 (1.301–1.302) | 80.688 (80.682–80.818) | 13.125 (13.121–13.132) |
| 25 C | combined-2 | suffix-code | 0.789 (0.787–0.791) | 1.322 (1.320–1.324) | 79.877 (79.668–80.066) | 13.133 (13.128–13.134) |
| 25 C | eager-2 | english | 1.992 (1.955–2.170) | 26.276 (26.274–27.065) | 3.012 (2.766–3.069) | 2.590 (2.531–2.595) |
| 25 C | eager-2 | code | 2.240 (2.235–2.347) | 25.003 (24.935–25.759) | 3.125 (2.983–3.133) | 2.767 (2.691–2.776) |
| 25 C | eager-2 | suffix-english | 2.491 (2.333–2.502) | 4.947 (4.541–4.976) | 24.893 (24.775–26.573) | 2.850 (2.830–3.171) |
| 25 C | eager-2 | suffix-code | 2.473 (2.340–2.485) | 4.832 (4.539–4.929) | 25.479 (25.357–26.924) | 2.967 (2.864–3.183) |
| 28 P | eager-1 | english | 1.981 (1.905–2.029) | 25.241 (25.149–25.440) | 3.029 (2.957–3.150) | 2.714 (2.677–2.719) |
| 28 P | eager-1 | code | 2.254 (2.216–2.273) | 25.557 (25.519–25.702) | 3.106 (3.080–3.159) | 2.699 (2.689–2.708) |
| 28 P | eager-1 | suffix-english | 2.344 (2.333–2.382) | 4.630 (4.587–4.671) | 26.454 (26.027–26.571) | 3.106 (3.007–3.114) |
| 28 P | eager-1 | suffix-code | 2.372 (2.361–2.416) | 4.664 (4.572–4.703) | 26.557 (26.080–26.685) | 3.061 (3.054–3.166) |
| 28 P | prefill-1 | english | 2.119 (1.979–2.349) | 25.667 (25.378–26.484) | 2.832 (2.554–3.032) | 2.675 (2.610–2.692) |
| 28 P | prefill-1 | code | 2.262 (2.212–2.301) | 25.578 (25.457–25.846) | 3.095 (3.042–3.165) | 2.696 (2.676–2.716) |
| 28 P | prefill-1 | suffix-english | 1.135 (1.129–1.197) | 3.398 (3.366–3.499) | 54.636 (51.809–54.923) | 3.092 (3.040–3.129) |
| 28 P | prefill-1 | suffix-code | 1.162 (1.161–1.180) | 3.446 (3.442–3.458) | 54.236 (53.390–54.260) | 3.069 (3.049–3.089) |
| 28 P | prefill-2 | english | 2.005 (1.981–2.092) | 24.930 (24.927–25.102) | 2.992 (2.868–3.029) | 2.745 (2.728–2.759) |
| 28 P | prefill-2 | code | 2.228 (2.122–2.274) | 24.975 (24.661–25.066) | 3.142 (3.078–3.299) | 2.764 (2.757–2.808) |
| 28 P | prefill-2 | suffix-english | 1.130 (1.129–1.133) | 3.362 (3.332–3.521) | 54.846 (54.726–54.937) | 3.141 (2.928–3.177) |
| 28 P | prefill-2 | suffix-code | 1.164 (1.143–1.199) | 3.565 (3.378–3.584) | 54.108 (52.552–55.116) | 2.958 (2.868–3.162) |
| 28 P | eager-2 | english | 2.252 (2.023–2.344) | 26.535 (26.213–26.649) | 2.665 (2.560–2.965) | 2.582 (2.570–2.639) |
| 28 P | eager-2 | code | 2.337 (2.228–2.704) | 26.774 (25.968–26.916) | 2.996 (2.588–3.142) | 2.617 (2.563–2.654) |
| 28 P | eager-2 | suffix-english | 2.348 (2.345–2.469) | 4.566 (4.553–4.676) | 26.410 (25.114–26.434) | 3.171 (3.156–3.172) |
| 28 P | eager-2 | suffix-code | 2.427 (2.409–2.436) | 4.718 (4.662–4.722) | 25.954 (25.859–26.148) | 3.051 (3.033–3.145) |
| 28 C | eager-1 | english | 2.052 (2.015–2.303) | 26.293 (25.358–26.368) | 2.924 (2.605–2.978) | 2.626 (2.587–2.703) |
| 28 C | eager-1 | code | 2.562 (2.300–2.667) | 29.077 (27.361–29.647) | 2.732 (2.625–3.043) | 2.385 (2.326–2.514) |
| 28 C | eager-1 | suffix-english | 2.668 (2.660–2.684) | 5.279 (5.229–5.351) | 23.236 (23.096–23.309) | 2.681 (2.625–2.725) |
| 28 C | eager-1 | suffix-code | 2.631 (2.402–2.692) | 4.905 (4.688–5.273) | 23.948 (23.400–26.229) | 3.062 (2.713–3.078) |
| 28 C | combined-1 | english | 1.669 (1.668–1.691) | 6.480 (6.478–6.503) | 3.595 (3.548–3.596) | 13.094 (13.093–13.104) |
| 28 C | combined-1 | code | 1.954 (1.951–1.965) | 6.762 (6.756–6.776) | 3.583 (3.563–3.589) | 13.103 (13.093–13.111) |
| 28 C | combined-1 | suffix-english | 0.773 (0.767–0.776) | 1.308 (1.305–1.313) | 80.253 (79.846–80.860) | 12.965 (12.925–13.236) |
| 28 C | combined-1 | suffix-code | 0.790 (0.790–0.793) | 1.321 (1.320–1.331) | 79.711 (79.412–79.753) | 13.202 (12.960–13.259) |
| 28 C | combined-2 | english | 1.604 (1.573–1.610) | 6.421 (6.390–6.444) | 3.741 (3.726–3.814) | 13.079 (13.033–13.079) |
| 28 C | combined-2 | code | 1.916 (1.875–1.934) | 6.748 (6.708–6.767) | 3.653 (3.619–3.734) | 13.036 (13.036–13.040) |
| 28 C | combined-2 | suffix-english | 0.771 (0.770–0.775) | 1.306 (1.304–1.309) | 80.363 (80.044–80.497) | 13.107 (13.097–13.111) |
| 28 C | combined-2 | suffix-code | 0.797 (0.794–0.803) | 1.332 (1.327–1.339) | 79.083 (78.462–79.385) | 13.070 (13.053–13.124) |
| 28 C | eager-2 | english | 1.971 (1.920–1.971) | 26.623 (24.644–27.676) | 3.045 (3.044–3.124) | 2.556 (2.451–2.772) |
| 28 C | eager-2 | code | 2.241 (2.228–2.258) | 25.781 (25.681–26.387) | 3.123 (3.101–3.142) | 2.678 (2.608–2.688) |
| 28 C | eager-2 | suffix-english | 2.357 (2.335–2.384) | 4.606 (4.572–4.644) | 26.309 (26.011–26.555) | 3.097 (3.083–3.160) |
| 28 C | eager-2 | suffix-code | 2.375 (2.364–2.404) | 4.601 (4.581–4.676) | 26.528 (26.204–26.648) | 3.158 (3.042–3.186) |

## Reproduction identifiers

| Input | SHA256 |
| --- | --- |
| Stock image | `6735b43d690efc66934ccd55485913b68350de626b832b07cd27f53763256ea7` |
| #25 manifest | `9bffd7073a09b2d53e704193f1ddf0b7b280866d3659422ed7acf72007af6a2c` |
| #25 wheel | `cc5208c38e2b4de4bc4b7e59397634a31638022fa6f6e193fa2c0011a83a894b` |
| #28 manifest | `d170b9fd2a95fb1d0bba698bbf2437e2aee5b697e1abefcbea1fd4a398c42a5c` |
| #28 wheel | `270210b1b4641a927c55bcd2a2622c556f29caf8e0a38bd7ce10d543f9e6de5f` |
| #15 wheel | `2fbf377909c8771c1bb89f09886920ba3d80d1f51c3b85557773f2c733d191ec` |
| #21 wheel | `917e94c2f5e0ac0eeb4f4a72f57f10bb760b7e828d890f5a22c810f1538b4c09` |

Preflight on the published queue code passed 601 CPU, 424 draft CPU and 237 pinned runtime CPU tests. The refreshed integration passed 672, 452 and 267 respectively. Raw evidence stays outside Git.
