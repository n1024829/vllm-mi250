# M2.15 · MI210 follow-up · 21 December 2026

PR numbers below refer to the [original repository](2026-12-22-pr-crosswalk.md).

The [independent queue](2026-12-21-mi210-followup.md) completed the graph comparison and four standalone Nano probes. Both rejected probes passed on their first published correction. The graph result explains most of the [combined build’s decode gain](2026-12-21-mi210-qualification-results.md). The combined build remains the stronger choice for prompt processing. Keep experimental options off by default.

## Graph replay on the refreshed #28 build

On the MI210 with gfx90a, Torch 2.13.0+rocm10.1.0 and Triton 3.8.0, we ran eager → graph → HTTP → graph → eager with fresh processes. The refreshed wheel and manifest are the #28 pins in the previous report. All four processes passed the reference checks, including two equal passes per process, mixed requests, isolation and the 4K boundary. The maximum second-pass error was 0.000284106. HTTP passed. The final eager process restored zero graph dispatches. The offline audit agreed with the raw measurements.

Warm 4K results use one measurement per process. Parentheses show the observed range across launches. TTFT is time to first token in seconds.

| Order | Mode | TTFT | Total seconds | Prompt tok/s | Decode tok/s |
|---|---|---:|---:|---:|---:|
| Eager → graph | Eager | 128.085 | 130.477 | 31.92 | 2.927 |
| Eager → graph | Graph | 131.489 | 132.124 | 31.09 | 11.018 |
| Graph → eager | Graph | 136.576 | 137.213 | 29.93 | 10.999 |
| Graph → eager | Eager | 135.754 | 138.316 | 30.11 | 2.732 |
| Median | Eager | 131.920 (128.085–135.754) | 134.396 (130.477–138.316) | 31.015 (30.113–31.916) | 2.830 (2.732–2.927) |
| Median | Graph | 134.033 (131.489–136.576) | 134.668 (132.124–137.213) | 30.511 (29.932–31.090) | 11.008 (10.999–11.018) |

Graph improved warm decode by 276.4% and 302.6% in the two orders. TTFT rose 2.66% and 0.61%. Total time moved in opposite directions. First-run graph decode was 6.546 and 6.615 tok/s, with capture taking 1.489 and 1.473 seconds. Peak memory rose from 54.16 to 54.24 GiB. The earlier combined measurement of 11.105 tok/s and 48.070 s TTFT used separate launches. These runs do not resolve the small decode difference between graph alone and combined.

- **#8** gains direct graph-only evidence via #28. The 128/129 and 2,048/2,049 transitions, both slot orders, explicit eviction stress, 4,032 + 64 and sustained memory checks remain open.
- **#9** retains its earlier integrated prefill evidence. This run left the experimental prefill path off. Separate 256/257 arithmetic, mask, cache and route checks remain open.
- **#10** gains integrated dispatch, restart and rollback evidence. Separate branch and fault-path qualification remains open.
- **#12, #25 and #28** retain the earlier paired evidence. Only #28 ran the fresh graph comparison. Review is still required.

## Standalone Nano probes

These tests used synthetic inputs without a checkpoint. They do not measure model throughput. The original probe pins are in `52dfd66`, the repair pins in `983e4ee`. Each correction used a new verified wheel, the original fixture and unchanged acceptance criteria. Independent jobs continued during CPU diagnosis. The paired graph run finished before either retest.

### #15 · Ordered softmax

At `4a3c85f`, width 16 changed 30 FP32 probability words. The first was query 1, head 0, column 0, seven live keys, seed 226. The expected word was 1028673674 and the observed word 1028673675. The BF16 value mix and the final disabled control agreed. Replaying the generated addition order on CPU reproduced the first word and mismatch count. LLVM summed lanes e, f and g before adding the a–d prefix.

Correction 50d7909 (historical commit `50d790980da975d98994829d00670b3955644086`) preserves the rounded nonnegative prefixes and pairwise tree with absolute values. The new compiler regression also caught a tree reduction in an intermediate CPU build. Exact off → on → off parity then passed on device for widths 16, 32, 64, 128, 256, 512, 1,024 and 2,048. The diagnostic was parity-only. Timing and model integration remain open.

### #17 and #26 · Wave64 single-token recurrence

At the first gate the ordered and original paths passed five steps. The reload variant failed its zero-spill requirement before timing. The earlier offline compile omitted the 32-bit pointer range used by HIP for small allocations. Adding it made the old reload and original paths compile identically offline with 60 scalar spills.

Correction 278bb2e (historical commit `278bb2e39370329eb34150e7847293e644c67b1c`) bounds the update index for the first 80 columns to the existing one-token range of 0–71. The direct probe used the original caller with only the shared kernel replaced. On device the original had 100 SGPRs, 264 VGPRs and 60 scalar spills. Reload used 96, 263 and zero respectively. Both had zero vector spills and zero private scratch. All five steps, two slots, resets, exact FP32 states and BF16 readouts, dispatch checks and ordered rollback passed.

Median microseconds per step (min–max), nine trials of eight steps per arm after three warmups. All inputs were pre-normalized. Columns stay fixed across launch permutations.

| Launch order | Ordered | Original | Reload 80 |
|---|---:|---:|---:|
| ordered → original → reload80 | 332.86 (331.20–383.70) | 94.64 (89.70–95.46) | 94.56 (89.32–99.36) |
| ordered → reload80 → original | 336.02 (331.86–349.64) | 97.00 (88.20–99.08) | 96.30 (89.08–126.26) |
| original → ordered → reload80 | 330.06 (328.34–334.28) | 95.70 (87.64–112.26) | 93.82 (88.00–100.62) |
| original → reload80 → ordered | 328.38 (324.64–336.40) | 93.18 (87.34–94.96) | 93.38 (88.06–95.30) |
| reload80 → ordered → original | 329.66 (327.46–369.70) | 94.50 (89.08–95.20) | 93.86 (88.52–96.70) |
| reload80 → original → ordered | 335.60 (327.86–349.64) | 93.48 (88.24–94.88) | 94.30 (88.52–95.58) |

Medians across the six medians were 331.46, 94.57 and 94.08 µs. Original wave64 beat ordered in every order. Reload lost to original in two orders, with overlapping ranges. Retain the original for further comparison. The #26 model caller and full-model benefit remain open.

### #14 · Convolution and gated RMS

All six parity and rollback checks and 24 timing records passed at `a529cf3`. Both kernels were faster at all three sizes in both orders. Prioritize a matched model comparison. Results below and for #16 are median milliseconds (min–max). Ratios divide the off median by the on median in each order. #14 used nine samples per cell.

| Case | Rows | Off first, off | Off first, on | On first, off | On first, on | Off/on ratios |
|---|---:|---:|---:|---:|---:|---:|
| conv_silu | 512 | 6.4861 (6.4744–6.6765) | 0.3754 (0.3603–0.4659) | 6.4800 (6.4720–6.5067) | 0.3774 (0.3595–0.3979) | 17.280× / 17.168× |
| gated_rms | 512 | 0.4779 (0.4459–0.5774) | 0.1768 (0.1619–0.2240) | 0.4608 (0.4461–0.4810) | 0.1768 (0.1645–0.2101) | 2.703× / 2.606× |
| conv_silu | 504 | 6.3933 (6.3688–6.4111) | 0.3950 (0.3547–0.4816) | 6.3907 (6.3767–6.4357) | 0.3754 (0.3541–0.4027) | 16.184× / 17.026× |
| gated_rms | 504 | 0.4606 (0.4349–0.5765) | 0.1658 (0.1611–0.1998) | 0.4517 (0.4350–0.4875) | 0.1656 (0.1590–0.1894) | 2.779× / 2.728× |
| conv_silu | 1 | 1.7747 (1.7088–2.0200) | 0.2240 (0.1899–0.3400) | 1.7643 (1.7214–1.8941) | 0.2101 (0.1872–0.2426) | 7.923× / 8.398× |
| gated_rms | 1 | 0.4523 (0.4309–0.5949) | 0.1784 (0.1595–0.1966) | 0.4605 (0.4326–0.4979) | 0.1643 (0.1586–0.1963) | 2.535× / 2.802× |

### #16 · Expert routing

All five parity and rollback checks and 20 timing records passed at `aa19d09`. The eight-row tile changed direction across orders. The larger tile and the three sorting cases lost in both orders. Retain the tile-16 control. Seven samples per cell.

| Case | Rows | Off first, off | Off first, on | On first, off | On first, on | Off/on ratios |
|---|---:|---:|---:|---:|---:|---:|
| decode8 | 1 | 0.4402 (0.4296–0.4930) | 0.4568 (0.4474–0.4826) | 0.4651 (0.4472–0.5198) | 0.4558 (0.4437–0.4830) | 0.964× / 1.020× |
| decode32 | 1 | 0.4629 (0.4342–0.4880) | 0.5030 (0.4643–0.5710) | 0.4578 (0.4475–0.4739) | 0.4648 (0.4536–0.4746) | 0.920× / 0.985× |
| repeat | 17 | 1.7243 (1.7146–1.7648) | 1.9528 (1.9357–2.0338) | 1.7363 (1.7126–1.7458) | 1.9563 (1.9408–1.9720) | 0.883× / 0.888× |
| skew | 32 | 3.2843 (3.2603–3.3271) | 3.4088 (3.3763–3.4546) | 3.3053 (3.2618–3.3850) | 3.4607 (3.4051–3.4933) | 0.963× / 0.955× |
| disjoint | 17 | 2.4955 (2.4808–2.5450) | 2.6432 (2.6336–2.6814) | 2.4994 (2.4802–2.5522) | 2.6562 (2.6347–2.6963) | 0.944× / 0.941× |

## Migration checks

### #21 · Docker

At `4e96661` the release and test images built. All four smoke responses agreed on the three registered models and quantization. Device checks selected the expected MI210 and profile in default → untuned → untuned → default order. The plugin GPU test passed without skips. The job completed in 381 seconds. The five-minute advisory estimate elapsed during the final step. No command hit its watchdog. This completes the weight-free Docker check. #22 retains its earlier CPU filename-selection evidence.

### #20 · Profile selection

At `3282f22` the cached linear settings and all seven imported attention calls tracked the actual reader through default → untuned → default and untuned → default → untuned. **149 GPU attention tests passed without skips.** The private results check initially expected 188 from CPU collection. Recollecting the pinned file under both platform selectors accounts for the difference. The 13 relative-attention inputs have one ROCm configuration each. The other selector has four configurations each, including scheduler cases. The remaining 136 tests are identical in count. We used the ROCm count in the results check and preserved the original test file and receipts.

Fresh Mini TP1 workers ran default → untuned and untuned → default, followed by the same two orders on main (`23d00c9`). All eight workers streamed the same 16 generated IDs. Each profile reproduced its teacher comparisons across both orders and revisions.

| Profile | Maximum absolute log-probability gap in each order | Isolation and chunk checks | Result |
|---|---:|---|---|
| Default | 0.000007749 / 0.000007749 | 11/11 on every launch | Passed |
| Untuned | 0.164523 / 0.164523 | Held at teacher gate | Rejected |

The top tokens agreed. At positions 2 and 6 the untuned log-probability gaps were 0.164523 and 0.054758, above 0.02. This reproduces the [previous control failure](2026-12-20-nano-4k-mi210.md) on main. There is no evidence that switching introduced those differences. Keep #20 in draft. The stock attention reader is part of the [untuned control](../guides/architecture.md), so replacing it with the tuned path would invalidate the comparison. No paired throughput claim. Restore the prior wheel and restart on the default profile.

## Inkling 2 Mini · Independent #25 target fallback

All 72 eight-token streams matched the controls. Both chunk budgets passed the single requests and both batch orders at 511, 512, 513, 767, 768 and 769 prompt tokens. We rechecked all 18 unique prompts against both budgets and length directions. This was a separate default-profile experiment. The untuned rejection remains open.

Each row gives median milliseconds (min–max) for 18 streams, three per length. Queue and prefill come from server metric increments. TTFT, time per output token (TPOT) and elapsed time come from the client.

| Budget | Length order | Queue | Prefill | TTFT | TPOT | Elapsed |
|---:|---|---:|---:|---:|---:|---:|
| 512 | up | 0.039 (0.029–0.056) | 499.511 (308.109–509.313) | 506.691 (315.071–516.190) | 241.089 (235.236–246.846) | 2190.076 (1966.463–2244.309) |
| 512 | down | 0.041 (0.025–0.050) | 502.641 (307.498–525.359) | 509.689 (314.365–532.624) | 240.047 (229.733–247.585) | 2188.668 (1929.411–2227.939) |
| 1024 | up | 0.048 (0.028–0.080) | 383.795 (309.970–458.910) | 395.629 (316.922–468.163) | 257.943 (225.998–271.779) | 2160.742 (2041.311–2280.539) |
| 1024 | down | 0.039 (0.027–0.061) | 382.070 (308.155–459.198) | 389.648 (315.979–466.565) | 234.328 (216.228–266.010) | 2037.757 (1960.022–2186.333) |

Budget 1,024 reduced median TTFT in both directions. TPOT changed direction. Budget 512 ran first in both cases, so the length reversal does not control for budget order. Keep the default pending a counterbalanced comparison. DSpark and MTP were outside the experiment.

## Reproduction and rollback

Ruff, formatting, wheel builds and pinned CPU tiers passed before the retests. Counts below are CPU / draft CPU / runtime CPU. The #26 screen retained the original direct caller to isolate the kernel. Its wheel differs from the full branch build.

| Revision | CPU tests | GPU screen wheel SHA-256 |
|---|---|---|
| #15 `50d7909` | 588 / 425 / 246 | `16d530d1394f2b9a9bb66ab1552ec15e166779081b9a8de06651f8f913ceb13f` |
| #26 `278bb2e` | 588 / 425 / 240 | `5bba402db236848c105a9e640b9d88b7ab4d310e15e586c78b41267a97f626e0` |
| #29 `983e4ee` | 621 / 428 / 237 | Test drivers only |
| #20 `3282f22` | Profile comparison | `7f5f788d207900cb1ddfcc547b14faf44c61eee0c412c4524a1d148d8b9ca0fa` |
| Main `23d00c9` | Matched control | `6ac69b40a06d98b9581e6b4801118ff026a6f1e22070a5b235236ad7abf4153b` |

No production defaults changed. Roll back with the previous wheel and a clean restart, unset experiment flags, select the default profile and check known outputs, dispatch counts and device release. Keep raw logs and host records private.
