# Flash prefill components on one MI210

## Scope and controls

On 31 December 2026 job 13271 exercised the eight-row bucket on code (7 + 1) and French (1 + 5 + 1), including one decode row each. The two slots have independent recurrent state and sixteen cache positions each. Inputs are post-convolution layer-zero GDP for five heads, layer-five attention for 32 heads and teacher-forced MTP routes for rank-zero W1. These components consume independently prepared inputs. Their event times exclude projections upstream, scheduling, tokenization and target decoding. Serving remains disabled.

Against the chronological CPU path all five launches matched GDP output, FP8 cache, grouped slots and W1 exactly. The inactive slot stayed unchanged. Maximum relative L2 was 1.749e-7 or less for recurrent state and 1.271e-5 or less for attention. Peak allocated and reserved bytes were 377,784,320 and 404,750,336. This covers the component fixture only.

## Diagnostic timings

Twenty event pairs per component on seven live rows. Cells give median microseconds with minimum and maximum. The second sweep reverses the order. Recurrent state and cache reset outside the event pair.

| Component | Forward | Reverse |
| --- | ---: | ---: |
| GDP | 103.04 (88.80–111.20) | 105.04 (81.60–111.20) |
| Attention | 233.12 (211.84–262.72) | 235.44 (207.52–266.88) |
| Grouping | 226.24 (217.12–347.68) | 224.56 (218.72–229.92) |
| W1 | 79.84 (78.88–92.96) | 80.32 (79.36–91.36) |

## Reproduction

Run the Flash `check_prefill` module with two `--history` groups in the order below. Use the CPU `State` for rollback. Job 13271 used `ef386b251005245e6ad63f94098cb4e7022ba26b`, wheel SHA256 `fafe41dc4adb756ef57340c50247170b6780320f517ffb8e06301b1e14c85bf0`, runtime SHA256 `e8557794215a41e7cf6c1ef58a727e376e24e08b8f14222694066ec323f8ae96`, PyTorch 2.13.0+rocm10.1.0, HIP 7.16.26385 and checkpoint `418b84aa0a1f4c912fe220f544f515a44b259389`.

| Fixture | Manifest SHA256 | Layer input SHA256 |
| --- | --- | --- |
| Code | `b629e468971f7171375f76e028626a54a6d9f5247825f9976969085b6ae8c620` | `dc13ebe1b4c45916af36491e1a2843ebd4b1d157f2a73ccd5927e9eb60582ff8` |
| French | `d681a8a5b310bfea9822d500682ac52314a9f494b2df0b1dbc32fb96d802757f` | `b8ab9d3c0263e4c75e4b691c6408e95e3fd1cd401629db682e76e19d4ffe4fad` |

## Private pools and combined replay · 1 January 2027

Job 13275 repeated all five checks with identical errors at `efc69a268344d40e597fe0ef7fc0f67f9c06b402` using wheel SHA256 `7a82a82360a87d3136ed3979de299e47a81c2b976d826f0a4edc8bae535d05d0`. Image, device, inputs and memory peaks stayed the same. The four captures in dependency order took 595.36 µs (589.28–608.00) and 594.80 µs (586.88–608.48) when measured last and first respectively. These exclude input copies and reset.

| Private graph pool | Allocated bytes | Reserved bytes |
| --- | ---: | ---: |
| GDP | 5,120 | 23,068,672 |
| Attention | 131,072 | 2,097,152 |
| Grouping | 6,144 | 2,097,152 |
| W1 | 0 | 0 |

The allocator snapshots cover private segments after replay. W1 uses preallocated buffers. Its weights and output remain part of overall memory.

## Rejected stable packing · 1 January 2027

Job 13279 compared the original grouping with a stable sort and segment gather at `8d68128c9d96786bebe76c5eae15fa84ae4abe18`, same device, inputs and runtime, wheel SHA256 `e88c207552af4768bd2199ed94ec46167fe07365404f42d2f263d4548495c376`. The hypothesis was that avoiding the 80 by 80 sort would reduce combined replay time. The four fresh processes ran in the order shown. Every numerical check and both overall memory peaks matched 13271. Each entry gives median µs (min–max) over 20 replays.

| Process | Grouping forward | Grouping reverse | Combined forward | Combined reverse |
| --- | ---: | ---: | ---: | ---: |
| Original 1 | 223.52 (214.72–244.16) | 223.36 (212.48–237.28) | 586.48 (578.72–596.48) | 588.88 (577.28–595.68) |
| Stable 1 | 217.36 (174.40–283.52) | 206.16 (172.48–289.76) | 636.40 (607.36–644.48) | 635.52 (623.36–647.20) |
| Stable 2 | 226.24 (177.44–329.28) | 209.92 (171.52–286.08) | 637.92 (611.52–650.88) | 635.52 (629.28–641.12) |
| Original 2 | 224.08 (215.68–248.00) | 222.08 (213.28–243.52) | 590.40 (583.36–606.40) | 592.48 (585.76–600.48) |

Isolated grouping was variable. Combined replay slowed in both orders. Removed the experiment and restored the exact source and tests from 13275. Long contexts, held-out workloads and integrated time to first token remain open.

## Cancellation and full pages · 1 January 2027

At `aee57b2645e2d933f1e2528a868379cab6671a3f`, add a third `--history` for the four-row oracle, manifest SHA256 `cf550859e375507a8cc9e50fe51a11e6c07563b60e8b60a025f01e5a734eef34`, layer file SHA256 `73adb440808b053063741023021055718ff6d73a3b015471985f58898a3639ad`. Keep the initial five launches. Prefill French again in slot one, prefill and cancel code in slot zero, then reuse slot zero for the oracle. Decode both slots after the replacement. Omit the third history to restore the original schedule.

At `85cda09621314ef68f4d4277be760bfac26817bc` the scheduler accepts up to sixteen positions per history in eight-row chunks. The first decode occupies the last position. Component timing still covers only the first prefill chunk. A synthetic CPU check with three full pages exercised sixteen launches, including a cancellation after 8 + 7 rows. Final recurrent state and all page bytes matched fresh one-row processing in both slots. Appending a seventeenth row failed. All 39 focused tests passed.

CPU job 13309 ran the first revision above with the three real histories, two threads, AVX2, one OpenBLAS thread, the runtime and checkpoint above and source imports without an installed project wheel. All eleven groupings agreed with the independent compact layout. The cancelled seven-row code prefill used 32 groups. The replacement chunks used 10, 16 and 10 groups. Final recurrent memory and packed FP8 pages matched independent chronological reconstruction, including the zero KV tail. The replacement finished at four rows with 27 distinct experts and the neighboring French request at seven with 43.

Job 13315 repeated the CPU experiment at `85cda09` with the extended native code history from [PR 96](https://github.com/n1024829/vllm-mi250/pull/96), manifest SHA256 `f481ad1478466093e7bc53a9b673401828ce5a583f06aef27d37aac82049f165` and layer file SHA256 `7ae9d7bba7797cd798b5fb6626b358ad466b0b78370d72f3c5c7af8b8a59ee18`. All 35 live rows across 11 launches, including repeats, matched an independent chronological reconstruction of GDP outputs, recurrent state, causal attention and packed pages. Padding produced zero GDP and attention output. Grouping matched the independent layout, including 32 groups for a full eight-row bucket and ten for the following single decode row. Reusing the slot after all eight prefill rows preserved both final requests exactly.

These are CPU component controls on teacher inputs. They do not resolve the separate ninth-position pinned target route failure in PR 96. The new schedules still need one-MI210 graph replay, W1 verification, pool and timing measurements and integrated time to first token. No new GPU memory or speed claims.

## Single-MI210 cancellation and first decode · 2 January 2027

Slurm 13460 tested `f8badd3f71fc00aef5a134cb3ce3be687839d210` on one exclusive MI210. The startup snapshot showed only that job on the allocated node. All-user accounting showed 13456 ended at 11:48:53 UTC, then 13460 ran from 11:50:20 to 11:54:10 UTC with 64 CPUs, one GPU, no overlapping allocations and exit 0. Wheel SHA256 `0be7003aaba09aae8ca17b850c01dfd9a1c9fe70b5f71a3d4c1939cde87f74f1`. The runtime, checkpoint, PyTorch and HIP versions match 13271. All 39 focused CPU tests passed in the allocation.

Run the installed `check_prefill` twice with the three verified histories above. Keep French and the held-out oracle fixed. First use the original code (7 + 1), then the extended native code (8 + 1). The two processes each executed all eleven launches, covering 33 and 35 live rows including repeats. Both passed exact expert grouping, prepared operands, FP8 page, committed length and inactive-slot checks. GDP output and W1 were exact. Maximum relative L2 was 5.084e-5 for attention and 1.749e-7 for recurrent memory. Both runs matched the private pools and overall memory peaks from 13275, with 377,784,320 allocated and 404,750,336 reserved bytes.

### Diagnostic component replay

Each entry gives median µs (min–max) for 20 event pairs. Forward and reverse describe the timing sweep. The combined chunk preserves the four graphs' dependency order in both sweeps. Input copies, reset, upstream projections, the rest of the model and scheduling are excluded.

| Component | 7 forward | 7 reverse | 8 forward | 8 reverse |
| --- | ---: | ---: | ---: | ---: |
| GDP | 102.88 (93.44–112.80) | 104.96 (86.24–113.12) | 102.48 (94.08–123.68) | 104.16 (97.76–118.24) |
| Attention | 235.44 (210.24–365.60) | 236.40 (219.52–268.96) | 234.72 (217.44–259.20) | 239.52 (212.48–263.20) |
| Grouping | 225.68 (218.88–246.72) | 225.12 (215.36–238.88) | 224.40 (217.12–243.20) | 223.44 (212.16–243.68) |
| W1 | 81.36 (78.56–85.76) | 80.56 (78.88–88.48) | 80.24 (78.88–85.92) | 80.88 (78.72–84.16) |
| Combined | 592.00 (580.64–605.44) | 594.08 (585.12–606.08) | 596.40 (585.44–713.92) | 598.48 (583.84–608.32) |

Report SHA256 for seven rows was `330cee75146f3808e03cb22e41367a22625de63b97e09c1cd3d9a013e59c5357`. For eight rows it was `2daa66f40540789981091712bebeed38a5eb68c99095435d65d0908b903b8f6a`. Use the chronological CPU state for rollback. Integrated TTFT still requires a verified resident target under #190. These short teacher inputs leave long contexts, complete model prefill and serving unqualified.
